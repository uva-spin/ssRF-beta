"""Headless event-based RL control environment on top of ssrf_loop physics.

Each step corresponds to one closed-loop control decision:
  1. Observe deploy-realistic state (spectrum + frozen Bi-LSTM P/Q + clock metadata).
  2. Choose a factored ``LoopAction`` (DNP, RF region/skip, alarm).
  3. Advance ``IdealBinModel`` directly via ``ssrf_loop.sim`` helpers (play/coast),
     then wait a hardcoded delay keyed off the alarm flag (normal RF delay vs
     data-timeout) plus ``sweeps * sweep_delay`` while acquiring the next NMR average.
  4. Receive true-Q delta reward (minus any alarm penalty) and next observation.
"""
from __future__ import annotations

import math
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, Dict, List, Optional, Sequence, Tuple, Union

import numpy as np
import torch

from ssrf_loop.config import Cfg
from ssrf_loop.constants import LSTM_WEIGHTS, RF_PROFILE_WEIGHTS, STEP_DT
from ssrf_loop.polarization import load_polarization_model, predict_polarization
from ssrf_loop.rf_profile import load_rf_profile, predict_rf_profile, zero_weak_rf_bins
from ssrf_loop.rl.actions import ActionSpace, LoopAction
from ssrf_loop.rl.observe import ObsState, ObservationBuilder, RunningNorm
from ssrf_loop.rl.rf_masks import RFMasks, masks_from_model
from ssrf_loop.sim import average_sweeps, coast, play, snapshot
from ssrf_realtime.material_config import MaterialConfig
from ssrf_realtime.presets import DEFAULT as DEFAULT_MATERIAL, material_path


def _loguniform(rng: np.random.Generator, lo: float, hi: float) -> float:
    lo_f, hi_f = float(lo), float(hi)
    if hi_f <= lo_f:
        return lo_f
    return float(math.exp(rng.uniform(math.log(lo_f), math.log(hi_f))))


@dataclass
class EnvConfig:
    """Configuration for ``LoopControlEnv``."""

    material: str = DEFAULT_MATERIAL
    polarization_ckpt: Path = LSTM_WEIGHTS
    rf_profile_ckpt: Path = RF_PROFILE_WEIGHTS
    p0_range: Tuple[float, float] = (0.30, 0.60)
    max_steps: int = 32
    # Hardcoded waits keyed off the alarm head (not trainable).
    # Normal NMR/control-loop latency when data arrives on time.
    normal_rf_delay: float = field(default_factory=lambda: float(Cfg().rf_delay))
    # Timeout wait when the policy raises alarm (data not received).
    alarm_timeout_s: float = 2.0
    period: float = field(default_factory=lambda: float(Cfg().period))
    sweeps: int = field(default_factory=lambda: int(Cfg().sweeps))
    sweep_delay: float = field(default_factory=lambda: float(Cfg().sweep_delay))
    nmr_noise: float = 0.0
    dt: float = STEP_DT
    # Optional short random history burns on reset so episodes start off-Boltzmann too.
    history_prob: float = 0.5
    history_max_burns: int = 1
    history_center_abs_r: Tuple[float, float] = (0.2, 1.8)
    history_width_r: Tuple[float, float] = (0.05, 0.45)
    history_total_power: Tuple[float, float] = (0.05, 0.6)
    history_duration: Tuple[float, float] = (0.1, 2.0)
    history_wait: Tuple[float, float] = (0.2, 5.0)
    history_dnp_prob: float = 0.5
    # Reward and termination settings.
    alarm_penalty: float = 0.05
    positive_q_bonus: float = 0.0
    q_plateau_steps: Optional[int] = None
    q_plateau_tol: float = 1e-4
    q_target: Optional[float] = None
    min_skip_duration: float = 0.05
    max_program_duration: Optional[float] = None
    seed: Optional[int] = None


@dataclass(frozen=True)
class FrozenModels:
    """Pre-loaded frozen inference stack shared across env instances if desired."""

    polarization_net: Any
    polarization_stats: Dict[str, Any]
    rf_profile: Any
    rf_bounds: Tuple[float, float, float]
    obs_dim: int


def load_frozen_models(
    polarization_ckpt: Union[Path, str] = LSTM_WEIGHTS,
    rf_profile_ckpt: Union[Path, str] = RF_PROFILE_WEIGHTS,
) -> FrozenModels:
    pol_net, pol_stats = load_polarization_model(Path(polarization_ckpt))
    rf_actor, rf_bounds, obs_dim = load_rf_profile(Path(rf_profile_ckpt))
    return FrozenModels(
        polarization_net=pol_net,
        polarization_stats=pol_stats,
        rf_profile=rf_actor,
        rf_bounds=rf_bounds,
        obs_dim=obs_dim,
    )


class LoopControlEnv:
    """Headless closed-loop ss-RF control environment (Gym-style reset/step API)."""

    def __init__(
        self,
        config: Optional[EnvConfig] = None,
        *,
        models: Optional[FrozenModels] = None,
        normalizer: Optional[RunningNorm] = None,
        device: Optional[torch.device] = None,
    ) -> None:
        self.cfg = config if config is not None else EnvConfig()
        self.device = device if device is not None else torch.device('cpu')
        if float(self.cfg.normal_rf_delay) < 0.0 or not np.isfinite(float(self.cfg.normal_rf_delay)):
            raise ValueError(f'normal_rf_delay must be finite and >= 0, got {self.cfg.normal_rf_delay}')
        if float(self.cfg.alarm_timeout_s) < 0.0 or not np.isfinite(float(self.cfg.alarm_timeout_s)):
            raise ValueError(f'alarm_timeout_s must be finite and >= 0, got {self.cfg.alarm_timeout_s}')
        self.action_space = ActionSpace()
        self._mat_dict = MaterialConfig.load(material_path(self.cfg.material)).to_dict()

        if models is None:
            models = load_frozen_models(self.cfg.polarization_ckpt, self.cfg.rf_profile_ckpt)
        self.models = models
        self.polarization_net = models.polarization_net
        self.polarization_stats = models.polarization_stats
        self.rf_profile = models.rf_profile
        self.rf_bounds = models.rf_bounds
        self.spectrum_bins = int(self.polarization_stats['num_bins'])
        if int(models.obs_dim) != self.spectrum_bins:
            raise ValueError(
                f'RF profile obs_dim {models.obs_dim} != polarization bins {self.spectrum_bins}'
            )

        self.obs_builder = ObservationBuilder(self.spectrum_bins, normalizer=normalizer)
        self.obs_dim = self.obs_builder.obs_dim
        self.rng = np.random.default_rng(self.cfg.seed)

        self.model = None
        self.masks: Optional[RFMasks] = None
        self.step_index: int = 0
        self.playback: float = 0.0
        self.time_since_burn: float = 0.0
        self.rf_delay: float = float(self.cfg.normal_rf_delay)
        self.dnp: bool = False
        self.last_delta_q: float = 0.0
        self.rf_pending: int = 0
        self.nmr_pending: int = 0
        self.burn_remaining: float = 0.0
        self._plateau_count: int = 0
        self._inferred_pq: Tuple[float, float] = (0.0, 0.0)
        self._playback_step: float = 0.0
        self._current_program: Optional[Dict[str, Any]] = None
        self._last_spectrum: Optional[np.ndarray] = None

    def delay_for_alarm(self, alarm: bool) -> float:
        """Hardcoded wait: normal RF delay, or data-timeout when alarm is raised."""
        if alarm:
            return float(self.cfg.alarm_timeout_s)
        return float(self.cfg.normal_rf_delay)

    def _make_model(self, p0: float):
        mat = MaterialConfig.from_dict(self._mat_dict)
        mat.parameters.update(
            p0=float(p0),
            q0=None,
            rf_enabled=False,
            dnp_enabled=False,
            dt=float(self.cfg.dt),
        )
        return mat.make_model(preserve_state=False)

    def _apply_short_history(self, model) -> List[Dict[str, Any]]:
        """Apply optional short random off-Boltzmann burn + wait before episode start."""
        events: List[Dict[str, Any]] = []
        n_max = max(0, int(self.cfg.history_max_burns))
        if n_max == 0 or self.rng.random() >= float(self.cfg.history_prob):
            return events
        n_burns = int(self.rng.integers(1, n_max + 1))
        r = np.asarray(model.Rplus, dtype=np.float64)
        for _ in range(n_burns):
            side = float(self.rng.choice([-1.0, 1.0]))
            center = side * float(self.rng.uniform(*self.cfg.history_center_abs_r))
            width = _loguniform(self.rng, *self.cfg.history_width_r)
            idx = np.flatnonzero(np.abs(r - center) <= 0.5 * width)
            if idx.size == 0:
                idx = np.array([int(np.argmin(np.abs(r - center)))])
            total_u = _loguniform(self.rng, *self.cfg.history_total_power)
            dur = _loguniform(self.rng, *self.cfg.history_duration)
            powers = np.zeros(r.size, dtype=np.float64)
            powers[idx] = total_u / float(idx.size)
            burn_dnp = bool(self.rng.random() < float(self.cfg.history_dnp_prob))
            play(model, powers, dur, burn_dnp)
            self.playback += dur
            events.append({
                'kind': 'burn',
                'center_R': center,
                'width_R': width,
                'total_power_U': total_u,
                'duration': dur,
                'dnp': burn_dnp,
            })
            wait = _loguniform(self.rng, *self.cfg.history_wait)
            wait_dnp = bool(self.rng.random() < float(self.cfg.history_dnp_prob))
            coast(model, wait, wait_dnp)
            self.time_since_burn = wait
            events.append({'kind': 'wait', 'duration': wait, 'dnp': wait_dnp})
        return events

    def _measure_spectrum(self, advance_sweeps: bool, dnp_on: bool) -> np.ndarray:
        """Acquire a simulated NMR spectrum (averaging ``cfg.sweeps`` noisy draws)."""
        n_sweeps = max(1, int(self.cfg.sweeps))
        dt_sweep = float(self.cfg.sweep_delay)
        sweeps: List[np.ndarray] = []
        for _ in range(n_sweeps):
            if advance_sweeps and dt_sweep > 0.0:
                coast(self.model, dt_sweep, dnp_on)
            _freq, y = snapshot(self.model)
            sweeps.append(y)
        return average_sweeps(sweeps, float(self.cfg.nmr_noise), self.rng)

    def _infer(self, observed: np.ndarray) -> Tuple[float, float, float, Dict[str, Any]]:
        """Run frozen polarization LSTM and RF profile Actor on ``observed``."""
        p_hat, q_hat, step = predict_polarization(
            self.polarization_net,
            self.polarization_stats,
            observed,
            self.playback,
        )
        powers, duration = predict_rf_profile(
            self.rf_profile,
            self.rf_bounds,
            observed,
            self.device,
        )
        program = {
            'powers': np.asarray(powers, dtype=np.float64),
            'duration': float(duration),
        }
        return float(p_hat), float(q_hat), float(step), program

    def _pack_obs(self, observed: np.ndarray, update_obs_norm: bool) -> np.ndarray:
        state = ObsState(
            spectrum=observed,
            inferred_p=self._inferred_pq[0],
            inferred_q=self._inferred_pq[1],
            playback_step=self._playback_step,
            rf_delay=self.rf_delay,
            period=float(self.cfg.period),
            time_since_burn=self.time_since_burn,
            rf_pending=self.rf_pending,
            nmr_pending=self.nmr_pending,
            burn_remaining=self.burn_remaining,
            dnp=self.dnp,
            last_delta_q=self.last_delta_q,
            step_index=self.step_index,
            max_steps=int(self.cfg.max_steps),
        )
        return self.obs_builder.build(state, update_stats=update_obs_norm)

    def reset(
        self,
        *,
        seed: Optional[int] = None,
        p0: Optional[float] = None,
        apply_history: Optional[bool] = None,
        update_obs_norm: bool = False,
    ) -> Tuple[np.ndarray, Dict[str, Any]]:
        """Reset simulation state and return ``(obs, info)``."""
        if seed is not None:
            self.rng = np.random.default_rng(int(seed))
        if p0 is None:
            lo, hi = float(self.cfg.p0_range[0]), float(self.cfg.p0_range[1])
            p0_val = float(lo if hi <= lo else self.rng.uniform(lo, hi))
        else:
            p0_val = float(p0)

        self.model = self._make_model(p0_val)
        self.masks = masks_from_model(self.model)
        self.step_index = 0
        self.playback = 0.0
        self.time_since_burn = 0.0
        self.rf_delay = float(self.cfg.normal_rf_delay)
        self.dnp = False
        self.last_delta_q = 0.0
        self.rf_pending = 1
        self.nmr_pending = 0
        self.burn_remaining = 0.0
        self._plateau_count = 0

        use_history = (
            bool(apply_history)
            if apply_history is not None
            else (float(self.cfg.history_prob) > 0.0 and int(self.cfg.history_max_burns) > 0)
        )
        history_events = self._apply_short_history(self.model) if use_history else []

        observed = self._measure_spectrum(advance_sweeps=False, dnp_on=self.dnp)
        self._last_spectrum = observed
        p_hat, q_hat, pb_step, program = self._infer(observed)
        self._inferred_pq = (p_hat, q_hat)
        self._playback_step = pb_step
        self._current_program = program
        obs = self._pack_obs(observed, update_obs_norm=update_obs_norm)

        pol = self.model.polarizations()
        info = {
            'p0': p0_val,
            'true_p': float(pol['P']),
            'true_q': float(pol['Q']),
            'inferred_p': p_hat,
            'inferred_q': q_hat,
            'program_duration': float(program['duration']),
            'step_index': 0,
            'history_events': history_events,
        }
        return obs, info

    def step(
        self,
        action: Union[LoopAction, Sequence[int]],
        *,
        update_obs_norm: bool = False,
    ) -> Tuple[np.ndarray, float, bool, Dict[str, Any]]:
        """Execute one control decision and return ``(obs, reward, done, info)``."""
        if self.model is None or self.masks is None or self._current_program is None:
            raise RuntimeError('Call reset() before step()')

        act = action if isinstance(action, LoopAction) else self.action_space.decode(action)
        q_before = float(self.model.polarizations()['Q'])
        prev_inferred_q = float(self._inferred_pq[1])

        self.dnp = bool(act.dnp)
        # Alarm = data-not-received timeout; delay is hardcoded from that flag.
        self.rf_delay = self.delay_for_alarm(act.alarm)

        program = self._current_program
        duration = float(program['duration'])
        if self.cfg.max_program_duration is not None:
            duration = min(duration, float(self.cfg.max_program_duration))
        if duration <= 0.0:
            duration = float(self.cfg.min_skip_duration)

        masked = act.apply(program, self.masks)
        active_bins = 0
        rf_applied = False
        if masked is not None:
            powers = zero_weak_rf_bins(masked, self.rf_bounds[0])
            active_bins = int(np.count_nonzero(powers > 0.0))
            if active_bins > 0:
                play(self.model, powers, duration, self.dnp)
                self.playback += duration
                self.time_since_burn = 0.0
                rf_applied = True
            else:
                coast(self.model, duration, self.dnp)
                self.time_since_burn += duration
        else:
            # Skip still coasts for the inferred duration so skipping costs opportunity time.
            coast(self.model, duration, self.dnp)
            self.time_since_burn += duration

        if self.rf_delay > 0.0:
            coast(self.model, self.rf_delay, self.dnp)
        observed = self._measure_spectrum(advance_sweeps=True, dnp_on=self.dnp)
        wait_s = self.rf_delay + max(1, int(self.cfg.sweeps)) * float(self.cfg.sweep_delay)
        self.time_since_burn += wait_s

        pol_after = self.model.polarizations()
        p_after = float(pol_after['P'])
        q_after = float(pol_after['Q'])
        delta_q = q_after - q_before

        reward = delta_q - (float(self.cfg.alarm_penalty) if act.alarm else 0.0)
        if float(self.cfg.positive_q_bonus) != 0.0 and q_after > 0.0:
            reward += float(self.cfg.positive_q_bonus) * q_after

        self.step_index += 1
        self._last_spectrum = observed
        p_hat, q_hat, pb_step, next_program = self._infer(observed)
        self._inferred_pq = (p_hat, q_hat)
        self._playback_step = pb_step
        self._current_program = next_program
        self.last_delta_q = q_hat - prev_inferred_q
        self.rf_pending = 1 if (not act.skip_rf and float(next_program['duration']) > 0.0) else 0
        self.nmr_pending = 1 if int(self.cfg.sweeps) > 1 else 0
        self.burn_remaining = 0.0

        obs = self._pack_obs(observed, update_obs_norm=update_obs_norm)

        if abs(delta_q) < float(self.cfg.q_plateau_tol):
            self._plateau_count += 1
        else:
            self._plateau_count = 0

        done = self.step_index >= int(self.cfg.max_steps)
        termination_reason = 'max_steps' if done else ''
        if (
            self.cfg.q_plateau_steps is not None
            and self._plateau_count >= int(self.cfg.q_plateau_steps)
        ):
            done = True
            termination_reason = 'plateau'
        if self.cfg.q_target is not None and q_after >= float(self.cfg.q_target):
            done = True
            termination_reason = 'q_target'

        info = {
            'true_p': p_after,
            'true_q': q_after,
            'q_before': q_before,
            'delta_q': delta_q,
            'inferred_p': p_hat,
            'inferred_q': q_hat,
            'alarm': bool(act.alarm),
            'rf_applied': rf_applied,
            'active_bins': active_bins,
            'rf_region': act.rf_region,
            'dnp': bool(act.dnp),
            'delay_s': float(self.rf_delay),
            'duration': duration,
            'wait_s': wait_s,
            'step_index': self.step_index,
            'termination_reason': termination_reason,
            'action': act.as_dict(),
        }
        return obs, float(reward), bool(done), info
