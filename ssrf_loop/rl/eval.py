"""Evaluate a trained LoopControlEnv policy against control baselines on a P0 grid.

Baselines:
  - ``random``: uniform factored discrete actions
  - ``always_both_dnp_on``: fixed action (DNP on, RF region=both, alarm=off)
  - ``oracle_one_step``: one-step ``datagen.design_from_model`` Q reference (non-deployable)
  - ``policy``: loaded ``FactoredActorCritic`` checkpoint (+ ``obs_norm.json``)

Example:
  python -m ssrf_loop.rl.eval --policy results/loop_rl/policy.pt --out results/loop_rl/eval.json
"""
from __future__ import annotations

import argparse
import json
from pathlib import Path
from typing import Any, Callable, Dict, List, Optional, Sequence

import numpy as np
import torch

from ssrf_loop.constants import LSTM_WEIGHTS, RF_PROFILE_WEIGHTS
from ssrf_loop.rl.actions import LoopAction
from ssrf_loop.rl.env import EnvConfig, FrozenModels, LoopControlEnv, load_frozen_models
from ssrf_loop.rl.observe import RunningNorm
from ssrf_loop.rl.policy import FactoredActorCritic, load_policy
from ssrf_realtime import datagen
from ssrf_realtime.material_config import MaterialConfig
from ssrf_realtime.presets import DEFAULT as DEFAULT_MATERIAL, material_path


def _dist(values: Sequence[float]) -> Dict[str, float]:
    arr = np.asarray(list(values), dtype=np.float64)
    if arr.size == 0:
        return {'mean': 0.0, 'median': 0.0, 'std': 0.0, 'min': 0.0, 'max': 0.0, 'p10': 0.0, 'p90': 0.0}
    return {
        'mean': float(arr.mean()),
        'median': float(np.median(arr)),
        'std': float(np.std(arr, ddof=1)) if arr.size > 1 else 0.0,
        'min': float(arr.min()),
        'max': float(arr.max()),
        'p10': float(np.percentile(arr, 10)),
        'p90': float(np.percentile(arr, 90)),
    }


def evaluate_controller(
    env: LoopControlEnv,
    p0_grid: Sequence[float],
    choose_action: Callable[[np.ndarray, int, np.random.Generator], LoopAction | Sequence[int]],
    *,
    seed: int = 0,
    apply_history: bool = False,
) -> Dict[str, Any]:
    """Run ``choose_action`` over ``p0_grid`` and summarize terminal Q and cumulative dQ."""
    per_episode: List[Dict[str, Any]] = []
    for i, p0 in enumerate(p0_grid):
        ep_rng = np.random.default_rng([int(seed), i])
        obs, reset_info = env.reset(
            seed=int(ep_rng.integers(0, 2**31 - 1)),
            p0=float(p0),
            apply_history=apply_history,
            update_obs_norm=False,
        )
        init_q = float(reset_info['true_q'])
        ep_return = 0.0
        last_q = init_q
        alarms = 0
        steps = 0
        done = False
        while not done:
            act = choose_action(obs, steps, ep_rng)
            obs, reward, done, info = env.step(act, update_obs_norm=False)
            ep_return += float(reward)
            last_q = float(info['true_q'])
            alarms += int(bool(info['alarm']))
            steps += 1
        per_episode.append({
            'p0': float(p0),
            'initial_q': init_q,
            'terminal_q': last_q,
            'cumulative_delta_q': last_q - init_q,
            'episode_return': ep_return,
            'steps': steps,
            'alarm_rate': float(alarms) / float(max(steps, 1)),
        })

    return {
        'n_episodes': len(per_episode),
        'terminal_q': _dist([r['terminal_q'] for r in per_episode]),
        'cumulative_delta_q': _dist([r['cumulative_delta_q'] for r in per_episode]),
        'episode_return': _dist([r['episode_return'] for r in per_episode]),
        'alarm_rate': float(np.mean([r['alarm_rate'] for r in per_episode])) if per_episode else 0.0,
        'per_episode': per_episode,
    }


def evaluate_oracle_one_step(
    material: str,
    p0_grid: Sequence[float],
    *,
    preset: str = 'fast',
    dnp_during_pulse: bool = True,
    power_cap: Optional[float] = 1.0,
    seed: int = 0,
) -> Dict[str, Any]:
    """Non-deployable one-step ``datagen.design_from_model`` upper-bound reference."""
    mat = MaterialConfig.load(material_path(material))
    cfg = datagen.merged_config({
        'materials': [material],
        'design': {
            'preset': preset,
            'dnp_during_pulse': bool(dnp_during_pulse),
            'max_total_power': power_cap,
        },
    })
    per_episode: List[Dict[str, Any]] = []
    for i, p0 in enumerate(p0_grid):
        work_mat = MaterialConfig.from_dict(mat.to_dict())
        work_mat.parameters.update(p0=float(p0), q0=None, rf_enabled=False, dnp_enabled=False)
        model = work_mat.make_model(preserve_state=False)
        out = datagen.design_from_model(model, work_mat, cfg, np.random.default_rng([int(seed), i]))
        init_q = float(out['state_Q'])
        term_q = float(out['final_Q'])
        per_episode.append({
            'p0': float(p0),
            'initial_q': init_q,
            'terminal_q': term_q,
            'cumulative_delta_q': float(out['delta_Q']),
            'duration': float(out['duration']),
            'status': str(out['status']),
        })
    return {
        'n_episodes': len(per_episode),
        'terminal_q': _dist([r['terminal_q'] for r in per_episode]),
        'cumulative_delta_q': _dist([r['cumulative_delta_q'] for r in per_episode]),
        'per_episode': per_episode,
    }


def make_policy_controller(
    policy: FactoredActorCritic,
    device: torch.device,
    *,
    deterministic: bool = True,
) -> Callable[[np.ndarray, int, np.random.Generator], np.ndarray]:
    policy.eval()

    def _choose(obs: np.ndarray, _step: int, _rng: np.random.Generator) -> np.ndarray:
        obs_t = torch.as_tensor(obs, dtype=torch.float32, device=device).unsqueeze(0)
        with torch.no_grad():
            act_t, _lp, _ent, _val = policy.act(obs_t, deterministic=deterministic)
        return act_t.squeeze(0).cpu().numpy()

    return _choose


def run_evaluation(
    *,
    env_cfg: EnvConfig,
    p0_grid: Sequence[float],
    policy_path: Optional[Path] = None,
    obs_norm_path: Optional[Path] = None,
    deterministic: bool = True,
    include_oracle: bool = True,
    oracle_preset: str = 'fast',
    oracle_power_cap: Optional[float] = 1.0,
    apply_history: bool = False,
    seed: int = 0,
    device: str = 'cpu',
    models: Optional[FrozenModels] = None,
) -> Dict[str, Any]:
    """Evaluate trained policy (if provided) and reference baselines on ``p0_grid``."""
    dev = torch.device(device)
    frozen = (
        models
        if models is not None
        else load_frozen_models(env_cfg.polarization_ckpt, env_cfg.rf_profile_ckpt)
    )

    normalizer: Optional[RunningNorm] = None
    policy: Optional[FactoredActorCritic] = None

    if policy_path is not None:
        policy, ckpt = load_policy(policy_path, device=dev)
        overrides = {}
        if 'normal_rf_delay' in ckpt:
            overrides['normal_rf_delay'] = float(ckpt['normal_rf_delay'])
        if 'alarm_timeout_s' in ckpt:
            overrides['alarm_timeout_s'] = float(ckpt['alarm_timeout_s'])
        if overrides:
            env_cfg = EnvConfig(**{**env_cfg.__dict__, **overrides})
        norm_candidate = obs_norm_path or (Path(policy_path).parent / 'obs_norm.json')
        if norm_candidate.exists():
            normalizer = RunningNorm.load(norm_candidate)

    env = LoopControlEnv(env_cfg, models=frozen, normalizer=normalizer, device=dev)
    always_both_action = LoopAction(dnp=True, rf_region='both', alarm=False)

    results: Dict[str, Any] = {
        'material': env_cfg.material,
        'p0_grid': [float(v) for v in p0_grid],
        'max_steps': int(env_cfg.max_steps),
        'normal_rf_delay': float(env_cfg.normal_rf_delay),
        'alarm_timeout_s': float(env_cfg.alarm_timeout_s),
        'baselines': {},
    }

    results['baselines']['random'] = evaluate_controller(
        env,
        p0_grid,
        lambda _obs, _step, rng: env.action_space.sample(rng),
        seed=seed,
        apply_history=apply_history,
    )
    results['baselines']['always_both_dnp_on'] = evaluate_controller(
        env,
        p0_grid,
        lambda _obs, _step, _rng: always_both_action,
        seed=seed,
        apply_history=apply_history,
    )
    if include_oracle:
        results['baselines']['oracle_one_step'] = evaluate_oracle_one_step(
            env_cfg.material,
            p0_grid,
            preset=oracle_preset,
            dnp_during_pulse=True,
            power_cap=oracle_power_cap,
            seed=seed,
        )
    if policy is not None:
        results['baselines']['trained_policy'] = evaluate_controller(
            env,
            p0_grid,
            make_policy_controller(policy, dev, deterministic=deterministic),
            seed=seed,
            apply_history=apply_history,
        )

    return results


def _print_summary(results: Dict[str, Any]) -> None:
    print(f"Material: {results['material']}  |  P0 grid: {len(results['p0_grid'])} points  |  steps: {results['max_steps']}")
    print(f"{'Controller':<22} {'Term Q mean':>12} {'Term Q med':>12} {'Cum dQ mean':>12} {'Alarm%':>8}")
    print('-' * 70)
    for name, data in results['baselines'].items():
        tq = data['terminal_q']
        dq = data['cumulative_delta_q']
        alarm = 100.0 * float(data.get('alarm_rate', 0.0))
        print(
            f"{name:<22} {tq['mean']:+12.5f} {tq['median']:+12.5f} "
            f"{dq['mean']:+12.5f} {alarm:7.1f}%"
        )


def build_arg_parser() -> argparse.ArgumentParser:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument('--policy', type=Path, default=None, help='path to trained policy.pt')
    ap.add_argument('--obs-norm', type=Path, default=None, help='optional obs_norm.json (defaults next to --policy)')
    ap.add_argument('--out', type=Path, default=None, help='optional JSON report output path')
    ap.add_argument('--material', default=DEFAULT_MATERIAL)
    ap.add_argument('--polarization', type=Path, default=LSTM_WEIGHTS)
    ap.add_argument('--rf-profile', type=Path, default=RF_PROFILE_WEIGHTS)
    ap.add_argument('--p0-grid', type=float, nargs='+', default=[0.30, 0.375, 0.45, 0.525, 0.60])
    ap.add_argument('--steps', type=int, default=16)
    ap.add_argument('--normal-rf-delay', type=float, default=None)
    ap.add_argument('--alarm-timeout', type=float, default=2.0)
    ap.add_argument('--nmr-noise', type=float, default=0.0)
    ap.add_argument('--alarm-penalty', type=float, default=0.05)
    ap.add_argument('--max-program-duration', type=float, default=None)
    ap.add_argument('--stochastic', action='store_true', help='sample actions instead of argmax for policy')
    ap.add_argument('--no-oracle', action='store_true', help='skip one-step tensor-optimizer oracle reference')
    ap.add_argument('--oracle-preset', default='fast', choices=['test', 'fast', 'standard', 'full'])
    ap.add_argument('--oracle-power-cap', type=float, default=1.0)
    ap.add_argument('--history', action='store_true', help='include random off-Boltzmann reset history')
    ap.add_argument('--seed', type=int, default=0)
    ap.add_argument('--device', default='cpu')
    return ap


def main(argv: Optional[Sequence[str]] = None) -> int:
    args = build_arg_parser().parse_args(argv)
    env_kwargs = dict(
        material=args.material,
        polarization_ckpt=args.polarization,
        rf_profile_ckpt=args.rf_profile,
        max_steps=int(args.steps),
        alarm_timeout_s=float(args.alarm_timeout),
        nmr_noise=float(args.nmr_noise),
        alarm_penalty=float(args.alarm_penalty),
        history_prob=1.0 if args.history else 0.0,
        max_program_duration=args.max_program_duration,
        seed=int(args.seed),
    )
    if args.normal_rf_delay is not None:
        env_kwargs['normal_rf_delay'] = float(args.normal_rf_delay)
    env_cfg = EnvConfig(**env_kwargs)
    results = run_evaluation(
        env_cfg=env_cfg,
        p0_grid=args.p0_grid,
        policy_path=args.policy,
        obs_norm_path=args.obs_norm,
        deterministic=not bool(args.stochastic),
        include_oracle=not bool(args.no_oracle),
        oracle_preset=str(args.oracle_preset),
        oracle_power_cap=args.oracle_power_cap,
        apply_history=bool(args.history),
        seed=int(args.seed),
        device=str(args.device),
    )
    _print_summary(results)
    if args.out is not None:
        args.out.parent.mkdir(parents=True, exist_ok=True)
        args.out.write_text(json.dumps(results, indent=2) + '\n')
    return 0


if __name__ == '__main__':
    raise SystemExit(main())
