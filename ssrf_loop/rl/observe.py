"""Deploy-realistic observation vector construction and running normalization.

Observations contain only quantities observable in the live loop (measured/noisy
spectrum, inferred P/Q + playback step from the frozen Bi-LSTM, and loop clock
metadata). True P/Q are never placed in the observation vector.
"""
from __future__ import annotations

import json
from dataclasses import dataclass
from pathlib import Path
from typing import Mapping, Optional, Tuple

import numpy as np

SCALAR_NAMES: Tuple[str, ...] = (
    'inferred_p',
    'inferred_q',
    'playback_step',
    'rf_delay',
    'period',
    'time_since_burn',
    'rf_pending',
    'nmr_pending',
    'burn_remaining',
    'dnp',
    'last_delta_q',
    'step_fraction',
)


@dataclass(frozen=True)
class ObsState:
    """Raw observable loop state for one decision step (no privileged true P/Q)."""

    spectrum: np.ndarray
    inferred_p: float
    inferred_q: float
    playback_step: float
    rf_delay: float
    period: float
    time_since_burn: float
    rf_pending: int
    nmr_pending: int
    burn_remaining: float
    dnp: bool
    last_delta_q: float
    step_index: int
    max_steps: int


class RunningNorm:
    """Online mean/variance tracker (Welford parallel merge) with JSON persistence."""

    def __init__(self, dim: int, eps: float = 1e-6, clip: float = 10.0) -> None:
        if int(dim) <= 0:
            raise ValueError(f'dim must be positive, got {dim}')
        self.dim = int(dim)
        self.eps = float(eps)
        self.clip = float(clip)
        self.count: int = 0
        self.mean = np.zeros(self.dim, dtype=np.float64)
        self.m2 = np.zeros(self.dim, dtype=np.float64)

    @property
    def variance(self) -> np.ndarray:
        if self.count < 2:
            return np.ones(self.dim, dtype=np.float64)
        return np.maximum(self.m2 / float(self.count), self.eps)

    @property
    def std(self) -> np.ndarray:
        return np.sqrt(self.variance)

    def update(self, values: np.ndarray) -> None:
        """Update running statistics with a single vector ``(D,)`` or batch ``(N, D)``."""
        arr = np.asarray(values, dtype=np.float64)
        if arr.ndim == 1:
            arr = arr[None, :]
        if arr.ndim != 2 or arr.shape[1] != self.dim:
            raise ValueError(f'Expected shape (*, {self.dim}), got {arr.shape}')
        n_b = int(arr.shape[0])
        if n_b == 0:
            return
        mean_b = arr.mean(axis=0)
        m2_b = np.sum((arr - mean_b) ** 2, axis=0)
        if self.count == 0:
            self.count = n_b
            self.mean = mean_b
            self.m2 = m2_b
            return
        n_a = self.count
        total = n_a + n_b
        delta = mean_b - self.mean
        self.mean = self.mean + delta * (n_b / float(total))
        self.m2 = self.m2 + m2_b + (delta ** 2) * (n_a * n_b / float(total))
        self.count = total

    def normalize(self, values: np.ndarray) -> np.ndarray:
        """Return clipped z-scored float32 array without mutating stats."""
        arr = np.asarray(values, dtype=np.float64)
        if arr.shape[-1] != self.dim:
            raise ValueError(f'Expected last dimension {self.dim}, got {arr.shape}')
        if self.count < 2:
            normed = arr
        else:
            normed = (arr - self.mean) / self.std
        if self.clip > 0.0:
            normed = np.clip(normed, -self.clip, self.clip)
        return normed.astype(np.float32)

    def to_dict(self) -> dict:
        return {
            'dim': int(self.dim),
            'eps': float(self.eps),
            'clip': float(self.clip),
            'count': int(self.count),
            'mean': self.mean.tolist(),
            'm2': self.m2.tolist(),
        }

    @classmethod
    def from_dict(cls, data: Mapping[str, object]) -> RunningNorm:
        norm = cls(
            dim=int(data['dim']),
            eps=float(data.get('eps', 1e-6)),
            clip=float(data.get('clip', 10.0)),
        )
        norm.count = int(data['count'])
        norm.mean = np.asarray(data['mean'], dtype=np.float64)
        norm.m2 = np.asarray(data['m2'], dtype=np.float64)
        if norm.mean.shape != (norm.dim,) or norm.m2.shape != (norm.dim,):
            raise ValueError('RunningNorm checkpoint arrays do not match dim')
        return norm

    def save(self, path: Path | str) -> None:
        p = Path(path)
        p.parent.mkdir(parents=True, exist_ok=True)
        p.write_text(json.dumps(self.to_dict(), indent=2) + '\n')

    @classmethod
    def load(cls, path: Path | str) -> RunningNorm:
        return cls.from_dict(json.loads(Path(path).read_text()))


class ObservationBuilder:
    """Packs normalized spectrum + inferred P/Q + loop scalars into one 1D vector."""

    def __init__(
        self,
        num_bins: int,
        normalizer: Optional[RunningNorm] = None,
    ) -> None:
        if int(num_bins) <= 0:
            raise ValueError(f'num_bins must be positive, got {num_bins}')
        self.num_bins = int(num_bins)
        self.obs_dim = self.num_bins + len(SCALAR_NAMES)
        self.normalizer = normalizer if normalizer is not None else RunningNorm(self.obs_dim)
        if self.normalizer.dim != self.obs_dim:
            raise ValueError(
                f'Normalizer dim {self.normalizer.dim} != obs_dim {self.obs_dim}'
            )

    def raw_vector(self, state: ObsState) -> np.ndarray:
        """Construct the un-z-scored feature vector (spectrum peak-scaled + scalars)."""
        spec = np.asarray(state.spectrum, dtype=np.float64).reshape(-1)
        if spec.size != self.num_bins:
            raise ValueError(f'Expected spectrum of {self.num_bins} bins, got {spec.size}')
        scale = float(np.max(np.abs(spec)))
        spec_norm = spec / scale if scale > 1e-12 else np.zeros_like(spec)

        step_frac = float(state.step_index) / float(max(int(state.max_steps), 1))
        scalars = np.array(
            [
                float(state.inferred_p),
                float(state.inferred_q),
                float(state.playback_step) * 1e-3,
                float(state.rf_delay),
                float(state.period),
                float(state.time_since_burn),
                float(1.0 if int(state.rf_pending) > 0 else 0.0),
                float(1.0 if int(state.nmr_pending) > 0 else 0.0),
                float(state.burn_remaining),
                float(1.0 if state.dnp else 0.0),
                float(state.last_delta_q),
                step_frac,
            ],
            dtype=np.float64,
        )
        return np.concatenate([spec_norm, scalars], axis=0)

    def build(self, state: ObsState, update_stats: bool = False) -> np.ndarray:
        """Build normalized float32 observation vector; optionally update running stats."""
        raw = self.raw_vector(state)
        if update_stats:
            self.normalizer.update(raw)
        return self.normalizer.normalize(raw)
