"""Factored discrete action space for high-level ssrf_loop control.

Alarm doubles as the data-timeout signal: when the policy raises alarm
(data not received on time), the environment applies a hardcoded
``alarm_timeout_s`` wait. Normal steps use a hardcoded ``normal_rf_delay``.
Delay is not a trainable action head.
"""
from __future__ import annotations

from dataclasses import dataclass
from typing import Mapping, Optional, Sequence, Tuple, Union

import numpy as np

from ssrf_loop.rl.rf_masks import RFMasks, RF_REGIONS

HEAD_NAMES: Tuple[str, ...] = ('dnp', 'rf_region', 'alarm')


@dataclass(frozen=True)
class LoopAction:
    """One decision-step control action (factored across three heads)."""

    dnp: bool
    rf_region: str
    alarm: bool = False

    def __post_init__(self) -> None:
        if self.rf_region not in RF_REGIONS:
            raise ValueError(f'Unknown rf_region {self.rf_region!r}; expected one of {RF_REGIONS}')

    @property
    def skip_rf(self) -> bool:
        return self.rf_region == 'skip'

    def apply(
        self,
        program: Union[Mapping[str, object], np.ndarray],
        masks: RFMasks,
    ) -> Optional[np.ndarray]:
        """Mask inferred per-bin RF powers, or return ``None`` when skipping RF."""
        if self.rf_region == 'skip':
            return None
        raw = program['powers'] if isinstance(program, Mapping) else program
        powers = np.asarray(raw, dtype=np.float64)
        mask = masks.for_region(self.rf_region)
        if powers.shape != mask.shape:
            raise ValueError(
                f'powers shape {powers.shape} does not match mask shape {mask.shape}'
            )
        return np.where(mask, powers, 0.0)

    def as_dict(self) -> dict:
        return {
            'dnp': bool(self.dnp),
            'rf_region': str(self.rf_region),
            'alarm': bool(self.alarm),
        }


@dataclass(frozen=True)
class ActionSpace:
    """Factored discrete action space: (dnp, rf_region, alarm)."""

    @property
    def head_names(self) -> Tuple[str, ...]:
        return HEAD_NAMES

    @property
    def head_dims(self) -> Tuple[int, int, int]:
        return (2, len(RF_REGIONS), 2)

    def decode(self, indices: Sequence[int]) -> LoopAction:
        """Convert 3 head indices ``(dnp_i, region_i, alarm_i)`` to ``LoopAction``."""
        if len(indices) != 3:
            raise ValueError(f'Expected 3 action head indices, got {len(indices)}')
        dnp_i, region_i, alarm_i = (int(v) for v in indices)
        dims = self.head_dims
        for name, idx, dim in zip(HEAD_NAMES, (dnp_i, region_i, alarm_i), dims):
            if not (0 <= idx < dim):
                raise ValueError(f'Action head {name!r} index {idx} out of range [0, {dim})')
        return LoopAction(
            dnp=bool(dnp_i),
            rf_region=RF_REGIONS[region_i],
            alarm=bool(alarm_i),
        )

    def encode(self, action: LoopAction) -> Tuple[int, int, int]:
        """Convert a ``LoopAction`` back to head indices."""
        region_i = RF_REGIONS.index(action.rf_region)
        return (int(action.dnp), region_i, int(action.alarm))

    def sample(self, rng: np.random.Generator) -> LoopAction:
        """Draw a uniform random action across all factored heads."""
        indices = [int(rng.integers(0, dim)) for dim in self.head_dims]
        return self.decode(indices)
