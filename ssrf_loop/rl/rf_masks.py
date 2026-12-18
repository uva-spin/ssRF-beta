"""Peak and pedestal frequency-bin masks for ss-RF program gating.

Uses the same mirror-symmetric peak band geometry as
``IdealBinModel.rf_pedestal_profile`` (``rf_peak_center_R`` and
``rf_peak_half_width_R`` on ``model.Rplus``).
"""
from __future__ import annotations

from dataclasses import dataclass

import numpy as np

RF_REGIONS = ('skip', 'peak', 'pedestal', 'both')


@dataclass(frozen=True)
class RFMasks:
    """Boolean masks on the model frequency grid ``Rplus``."""

    peak: np.ndarray
    pedestal: np.ndarray
    both: np.ndarray

    def for_region(self, region: str) -> np.ndarray:
        """Return the boolean bin mask for ``peak``, ``pedestal``, or ``both``."""
        if region == 'peak':
            return self.peak
        if region == 'pedestal':
            return self.pedestal
        if region == 'both':
            return self.both
        raise ValueError(f'No bin mask for rf_region={region!r}')


def build_rf_masks(
    r_grid: np.ndarray,
    peak_center_r: float,
    peak_half_width_r: float,
) -> RFMasks:
    """Build mirror-safe peak, pedestal, and full-band boolean masks on ``r_grid``.

    Peak bins satisfy ``||R| - peak_center_r| <= peak_half_width_r`` on both
    the positive and negative frequency sides. Pedestal is the complement.
    """
    r = np.asarray(r_grid, dtype=np.float64)
    if r.ndim != 1 or r.size == 0:
        raise ValueError('r_grid must be a non-empty 1D array')
    if not np.all(np.isfinite(r)):
        raise ValueError('r_grid must contain only finite values')
    center = float(peak_center_r)
    half_width = float(peak_half_width_r)
    if center < 0.0 or not np.isfinite(center):
        raise ValueError(f'peak_center_r must be finite and >= 0, got {center}')
    if half_width < 0.0 or not np.isfinite(half_width):
        raise ValueError(f'peak_half_width_r must be finite and >= 0, got {half_width}')

    distance = np.abs(np.abs(r) - center)
    tol = 1e-12 * max(1.0, center, half_width)
    peak = distance <= half_width + tol
    pedestal = ~peak
    both = np.ones(r.shape, dtype=bool)
    peak.setflags(write=False)
    pedestal.setflags(write=False)
    both.setflags(write=False)
    return RFMasks(peak=peak, pedestal=pedestal, both=both)


def masks_from_model(model) -> RFMasks:
    """Extract peak/pedestal/both masks from an ``IdealBinModel`` instance."""
    params = model.params
    return build_rf_masks(
        model.Rplus,
        float(params.rf_peak_center_R),
        float(params.rf_peak_half_width_R),
    )
