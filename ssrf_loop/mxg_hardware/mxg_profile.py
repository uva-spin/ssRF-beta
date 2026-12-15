"""Convert a frequency / power table into FM+AM drive (same role as rf_profile in run_power_profile)."""
from __future__ import annotations

from dataclasses import dataclass, field
from pathlib import Path

import numpy as np


class DriveError(ValueError):
    pass


@dataclass
class ProfileRow:
    freq_mhz: float
    power_dbm: float
    time_weight: float = 1.0


@dataclass
class BinTiming:
    bin_us: float | None = None
    pass_us: float | None = None
    step_us: float = 15.0
    reverse: bool = False
    keep_average: bool = False


@dataclass
class DriveBin:
    freq_mhz: float
    power_dbm: float
    fm_v: float
    am_v: float
    dwell_us: float


@dataclass
class DrivePlan:
    bins: list[DriveBin]
    cw_dbm: float
    notes: list[str] = field(default_factory=list)


def read_profile(path):
    rows = []
    for line in Path(path).read_text(encoding='utf-8').splitlines():
        line = line.strip()
        if not line or line.startswith('#'):
            continue
        parts = [p.strip() for p in line.split(',')]
        if len(parts) < 2:
            parts = line.split()
        freq = float(parts[0])
        pwr = float(parts[1])
        wt = float(parts[2]) if len(parts) > 2 else 1.0
        rows.append(ProfileRow(freq, pwr, wt))
    if not rows:
        raise DriveError(f'no profile rows in {path}')
    return rows


def program_arrays_to_profile(freq, powers, u_max, setup):
    """Map simulation R axis + actor powers to MXG profile rows."""
    freq_r = np.asarray(freq, float)
    pw = np.asarray(powers, float)
    mxh = float(np.max(pw)) if np.any(pw > 0.0) else float(u_max)
    rel = pw / mxh if mxh > 0 else np.zeros_like(pw)
    half = float(setup.span_khz) * 0.5 / 1000.0
    r0, r1 = float(freq_r.min()), float(freq_r.max())
    if abs(r1 - r0) < 1e-12:
        mhz = np.full_like(freq_r, float(setup.center_mhz))
    else:
        t = (freq_r - r0) / (r1 - r0)
        mhz = float(setup.center_mhz) - half + t * (2.0 * half)
    floor = float(setup.max_dbm) - float(setup.am_depth_db)
    dbm = floor + rel * float(setup.am_depth_db)
    return [ProfileRow(float(f), float(p)) for f, p in zip(mhz, dbm)]


def profile_to_drive(rows, timing, setup, cal):
    rows = list(rows)
    if timing.reverse:
        rows = list(reversed(rows))
    weights = np.asarray([max(float(r.time_weight), 1e-9) for r in rows], float)
    if timing.pass_us is not None:
        total = float(timing.pass_us)
        share = total * weights / weights.sum()
        dwell_us = share - float(timing.step_us)
        if np.any(dwell_us <= 0):
            raise DriveError('pass_us too small for step_us and time weights')
    else:
        bin_us = float(timing.bin_us) if timing.bin_us is not None else None
        if bin_us is None or bin_us <= 0:
            if len(rows) < 2:
                bin_us = 50.0
            else:
                spacing = abs(rows[1].freq_mhz - rows[0].freq_mhz)
                bin_us = 1e6 / max(spacing, 1e-6)
        dwell_us = np.full(len(rows), bin_us, float)
    f0 = float(setup.center_mhz)
    half = float(setup.span_khz) * 0.5
    vmax = float(setup.fm_volts_at_edge)
    notes = []
    if timing.keep_average and timing.pass_us is not None:
        notes.append('keep_average: level scaling not applied in this minimal drive')
    bins = []
    peak_dbm = min(float(setup.max_dbm), max(r.power_dbm for r in rows))
    for i, row in enumerate(rows):
        delta_khz = (row.freq_mhz - f0) * 1e3 + float(cal.fm_offset_khz)
        fm_v = np.clip(delta_khz / half * vmax, -vmax, vmax) if half > 0 else 0.0
        rel = 10 ** ((row.power_dbm - peak_dbm) / 20.0)
        am_v = np.clip(rel * float(setup.am_volts_max), 0.0, float(setup.am_volts_max))
        bins.append(DriveBin(
            row.freq_mhz, row.power_dbm, float(fm_v), float(am_v), float(dwell_us[i])))
    return DrivePlan(bins=bins, cw_dbm=peak_dbm, notes=notes)


def build_waveforms(drive, cal, setup):
    fm_parts, am_parts = [], []
    for bin_row in drive.bins:
        n = max(int(round(bin_row.dwell_us * 1e-6 * float(setup.rate_hz))), 1)
        fm_parts.append(np.full(n, bin_row.fm_v, np.float32))
        am_parts.append(np.full(n, bin_row.am_v, np.float32))
    if not fm_parts:
        raise DriveError('empty drive plan')
    fm = np.concatenate(fm_parts)
    am = np.concatenate(am_parts)
    delay = int(round(float(cal.am_delay_us) * 1e-6 * float(setup.rate_hz)))
    if 0 < delay < am.size:
        am = np.concatenate([np.zeros(delay, np.float32), am[:-delay]])
    return fm, am


def print_drive_table(drive):
    for i, b in enumerate(drive.bins):
        print(
            f'{i:4d}  {b.freq_mhz:10.5f} MHz  {b.power_dbm:6.2f} dBm  '
            f'FM {b.fm_v:+.3f} V  AM {b.am_v:.3f} V  {b.dwell_us:.1f} us')