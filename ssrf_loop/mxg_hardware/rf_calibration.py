"""MXG FM/AM calibration defaults for card-driven modulation (see run_power_profile.py)."""
from __future__ import annotations

import json
from dataclasses import dataclass
from pathlib import Path

_PKG = Path(__file__).resolve().parent
_DEFAULT_JSON = _PKG / 'rf_calibration_defaults.json'


@dataclass
class Calibration:
    fm_offset_khz: float = 0.0
    fm_gain: float = 1.0
    am_delay_us: float = 0.0
    fm_offset_from: str = 'default'


@dataclass
class Setup:
    fm_volts_at_edge: float = 1.0
    am_volts_max: float = 1.0
    am_depth_db: float = 10.0
    center_mhz: float = 32.59
    span_khz: float = 500.0
    rate_hz: float = 100_000.0
    max_dbm: float = -5.0
    mxg_address: str = 'TCPIP0::127.0.0.1::inst0::INSTR'
    ni_ao_fm: str = 'Dev1/ao0'
    ni_ao_am: str = 'Dev1/ao1'


def load_calibration(path: Path | None = None):
    path = _DEFAULT_JSON if path is None else Path(path)
    setup = Setup()
    cal = Calibration()
    if path.is_file():
        raw = json.loads(path.read_text(encoding='utf-8'))
        for key, value in raw.get('setup', {}).items():
            if hasattr(setup, key):
                setattr(setup, key, value)
        for key, value in raw.get('calibration', {}).items():
            if hasattr(cal, key):
                setattr(cal, key, value)
        offset_file = raw.get('fm_offset_json')
        if offset_file:
            off_path = path.parent / offset_file
            if off_path.is_file():
                cal.fm_offset_khz = float(json.loads(off_path.read_text())['fm_offset_khz'])
                cal.fm_offset_from = str(off_path)
    return setup, cal