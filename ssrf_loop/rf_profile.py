"""RF profile inference: spectrum -> per-bin powers and duration (trained Actor).

This is not the polarization LSTM; see ``ssrf_loop.polarization`` for P and Q from
spectrum (no step channel for the bundled polarization model).
"""
import numpy as np
import torch

from ml.profile_mlp import Actor, predict_programs

from ssrf_loop.constants import RF_BIN_POWER_CUT_REL, RF_PROFILE_WEIGHTS


def _load_torch(path):
    try:
        return torch.load(path, map_location='cpu', weights_only=False)
    except TypeError:
        return torch.load(path, map_location='cpu')


def load_rf_profile(path=RF_PROFILE_WEIGHTS):
    ckpt = _load_torch(path)
    actor = Actor(int(ckpt['obs_dim']), int(ckpt['action_dim']), hidden=int(ckpt['hidden']))
    actor.load_state_dict(ckpt['state_dict'])
    actor.eval()
    bounds = (float(ckpt['u_max']), float(ckpt['t_min']), float(ckpt['t_max']))
    return actor, bounds, int(ckpt['obs_dim'])


def predict_rf_profile(actor, bounds, spectrum, device=None):
    """Return (powers, duration) for one total spectrum."""
    if device is None:
        device = torch.device('cpu')
    pred = predict_programs(actor, [{'spectrum': spectrum}], bounds, device)[0]
    if isinstance(pred, tuple):
        powers, duration = pred
    else:
        powers, duration = pred, 0.0
    return np.asarray(powers, float), float(duration)


def rf_power_floor(u_max, rel_cut=None):
    rel = float(RF_BIN_POWER_CUT_REL if rel_cut is None else rel_cut)
    return rel * float(u_max)


def zero_weak_rf_bins(powers, u_max, rel_cut=None):
    """Zero sub-threshold bins on the full R grid (sim playback)."""
    powers = np.asarray(powers, float)
    floor = rf_power_floor(u_max, rel_cut)
    return np.where(powers > floor, powers, 0.0)


def trim_rf_program(program, u_max, rel_cut=None):
    """Keep only bins above the power floor (shorter SCPI lists and AM/FM waveforms)."""
    freq = np.asarray(program['freq'], float)
    powers = np.asarray(program['powers'], float)
    floor = rf_power_floor(u_max, rel_cut)
    keep = powers > floor
    if not np.any(keep):
        return {'freq': freq[:0], 'powers': powers[:0], 'duration': float(program['duration'])}
    return {
        'freq': freq[keep],
        'powers': powers[keep],
        'duration': float(program['duration']),
    }


def check_rf_profile_utils():
    u = 100.0
    f = np.array([0.0, 1.0, 2.0])
    p = np.array([0.0, 0.5, 10.0])
    z = zero_weak_rf_bins(p, u, 0.01)
    assert np.allclose(z, [0.0, 0.0, 10.0])
    t = trim_rf_program({'freq': f, 'powers': p, 'duration': 0.2}, u, 0.01)
    assert t['freq'].tolist() == [2.0] and t['powers'].tolist() == [10.0]
    empty = trim_rf_program({'freq': f, 'powers': np.zeros(3), 'duration': 1.0}, u)
    assert empty['powers'].size == 0