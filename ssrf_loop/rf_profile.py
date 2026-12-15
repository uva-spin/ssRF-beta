"""RF profile inference: spectrum -> per-bin powers and duration (trained Actor).

This is not the polarization LSTM; see ``ssrf_loop.polarization`` for P and Q from
spectrum and playback step.
"""
import numpy as np
import torch

from ml.profile_mlp import Actor, predict_programs

from ssrf_loop.constants import RF_PROFILE_WEIGHTS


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