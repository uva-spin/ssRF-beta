"""Polarization inference: spectrum + playback step -> P and Q (Bi-LSTM).

This is not the RF profile model; see ``ssrf_loop.rf_profile`` for the spectrum ->
per-bin power program.
"""
import numpy as np
import torch

from ssrf_loop.constants import LSTM_WEIGHTS, STEP_DT


class PolarizationLstm(torch.nn.Module):
    """Bidirectional LSTM over frequency bins. Channels are spectrum, then step."""

    def __init__(self, input_size, hidden_size, num_layers, dropout):
        super().__init__()
        self.encoder = torch.nn.LSTM(
            input_size=input_size, hidden_size=hidden_size, num_layers=num_layers,
            batch_first=True, bidirectional=True,
            dropout=dropout if num_layers > 1 else 0.0)
        trunk = 2 * hidden_size
        self.head_p = torch.nn.Linear(trunk, 1)
        self.head_q = torch.nn.Linear(trunk, 1)

    def forward(self, x):
        enc, _state = self.encoder(x)
        ctx = enc.mean(dim=1)
        return self.head_p(ctx).squeeze(-1), self.head_q(ctx).squeeze(-1)


def _load_torch(path):
    try:
        return torch.load(path, map_location='cpu', weights_only=False)
    except TypeError:
        return torch.load(path, map_location='cpu')


def load_polarization_model(path=LSTM_WEIGHTS):
    ckpt = _load_torch(path)
    stats = ckpt['stats']
    if stats.get('inputs') != 'spectra,steps':
        raise ValueError(f'{path} inputs are {stats.get("inputs")}, expected spectra,steps')
    net = PolarizationLstm(int(ckpt['input_size']), int(ckpt['hidden_size']),
                           int(ckpt['num_layers']), float(ckpt['dropout']))
    net.load_state_dict(ckpt['model_state_dict'])
    net.eval()
    return net, stats


def predict_polarization(net, stats, spectrum, elapsed):
    """Spectrum plus RF-playback seconds since reset / STEP_DT."""
    spec = np.asarray(spectrum, np.float32)
    step = float(elapsed) / STEP_DT
    ps = (spec - float(stats['ps_mean'])) / float(stats['ps_std'])
    step_n = (step - float(stats['steps_mean'])) / float(stats['steps_std'])
    cols = np.stack([ps, np.full(ps.shape, step_n, np.float32)], axis=-1)
    with torch.no_grad():
        pz, qz = net(torch.from_numpy(cols[None]))
    p = float(pz[0]) * float(stats['P_std']) + float(stats['P_mean'])
    q = float(qz[0]) * float(stats['Q_std']) + float(stats['Q_mean'])
    return p, q, step