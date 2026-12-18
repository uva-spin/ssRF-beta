"""Polarization inference: spectrum (and optionally playback step) -> P and Q (Bi-LSTM).

This is not the RF profile model; see ``ssrf_loop.rf_profile`` for the spectrum ->
per-bin power program.

Checkpoint ``stats['inputs']`` selects channels: ``spectra`` or ``spectra,steps``.
"""
import numpy as np
import torch

from ssrf_loop.constants import LSTM_WEIGHTS, STEP_DT

_VALID_INPUTS = frozenset({'spectra', 'steps'})


class PolarizationLstm(torch.nn.Module):
    """Bidirectional LSTM over frequency bins; width matches checkpoint ``input_size``."""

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


def _parse_input_channels(stats):
    raw = str(stats.get('inputs', 'spectra,steps'))
    channels = tuple(part.strip() for part in raw.split(',') if part.strip())
    if not channels:
        raise ValueError(f'checkpoint inputs are empty ({raw!r})')
    bad = [c for c in channels if c not in _VALID_INPUTS]
    if bad:
        raise ValueError(f'unsupported input channel(s) {bad}; expected subsets of {_VALID_INPUTS}')
    return channels


def load_polarization_model(path=LSTM_WEIGHTS):
    ckpt = _load_torch(path)
    stats = ckpt['stats']
    channels = _parse_input_channels(stats)
    input_size = int(ckpt['input_size'])
    if input_size != len(channels):
        raise ValueError(
            f'{path} input_size={input_size} but inputs={stats.get("inputs")!r} '
            f'({len(channels)} channel(s))'
        )
    if 'steps' in channels:
        for key in ('steps_mean', 'steps_std'):
            if key not in stats:
                raise ValueError(f'{path} missing {key} for spectra,steps checkpoint')
    net = PolarizationLstm(input_size, int(ckpt['hidden_size']),
                           int(ckpt['num_layers']), float(ckpt['dropout']))
    net.load_state_dict(ckpt['model_state_dict'])
    net.eval()
    return net, stats


def _model_input(stats, spectrum, elapsed):
    spec = np.asarray(spectrum, np.float32)
    ps = (spec - float(stats['ps_mean'])) / float(stats['ps_std'])
    channels = _parse_input_channels(stats)
    parts = []
    step = float(elapsed) / STEP_DT
    for ch in channels:
        if ch == 'spectra':
            parts.append(ps)
        else:
            step_n = (step - float(stats['steps_mean'])) / float(stats['steps_std'])
            parts.append(np.full(ps.shape, step_n, np.float32))
    if len(parts) == 1:
        return parts[0][:, None], step
    return np.stack(parts, axis=-1), step


def predict_polarization(net, stats, spectrum, elapsed):
    """Run P/Q inference. ``elapsed`` is RF playback seconds; used only if the checkpoint includes steps."""
    cols, step = _model_input(stats, spectrum, elapsed)
    with torch.no_grad():
        pz, qz = net(torch.from_numpy(cols[None]))
    p = float(pz[0]) * float(stats['P_std']) + float(stats['P_mean'])
    q = float(qz[0]) * float(stats['Q_std']) + float(stats['Q_mean'])
    return p, q, step