import numpy as np
import torch

from ml.profile_mlp import Actor
from ssrf_loop.constants import STEP_DT


class LstmPQ(torch.nn.Module):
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


def load_lstm(path):
    ckpt = _load_torch(path)
    stats = ckpt['stats']
    if stats.get('inputs') != 'spectra,steps':
        raise ValueError(f'{path} inputs are {stats.get("inputs")}, expected spectra,steps')
    net = LstmPQ(int(ckpt['input_size']), int(ckpt['hidden_size']),
                 int(ckpt['num_layers']), float(ckpt['dropout']))
    net.load_state_dict(ckpt['model_state_dict'])
    net.eval()
    return net, stats


def load_actor(path):
    ckpt = _load_torch(path)
    actor = Actor(int(ckpt['obs_dim']), int(ckpt['action_dim']), hidden=int(ckpt['hidden']))
    actor.load_state_dict(ckpt['state_dict'])
    actor.eval()
    bounds = (float(ckpt['u_max']), float(ckpt['t_min']), float(ckpt['t_max']))
    return actor, bounds, int(ckpt['obs_dim'])


def predict_lstm(net, stats, spectrum, elapsed):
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