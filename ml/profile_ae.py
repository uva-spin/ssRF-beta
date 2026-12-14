"""Fit the spectrum -> power-profile autoencoder.

Same data, noise, and held-out replay as ``profile_mlp``. The spectrum is
encoded to a coarse code, and the pulse program is decoded from that code alone.

  python3 -m ml.profile_ae --out results/rf_profile_ae --episodes 9
  python3 -m ml.profile_ae --data data/run_10_60_v4 --out results/rf_profile_ae
  python3 -m ml.profile_ae --out results/rf_profile_ae --episodes 20 --kfold 5
"""
import sys
from pathlib import Path

_ROOT = Path(__file__).resolve().parents[1]
if str(_ROOT) not in sys.path:
    sys.path.insert(0, str(_ROOT))

import torch
import torch.nn as nn
import torch.nn.functional as F

import ml.profile_mlp as profile_mlp


def _down(x):
    if x.shape[-1] < 2:
        return x
    return F.max_pool1d(x, 2)


class _Block(nn.Module):
    def __init__(self, cin, cout):
        super().__init__()
        self.net = nn.Sequential(
            nn.Conv1d(cin, cout, 5, padding=2),
            nn.GroupNorm(8, cout),
            nn.GELU(),
        )

    def forward(self, x):
        return self.net(x)


class PulseAutoencoder(nn.Module):
    """Ps spectrum to a unit-interval power profile.

    ``hidden`` is the first conv width and must be a multiple of 8. Three
    pools compress the spectrum; the decoder never sees the encoder maps.
    """

    def __init__(self, obs_dim, action_dim, hidden=32):
        super().__init__()
        if int(action_dim) != int(obs_dim):
            raise ValueError("action is the power profile")
        width = int(hidden)
        if width < 8 or width % 8 != 0:
            raise ValueError("hidden must be a multiple of 8 and at least 8")
        self.obs_dim = int(obs_dim)
        self.enc1 = _Block(1, width)
        self.enc2 = _Block(width, 2 * width)
        self.enc3 = _Block(2 * width, 4 * width)
        self.code = _Block(4 * width, 4 * width)
        self.dec3 = _Block(4 * width, 2 * width)
        self.dec2 = _Block(2 * width, width)
        self.dec1 = _Block(width, width)
        self.profile = nn.Conv1d(width, 1, 1)

    def raw(self, obs):
        x = obs.unsqueeze(1)
        fine = self.enc1(x)
        level = self.enc2(_down(fine))
        coarse = self.enc3(_down(level))
        code = self.code(_down(coarse))
        up = self.dec3(F.interpolate(code, size=coarse.shape[-1], mode="linear", align_corners=False))
        up = self.dec2(F.interpolate(up, size=level.shape[-1], mode="linear", align_corners=False))
        up = self.dec1(F.interpolate(up, size=self.obs_dim, mode="linear", align_corners=False))
        return self.profile(up).squeeze(1)

    def forward(self, obs):
        return self.raw(obs).clamp(0.0, 1.0)


def main():
    profile_mlp.main(
        actor_cls=PulseAutoencoder,
        hidden_default=32,
        description=__doc__,
        hidden_help="conv width, a multiple of 8 (default %(default)s); the code is four times this wide",
    )


if __name__ == "__main__":
    main()
