"""Factored discrete Actor-Critic network for ssrf_loop control PPO."""
from __future__ import annotations

from pathlib import Path
from typing import Any, Dict, List, Optional, Sequence, Tuple, Union

import numpy as np
import torch
import torch.nn as nn
from torch.distributions import Categorical

from ssrf_loop.rl.actions import HEAD_NAMES


def _ortho_init(layer: nn.Linear, gain: float) -> nn.Linear:
    nn.init.orthogonal_(layer.weight, gain=gain)
    nn.init.constant_(layer.bias, 0.0)
    return layer


class FactoredActorCritic(nn.Module):
    """Shared MLP trunk with independent categorical heads + scalar value head."""

    def __init__(
        self,
        obs_dim: int,
        head_dims: Sequence[int],
        hidden: int = 256,
    ) -> None:
        super().__init__()
        self.obs_dim = int(obs_dim)
        self.head_dims = tuple(int(d) for d in head_dims)
        self.hidden = int(hidden)
        if self.obs_dim <= 0:
            raise ValueError(f'obs_dim must be positive, got {obs_dim}')
        if not self.head_dims or any(d <= 0 for d in self.head_dims):
            raise ValueError(f'head_dims must be positive integers, got {head_dims}')

        self.trunk = nn.Sequential(
            _ortho_init(nn.Linear(self.obs_dim, self.hidden), gain=float(np.sqrt(2.0))),
            nn.Tanh(),
            _ortho_init(nn.Linear(self.hidden, self.hidden), gain=float(np.sqrt(2.0))),
            nn.Tanh(),
        )
        self.policy_heads = nn.ModuleList(
            [_ortho_init(nn.Linear(self.hidden, dim), gain=0.01) for dim in self.head_dims]
        )
        self.value_head = _ortho_init(nn.Linear(self.hidden, 1), gain=1.0)

    def forward(self, obs: torch.Tensor) -> Tuple[List[torch.Tensor], torch.Tensor]:
        """Return ``(logits_per_head, value)`` for observation batch ``obs``."""
        features = self.trunk(obs)
        logits = [head(features) for head in self.policy_heads]
        value = self.value_head(features).squeeze(-1)
        return logits, value

    def act(
        self,
        obs: torch.Tensor,
        deterministic: bool = False,
    ) -> Tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]:
        """Sample (or argmax) factored discrete actions and return ``(actions, log_prob, entropy, value)``."""
        logits, value = self.forward(obs)
        dists = [Categorical(logits=lg) for lg in logits]
        if deterministic:
            acts = [torch.argmax(lg, dim=-1) for lg in logits]
        else:
            acts = [dist.sample() for dist in dists]
        log_prob = torch.stack([dist.log_prob(a) for dist, a in zip(dists, acts)], dim=-1).sum(dim=-1)
        entropy = torch.stack([dist.entropy() for dist in dists], dim=-1).sum(dim=-1)
        actions = torch.stack(acts, dim=-1)
        return actions, log_prob, entropy, value

    def evaluate_actions(
        self,
        obs: torch.Tensor,
        actions: torch.Tensor,
    ) -> Tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
        """Compute ``(log_prob, entropy, value)`` for a batch of stored factored actions."""
        logits, value = self.forward(obs)
        dists = [Categorical(logits=lg) for lg in logits]
        log_probs = [dist.log_prob(actions[..., i]) for i, dist in enumerate(dists)]
        entropies = [dist.entropy() for dist in dists]
        log_prob = torch.stack(log_probs, dim=-1).sum(dim=-1)
        entropy = torch.stack(entropies, dim=-1).sum(dim=-1)
        return log_prob, entropy, value


def _load_torch(path: Path, device: torch.device) -> Dict[str, Any]:
    try:
        return torch.load(path, map_location=device, weights_only=False)
    except TypeError:
        return torch.load(path, map_location=device)


def save_policy(
    path: Union[Path, str],
    model: FactoredActorCritic,
    *,
    normal_rf_delay: float = 0.4,
    alarm_timeout_s: float = 2.0,
    metadata: Optional[Dict[str, Any]] = None,
) -> None:
    """Save policy weights and architecture metadata to ``path``."""
    out = Path(path)
    out.parent.mkdir(parents=True, exist_ok=True)
    payload: Dict[str, Any] = {
        'obs_dim': int(model.obs_dim),
        'head_dims': list(model.head_dims),
        'head_names': list(HEAD_NAMES),
        'hidden': int(model.hidden),
        'normal_rf_delay': float(normal_rf_delay),
        'alarm_timeout_s': float(alarm_timeout_s),
        'state_dict': model.state_dict(),
    }
    if metadata:
        payload['metadata'] = dict(metadata)
    torch.save(payload, out)


def load_policy(
    path: Union[Path, str],
    device: Optional[torch.device] = None,
) -> Tuple[FactoredActorCritic, Dict[str, Any]]:
    """Load a saved ``FactoredActorCritic`` checkpoint."""
    dev = device if device is not None else torch.device('cpu')
    ckpt = _load_torch(Path(path), dev)
    model = FactoredActorCritic(
        obs_dim=int(ckpt['obs_dim']),
        head_dims=tuple(int(d) for d in ckpt['head_dims']),
        hidden=int(ckpt['hidden']),
    ).to(dev)
    model.load_state_dict(ckpt['state_dict'])
    model.eval()
    return model, ckpt
