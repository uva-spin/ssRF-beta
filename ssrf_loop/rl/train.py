"""On-policy PPO trainer for high-level ssrf_loop tensor polarization control.

Example:
  python -m ssrf_loop.rl.train --out results/loop_rl --episodes 500 --steps 32
"""
from __future__ import annotations

import argparse
import json
import time
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Dict, List, Optional, Sequence, Tuple

import numpy as np
import torch
import torch.nn as nn

from ssrf_loop.constants import LSTM_WEIGHTS, RF_PROFILE_WEIGHTS
from ssrf_loop.rl.actions import HEAD_NAMES
from ssrf_loop.rl.env import EnvConfig, LoopControlEnv
from ssrf_loop.rl.policy import FactoredActorCritic, save_policy
from ssrf_loop.rl.rf_masks import RF_REGIONS
from ssrf_realtime.presets import DEFAULT as DEFAULT_MATERIAL


@dataclass
class PPOConfig:
    episodes: int = 500
    episodes_per_update: int = 4
    ppo_epochs: int = 4
    minibatch_size: int = 64
    hidden: int = 256
    lr: float = 3e-4
    gamma: float = 0.99
    gae_lambda: float = 0.95
    clip_eps: float = 0.2
    value_coef: float = 0.5
    entropy_coef: float = 0.01
    max_grad_norm: float = 0.5
    seed: int = 0
    device: str = 'cpu'
    log_every: int = 1


class RolloutBuffer:
    """Stores on-policy episodes and computes GAE advantages per episode."""

    def __init__(self) -> None:
        self.obs: List[np.ndarray] = []
        self.actions: List[np.ndarray] = []
        self.log_probs: List[float] = []
        self.rewards: List[float] = []
        self.values: List[float] = []
        self.dones: List[bool] = []
        self.bootstrap_values: List[float] = []

    def add(
        self,
        obs: np.ndarray,
        action: np.ndarray,
        log_prob: float,
        reward: float,
        value: float,
        done: bool,
        bootstrap_value: float,
    ) -> None:
        self.obs.append(np.asarray(obs, dtype=np.float32))
        self.actions.append(np.asarray(action, dtype=np.int64))
        self.log_probs.append(float(log_prob))
        self.rewards.append(float(reward))
        self.values.append(float(value))
        self.dones.append(bool(done))
        self.bootstrap_values.append(float(bootstrap_value))

    def __len__(self) -> int:
        return len(self.rewards)

    def compute_gae(
        self,
        gamma: float,
        gae_lambda: float,
    ) -> Tuple[np.ndarray, np.ndarray]:
        n = len(self.rewards)
        advantages = np.zeros(n, dtype=np.float32)
        gae = 0.0
        for t in reversed(range(n)):
            if self.dones[t]:
                next_val = self.bootstrap_values[t]
                non_terminal = 0.0
            else:
                next_val = self.values[t + 1] if (t + 1) < n else self.bootstrap_values[t]
                non_terminal = 1.0
            delta = self.rewards[t] + gamma * next_val - self.values[t]
            gae = delta + gamma * gae_lambda * non_terminal * gae
            advantages[t] = gae
        returns = advantages + np.asarray(self.values, dtype=np.float32)
        return advantages, returns


def _action_histogram(
    actions: Sequence[np.ndarray],
    head_dims: Tuple[int, int, int],
) -> Dict[str, Dict[str, int]]:
    arr = np.asarray(actions, dtype=np.int64).reshape(-1, 3)
    labels = {
        'dnp': ('off', 'on'),
        'rf_region': RF_REGIONS,
        'alarm': ('no', 'yes'),
    }
    hist: Dict[str, Dict[str, int]] = {}
    for i, (name, dim) in enumerate(zip(HEAD_NAMES, head_dims)):
        counts = np.bincount(arr[:, i], minlength=dim)
        hist[name] = {labels[name][j]: int(counts[j]) for j in range(dim)}
    return hist


def ppo_update(
    policy: FactoredActorCritic,
    optimizer: torch.optim.Optimizer,
    buffer: RolloutBuffer,
    cfg: PPOConfig,
    device: torch.device,
    rng: np.random.Generator,
) -> Dict[str, float]:
    """Run ``cfg.ppo_epochs`` of clipped surrogate PPO updates on ``buffer``."""
    advantages, returns = buffer.compute_gae(cfg.gamma, cfg.gae_lambda)
    obs_t = torch.as_tensor(np.stack(buffer.obs), dtype=torch.float32, device=device)
    act_t = torch.as_tensor(np.stack(buffer.actions), dtype=torch.int64, device=device)
    old_lp_t = torch.as_tensor(buffer.log_probs, dtype=torch.float32, device=device)
    ret_t = torch.as_tensor(returns, dtype=torch.float32, device=device)
    adv_t = torch.as_tensor(advantages, dtype=torch.float32, device=device)
    if adv_t.numel() > 1:
        adv_t = (adv_t - adv_t.mean()) / (adv_t.std(unbiased=False) + 1e-8)

    n = int(obs_t.shape[0])
    mb_size = max(1, min(int(cfg.minibatch_size), n))
    pi_losses: List[float] = []
    v_losses: List[float] = []
    entropies: List[float] = []

    policy.train()
    for _ in range(int(cfg.ppo_epochs)):
        perm = rng.permutation(n)
        for start in range(0, n, mb_size):
            idx = perm[start:start + mb_size]
            new_lp, entropy, value = policy.evaluate_actions(obs_t[idx], act_t[idx])
            ratio = torch.exp(new_lp - old_lp_t[idx])
            surr1 = ratio * adv_t[idx]
            surr2 = torch.clamp(ratio, 1.0 - cfg.clip_eps, 1.0 + cfg.clip_eps) * adv_t[idx]
            pi_loss = -torch.min(surr1, surr2).mean()
            v_loss = 0.5 * torch.mean((value - ret_t[idx]) ** 2)
            ent = entropy.mean()
            loss = pi_loss + cfg.value_coef * v_loss - cfg.entropy_coef * ent

            optimizer.zero_grad()
            loss.backward()
            nn.utils.clip_grad_norm_(policy.parameters(), float(cfg.max_grad_norm))
            optimizer.step()

            pi_losses.append(float(pi_loss.item()))
            v_losses.append(float(v_loss.item()))
            entropies.append(float(ent.item()))
    policy.eval()
    return {
        'policy_loss': float(np.mean(pi_losses)) if pi_losses else 0.0,
        'value_loss': float(np.mean(v_losses)) if v_losses else 0.0,
        'entropy': float(np.mean(entropies)) if entropies else 0.0,
    }


def train(
    out_dir: Path,
    env_cfg: EnvConfig,
    ppo_cfg: PPOConfig,
) -> Dict[str, Any]:
    """Train a ``FactoredActorCritic`` with PPO and write checkpoints to ``out_dir``."""
    out = Path(out_dir)
    out.mkdir(parents=True, exist_ok=True)

    torch.manual_seed(int(ppo_cfg.seed))
    np.random.seed(int(ppo_cfg.seed))
    rng = np.random.default_rng(int(ppo_cfg.seed))
    device = torch.device(ppo_cfg.device)

    env = LoopControlEnv(env_cfg, device=device)
    policy = FactoredActorCritic(
        obs_dim=env.obs_dim,
        head_dims=env.action_space.head_dims,
        hidden=int(ppo_cfg.hidden),
    ).to(device)
    optimizer = torch.optim.Adam(policy.parameters(), lr=float(ppo_cfg.lr))

    episodes_done = 0
    update_idx = 0
    best_terminal_q = -float('inf')
    history: List[Dict[str, Any]] = []
    t_start = time.perf_counter()

    while episodes_done < int(ppo_cfg.episodes):
        batch_eps = min(int(ppo_cfg.episodes_per_update), int(ppo_cfg.episodes) - episodes_done)
        buffer = RolloutBuffer()
        ep_returns: List[float] = []
        ep_terminal_q: List[float] = []
        ep_delta_q: List[float] = []
        ep_alarms = 0
        ep_steps = 0

        policy.eval()
        for _ in range(batch_eps):
            ep_seed = int(rng.integers(0, 2**31 - 1))
            obs, reset_info = env.reset(seed=ep_seed, update_obs_norm=True)
            init_q = float(reset_info['true_q'])
            ep_ret = 0.0
            last_q = init_q
            done = False
            while not done:
                obs_t = torch.as_tensor(obs, dtype=torch.float32, device=device).unsqueeze(0)
                with torch.no_grad():
                    act_t, lp_t, _ent_t, val_t = policy.act(obs_t, deterministic=False)
                act_np = act_t.squeeze(0).cpu().numpy()
                next_obs, reward, done, info = env.step(act_np, update_obs_norm=True)

                # Bootstrap value on horizon truncation (max_steps / plateau), zero on target hit.
                if done and info.get('termination_reason') != 'q_target':
                    next_t = torch.as_tensor(next_obs, dtype=torch.float32, device=device).unsqueeze(0)
                    with torch.no_grad():
                        _logits, next_v = policy.forward(next_t)
                    bootstrap = float(next_v.item())
                else:
                    bootstrap = 0.0

                buffer.add(
                    obs=obs,
                    action=act_np,
                    log_prob=float(lp_t.item()),
                    reward=reward,
                    value=float(val_t.item()),
                    done=done,
                    bootstrap_value=bootstrap,
                )
                ep_ret += reward
                last_q = float(info['true_q'])
                ep_alarms += int(bool(info['alarm']))
                ep_steps += 1
                obs = next_obs

            ep_returns.append(ep_ret)
            ep_terminal_q.append(last_q)
            ep_delta_q.append(last_q - init_q)
            episodes_done += 1

        losses = ppo_update(policy, optimizer, buffer, ppo_cfg, device, rng)
        update_idx += 1

        mean_ret = float(np.mean(ep_returns))
        mean_term_q = float(np.mean(ep_terminal_q))
        mean_dq = float(np.mean(ep_delta_q))
        alarm_rate = float(ep_alarms) / float(max(ep_steps, 1))
        hist = _action_histogram(buffer.actions, env.action_space.head_dims)

        record = {
            'update': update_idx,
            'episodes': episodes_done,
            'steps': ep_steps,
            'mean_return': mean_ret,
            'mean_terminal_q': mean_term_q,
            'mean_delta_q': mean_dq,
            'alarm_rate': alarm_rate,
            'action_histogram': hist,
            **losses,
            'elapsed_s': float(time.perf_counter() - t_start),
        }
        history.append(record)

        meta = {
            'material': env_cfg.material,
            'episodes': episodes_done,
            'max_steps': int(env_cfg.max_steps),
            'mean_terminal_q': mean_term_q,
            'mean_return': mean_ret,
        }
        save_policy(
            out / 'policy.pt',
            policy,
            normal_rf_delay=env_cfg.normal_rf_delay,
            alarm_timeout_s=env_cfg.alarm_timeout_s,
            metadata=meta,
        )
        env.obs_builder.normalizer.save(out / 'obs_norm.json')

        if mean_term_q >= best_terminal_q:
            best_terminal_q = mean_term_q
            save_policy(
                out / 'best_policy.pt',
                policy,
                normal_rf_delay=env_cfg.normal_rf_delay,
                alarm_timeout_s=env_cfg.alarm_timeout_s,
                metadata=meta,
            )
            env.obs_builder.normalizer.save(out / 'best_obs_norm.json')

        if update_idx % max(1, int(ppo_cfg.log_every)) == 0 or episodes_done >= int(ppo_cfg.episodes):
            rf_h = hist['rf_region']
            dnp_h = hist['dnp']
            print(
                f'update {update_idx:4d}  ep {episodes_done:4d}/{ppo_cfg.episodes}  '
                f'ret={mean_ret:+.4f}  termQ={mean_term_q:+.4f}  dQ={mean_dq:+.4f}  '
                f'alarm={100.0 * alarm_rate:4.1f}%  '
                f'dnp(on)={dnp_h["on"]}/{ep_steps}  '
                f'rf(skip/pk/ped/both)={rf_h["skip"]}/{rf_h["peak"]}/{rf_h["pedestal"]}/{rf_h["both"]}  '
                f'ent={losses["entropy"]:.3f}',
                flush=True,
            )

    summary = {
        'material': env_cfg.material,
        'p0_range': list(env_cfg.p0_range),
        'max_steps': int(env_cfg.max_steps),
        'normal_rf_delay': float(env_cfg.normal_rf_delay),
        'alarm_timeout_s': float(env_cfg.alarm_timeout_s),
        'alarm_penalty': float(env_cfg.alarm_penalty),
        'positive_q_bonus': float(env_cfg.positive_q_bonus),
        'episodes': int(ppo_cfg.episodes),
        'best_mean_terminal_q': float(best_terminal_q),
        'policy_path': str(out / 'policy.pt'),
        'obs_norm_path': str(out / 'obs_norm.json'),
        'history': history,
    }
    (out / 'train_summary.json').write_text(json.dumps(summary, indent=2) + '\n')
    return summary


def build_arg_parser() -> argparse.ArgumentParser:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument('--out', type=Path, default=Path('results/loop_rl'))
    ap.add_argument('--episodes', type=int, default=500)
    ap.add_argument('--steps', type=int, default=32, help='max control steps per episode')
    ap.add_argument('--material', default=DEFAULT_MATERIAL)
    ap.add_argument('--polarization', type=Path, default=LSTM_WEIGHTS)
    ap.add_argument('--rf-profile', type=Path, default=RF_PROFILE_WEIGHTS)
    ap.add_argument('--p0-range', type=float, nargs=2, default=(0.30, 0.60), metavar=('LO', 'HI'))
    ap.add_argument(
        '--normal-rf-delay', type=float, default=None,
        help='hardcoded wait when alarm=no (default: Cfg.rf_delay)',
    )
    ap.add_argument(
        '--alarm-timeout', type=float, default=2.0,
        help='hardcoded data-timeout wait when alarm=yes (seconds)',
    )
    ap.add_argument('--nmr-noise', type=float, default=0.0)
    ap.add_argument('--alarm-penalty', type=float, default=0.05)
    ap.add_argument('--positive-q-bonus', type=float, default=0.0)
    ap.add_argument('--history-prob', type=float, default=0.5)
    ap.add_argument('--max-program-duration', type=float, default=None)
    ap.add_argument('--episodes-per-update', type=int, default=4)
    ap.add_argument('--ppo-epochs', type=int, default=4)
    ap.add_argument('--minibatch-size', type=int, default=64)
    ap.add_argument('--hidden', type=int, default=256)
    ap.add_argument('--lr', type=float, default=3e-4)
    ap.add_argument('--gamma', type=float, default=0.99)
    ap.add_argument('--gae-lambda', type=float, default=0.95)
    ap.add_argument('--clip-eps', type=float, default=0.2)
    ap.add_argument('--value-coef', type=float, default=0.5)
    ap.add_argument('--entropy-coef', type=float, default=0.01)
    ap.add_argument('--max-grad-norm', type=float, default=0.5)
    ap.add_argument('--seed', type=int, default=0)
    ap.add_argument('--device', default='cpu')
    ap.add_argument('--log-every', type=int, default=1)
    return ap


def main(argv: Optional[Sequence[str]] = None) -> int:
    args = build_arg_parser().parse_args(argv)
    env_kwargs = dict(
        material=args.material,
        polarization_ckpt=args.polarization,
        rf_profile_ckpt=args.rf_profile,
        p0_range=(float(args.p0_range[0]), float(args.p0_range[1])),
        max_steps=int(args.steps),
        alarm_timeout_s=float(args.alarm_timeout),
        nmr_noise=float(args.nmr_noise),
        alarm_penalty=float(args.alarm_penalty),
        positive_q_bonus=float(args.positive_q_bonus),
        history_prob=float(args.history_prob),
        max_program_duration=args.max_program_duration,
        seed=int(args.seed),
    )
    if args.normal_rf_delay is not None:
        env_kwargs['normal_rf_delay'] = float(args.normal_rf_delay)
    env_cfg = EnvConfig(**env_kwargs)
    ppo_cfg = PPOConfig(
        episodes=int(args.episodes),
        episodes_per_update=int(args.episodes_per_update),
        ppo_epochs=int(args.ppo_epochs),
        minibatch_size=int(args.minibatch_size),
        hidden=int(args.hidden),
        lr=float(args.lr),
        gamma=float(args.gamma),
        gae_lambda=float(args.gae_lambda),
        clip_eps=float(args.clip_eps),
        value_coef=float(args.value_coef),
        entropy_coef=float(args.entropy_coef),
        max_grad_norm=float(args.max_grad_norm),
        seed=int(args.seed),
        device=str(args.device),
        log_every=int(args.log_every),
    )
    train(args.out, env_cfg, ppo_cfg)
    return 0


if __name__ == '__main__':
    raise SystemExit(main())
