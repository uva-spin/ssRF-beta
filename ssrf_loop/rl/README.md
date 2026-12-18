# ssrf_loop.rl — Closed-Loop Tensor Polarization RL Control

Headless reinforcement learning package for high-level control above the frozen `ssrf_loop` polarization Bi-LSTM (`lstm.pth`) and RF profile Actor (`rf.pt`).

## Layout

| Module | Role |
|--------|------|
| `rf_masks.py` | Mirror-safe `peak`, `pedestal`, and `both` boolean masks on `model.Rplus` |
| `actions.py` | Factored discrete `ActionSpace` and `LoopAction` (`dnp`, `rf_region`, `alarm`) |
| `observe.py` | Deploy-realistic `ObservationBuilder` and Welford `RunningNorm` (`obs_norm.json`) |
| `env.py` | Headless `LoopControlEnv` integrating `IdealBinModel` via `ssrf_loop.sim` |
| `policy.py` | `FactoredActorCritic` (shared MLP trunk, 4 categorical heads, scalar value head) |
| `train.py` | On-policy PyTorch PPO trainer CLI |
| `eval.py` | Held-out `P0` grid evaluation against `random`, `always_both_dnp_on`, and one-step oracle baselines |

## Quick Start

Train a policy:

```bash
python3 -m ssrf_loop.rl.train --out results/loop_rl --episodes 500 --steps 32
```

Evaluate a trained checkpoint against baselines:

```bash
python3 -m ssrf_loop.rl.eval --policy results/loop_rl/policy.pt --out results/loop_rl/eval.json
```

Run tests:

```bash
pytest -v tests/test_loop_rl_masks.py tests/test_loop_rl_env.py
```

---

## Training Loop Walkthrough (`train.py`)

Training uses **on-policy PPO (Proximal Policy Optimization)**. Each outer iteration executes two phases:

1. **Rollout collection:** run `episodes_per_update` (default `4`) simulated episodes using the *current* policy, storing every transition in a fresh `RolloutBuffer`.
2. **PPO update:** compute Generalized Advantage Estimates (GAE) over those transitions, run several minibatch gradient steps on the actor-critic network, discard the buffer, and repeat.

### 1. Setup (`train`)

- `LoopControlEnv` loads the material (`d_butanol_matched` by default) and the **frozen** Bi-LSTM (`lstm.pth`) and RF profile Actor (`rf.pt`) once. Neither frozen model is updated during RL training.
- `FactoredActorCritic` uses a shared 2-layer `Tanh` MLP (`obs_dim = 512` → `256` → `256`, orthogonal initialization) feeding:
  - **3 independent discrete policy heads** with dimensions `(2, 4, 2)`:
    - `dnp`: `off` / `on`
    - `rf_region`: `skip` / `peak` / `pedestal` / `both`
    - `alarm`: `no` / `yes` — also the data-timeout signal. Delay is **not** trained; the environment applies a hardcoded wait keyed off this flag (`normal_rf_delay` when `alarm=no`, `alarm_timeout_s` when `alarm=yes`).
  - **1 scalar value head** $V_\theta(s)$ estimating expected future discounted reward from state $s$.

### 2. Rollout Collection

Inside `while episodes_done < ppo_cfg.episodes:`, the trainer collects `episodes_per_update` episodes with `policy.eval()` and `torch.no_grad()`:

1. **`env.reset(seed=..., update_obs_norm=True)`**:
   - Samples an initial polarization `p0` uniformly from `p0_range` (`0.30–0.60`).
   - With probability `history_prob` (default `0.5`), applies a short random RF burn + wait so episodes also start from off-Boltzmann states.
   - Measures the spectrum, runs the frozen LSTM + RF Actor, and packs a 512-dim observation (`500` peak-normalized spectrum bins + `12` deploy-realistic loop/inference scalars — never `true_p` or `true_q`).
   - Updates online Welford normalization stats (`RunningNorm`).
2. **`policy.act(obs_t, deterministic=False)`**:
   - Samples one action index from each of the 4 categorical heads.
   - Because the heads are conditionally independent given the state, the joint log-probability is the sum across heads:

     $$\log \pi_{\text{old}}(a \mid s) = \sum_{h \in \{\text{dnp},\,\text{rf},\,\text{alarm}\}} \log \pi_h(a_h \mid s)$$

   - Records the critic's value estimate $V(s_t)$.
3. **`env.step(act_np, update_obs_norm=True)`**:
   - Applies `rf_region` masking (`skip`, `peak`, `pedestal`, or `both`) to the RF Actor's inferred program, zeros bins below the 1% power cut (`zero_weak_rf_bins`), and either calls `play(...)` or coasts for the inferred duration on `skip` (so skipping still costs opportunity time).
   - Selects the hardcoded wait from the alarm flag (`normal_rf_delay` or `alarm_timeout_s`), then coasts for `delay + sweeps * sweep_delay` with `dnp` on/off while acquiring the next simulated NMR average.
   - Computes reward from the simulator's **true** tensor polarization $Q$:

     $$r_t = (Q_{\text{after}} - Q_{\text{before}}) - \text{alarm\_penalty} \cdot \mathbb{1}[\text{alarm}] + \text{positive\_q\_bonus} \cdot \max(Q_{\text{after}}, 0)$$

   - Runs the frozen LSTM + RF Actor on the newly measured spectrum to produce `next_obs`.
4. **Horizon bootstrapping**:
   - If an episode ends because of time truncation (`max_steps` or `plateau`) rather than hitting `q_target`, the buffer stores $V(s_{\text{next}})$ as `bootstrap_value` instead of `0.0` so the critic does not assume future value drops to zero at the step limit.

With default `--episodes-per-update 4 --steps 32`, each `RolloutBuffer` contains $4 \times 32 = 128$ transitions.

### 3. Advantage Estimation (`RolloutBuffer.compute_gae`)

Walking backward from the last transition to the first:

- **TD residual:**

  $$\delta_t = r_t + \gamma V(s_{t+1}) - V(s_t)$$

- **Generalized Advantage Estimate (GAE):**

  $$A_t = \delta_t + \gamma \lambda (1 - \text{done}_t) A_{t+1}$$

  Setting `non_terminal = 0.0` when `dones[t]` is `True` prevents advantage credit from leaking across episode boundaries.
- **Value targets:** $R_t = A_t + V(s_t)$.
- Before optimization, advantages are standardized to zero mean and unit variance across the rollout batch.

### 4. Clipped PPO Optimization (`ppo_update`)

For `ppo_epochs` (default `4`) passes over the shuffled buffer in minibatches of `minibatch_size` (default `64`):

- **Probability ratio:**

  $$\rho_t(\theta) = \exp\!\left(\log \pi_\theta(a_t \mid s_t) - \log \pi_{\text{old}}(a_t \mid s_t)\right)$$

- **Clipped surrogate policy loss:**

  $$L_{\pi}(\theta) = -\mathbb{E}\!\left[\min\!\left(\rho_t A_t,\; \operatorname{clip}(\rho_t,\, 1 - \epsilon,\, 1 + \epsilon)\, A_t\right)\right]$$

  With $\epsilon = 0.2$, this increases probability on positive-advantage actions and decreases it on negative-advantage actions while keeping updates bounded near the rollout policy.
- **Value loss:** $L_V(\theta) = \frac{1}{2}\,\mathbb{E}\!\left[(V_\theta(s_t) - R_t)^2\right]$, weighted by `value_coef` (`0.5`).
- **Entropy bonus:** sum of categorical entropies across all 3 heads (starting near $\ln 2 + \ln 4 + \ln 2 \approx 2.77$ when uniform), weighted by `-entropy_coef` (`-0.01`) to sustain exploration early in training.
- **Combined objective & gradient clipping:**

  $$L(\theta) = L_\pi(\theta) + c_V L_V(\theta) - c_H H(\pi_\theta)$$

  Gradients are clipped to global norm `max_grad_norm` (`0.5`) before `optimizer.step()`.

### 5. Checkpoints and Log Output

After every update, `train.py` writes:

- `policy.pt` + `obs_norm.json`: latest policy weights and observation normalizer.
- `best_policy.pt` + `best_obs_norm.json`: updated whenever `mean_terminal_q` reaches a new high.
- `train_summary.json` (at the end of training): configuration and full per-update metrics history.

Console log fields per update:

| Field | Meaning |
|-------|---------|
| `ret` | Mean episode return ($\sum \Delta Q - \text{alarm penalties}$) |
| `termQ` | Mean final true $Q$ across the update's episodes |
| `dQ` | Mean net $Q_{\text{final}} - Q_{\text{initial}}$ |
| `alarm` | Percentage of steps where the alarm / data-timeout head fired |
| `dnp(on)` | Steps in the batch choosing DNP on out of total batch steps |
| `rf(skip/pk/ped/both)` | Action counts across the 4 `rf_region` choices |
| `ent` | Mean total policy entropy across the 3 heads |

---

## Future `LoopEngine` Integration Hook

When integrating a trained policy into the live `LoopEngine` later, add `LoopEngine.command('policy', action: LoopAction)` to gate `_apply_models(..., enqueue=not action.skip_rf)` and apply `action.apply(packet, masks)` in `_begin`, matching `LoopControlEnv.step`.
