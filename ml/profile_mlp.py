"""Fit the spectrum -> power-profile actor.

``--data`` trains on that dataset's spectra and programs. Without it, training
samples a P grid, builds each Boltzmann equilibrium, and labels it with
``design_from_model`` (this repo's tensor optimizer and ``FrozenDynamics``).
The fit then redraws Gaussian noise on those spectra each Adam step and keeps
the designed program as the target. ``POWER_CAP`` limits the sum of the per-bin
commands (``None`` keeps the dataset config). Held-out replays use ``PhysicsEvaluator``.

  python3 -m ml.rf_profile_rl --out results/rf_profile_rl --episodes 9
  python3 -m ml.rf_profile_rl --data data/run_10_60_v4 --out results/rf_profile_rl
  python3 -m ml.rf_profile_rl --out results/rf_profile_rl --episodes 20 --kfold 5
"""
import argparse
import json
import sys
from pathlib import Path

_ROOT = Path(__file__).resolve().parents[1]
if str(_ROOT) not in sys.path:
    sys.path.insert(0, str(_ROOT))

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.ticker import MultipleLocator
import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F

from ml.physics_eval import PhysicsEvaluator
from ssrf_realtime import datagen
from ssrf_realtime.material_config import MaterialConfig
from ssrf_realtime.presets import material_path

NOISE_DRAWS = 8
BATCH_SIZE = 32
POWER_CAP = 1.0
_INK = "#1a1a1a"
_BLUE = "#1d4e89"
_RED = "#b42318"
PUBLICATION_RC = {
    "font.family": "serif",
    "font.serif": ["STIXGeneral", "STIX", "Times New Roman", "DejaVu Serif"],
    "mathtext.fontset": "stix",
    "font.size": 11,
    "axes.labelsize": 12,
    "axes.linewidth": 0.8,
    "axes.titlesize": 11,
    "xtick.labelsize": 10.5,
    "ytick.labelsize": 10.5,
    "xtick.direction": "in",
    "ytick.direction": "in",
    "xtick.top": True,
    "ytick.right": True,
    "xtick.major.size": 4.0,
    "ytick.major.size": 4.0,
    "xtick.minor.size": 2.2,
    "ytick.minor.size": 2.2,
    "xtick.major.width": 0.8,
    "ytick.major.width": 0.8,
    "xtick.minor.width": 0.6,
    "ytick.minor.width": 0.6,
    "legend.fontsize": 10,
    "legend.frameon": False,
    "axes.grid": False,
    "pdf.fonttype": 42,
    "ps.fonttype": 42,
    "savefig.bbox": "tight",
    "savefig.pad_inches": 0.03,
}


def style_publication_axes(ax):
    ax.set_axisbelow(True)
    ax.tick_params(which="both", top=True, right=True, direction="in")
    ax.grid(True, which="major", color="#b7b7b7", lw=0.6, alpha=0.85, zorder=0)
    ax.grid(True, which="minor", color="#d5d5d5", lw=0.4, alpha=0.7, zorder=0)
    for spine in ax.spines.values():
        spine.set_linewidth(0.8)
        spine.set_zorder(6)


class Actor(nn.Module):
    """Ps spectrum to a unit-interval power profile."""

    def __init__(self, obs_dim, action_dim, hidden=256):
        super().__init__()
        self.net = nn.Sequential(
            nn.Linear(obs_dim, hidden),
            nn.ReLU(),
            nn.Linear(hidden, hidden),
            nn.ReLU(),
            nn.Linear(hidden, action_dim),
        )

    def raw(self, obs):
        return self.net(obs)

    def forward(self, obs):
        return self.raw(obs).clamp(0.0, 1.0)


def encode_action(powers, u_max):
    return np.clip(np.asarray(powers, np.float64) / float(u_max), 0.0, 1.0).astype(np.float32)


def decode_action(action, u_max):
    return np.clip(np.asarray(action, np.float64), 0.0, 1.0) * float(u_max)


def action_bounds(powers, duration, evaluator):
    """Unit box that round-trips the stored programs through the evaluator's duration clip."""
    peak = float(np.max(powers))
    if peak <= 0.0:
        raise ValueError("training powers are all zero")
    t_min, t_max = float(evaluator.t_min), float(evaluator.t_max)
    dmin, dmax = float(np.min(duration)), float(np.max(duration))
    if dmin < t_min:
        t_min = dmin
    if dmax > t_max:
        t_max = dmax
    evaluator.t_min, evaluator.t_max = t_min, t_max
    return peak, t_min, t_max


def loss_split(n, val_fraction=0.1):
    """Interleaved holdout so the validation rows span the P0 grid."""
    n = int(n)
    idx = np.arange(n)
    if n < 2:
        return idx, np.zeros(0, dtype=int)
    stride = max(int(round(1.0 / float(val_fraction))), 2)
    val = np.arange(0, n, stride)
    if val.size == 0 or val.size >= n:
        val = np.array([n - 1])
    train = np.setdiff1d(idx, val)
    return train, val


def fit_actor(actor, obs, actions, *, lr, steps, noise_std, device, tag="", val_obs=None, val_actions=None):
    """Fit clean and noisy Ps to the same stored action. Each Adam step uses 32 rows.

    Returns the best max-abs action error and the per-step train (and validation) loss.
    """
    x_clean = torch.as_tensor(np.asarray(obs), dtype=torch.float32, device=device)
    y = torch.as_tensor(np.asarray(actions), dtype=torch.float32, device=device)
    x_val = y_val = None
    if val_obs is not None and len(val_obs):
        x_val = torch.as_tensor(np.asarray(val_obs), dtype=torch.float32, device=device)
        y_val = torch.as_tensor(np.asarray(val_actions), dtype=torch.float32, device=device)
    opt = torch.optim.Adam(actor.parameters(), lr=lr)
    best_err = float("inf")
    best_state = None
    std = float(noise_std)
    n_steps = int(steps)
    n = int(x_clean.shape[0])
    order = torch.arange(n, device=device)
    cursor = n
    history = {"step": [], "train": [], "val": []}

    def objective(x, target):
        pred = actor.raw(x)
        loss = F.mse_loss(pred, target)
        if std > 0.0:
            noise = torch.randn(NOISE_DRAWS, *x.shape, device=device) * std
            pred_n = actor.raw((x.unsqueeze(0) + noise).reshape(-1, x.shape[-1]))
            target_n = target.unsqueeze(0).expand(NOISE_DRAWS, -1, -1).reshape(-1, target.shape[-1])
            loss = loss + F.mse_loss(pred_n, target_n)
        return loss

    for step in range(n_steps):
        if n > BATCH_SIZE:
            if cursor + BATCH_SIZE > n:
                order = torch.randperm(n, device=device)
                cursor = 0
            idx = order[cursor:cursor + BATCH_SIZE]
            cursor += BATCH_SIZE
            xb, yb = x_clean[idx], y[idx]
        else:
            xb, yb = x_clean, y
        loss = objective(xb, yb)
        opt.zero_grad()
        loss.backward()
        opt.step()
        history["step"].append(step + 1)
        history["train"].append(float(loss.detach()))
        if x_val is not None:
            with torch.no_grad():
                history["val"].append(float(objective(x_val, y_val)))
        if (step + 1) % 200 != 0 and step + 1 != n_steps:
            continue
        with torch.no_grad():
            err = float((actor.forward(x_clean) - y).abs().max())
        if err < best_err:
            best_err = err
            best_state = {k: v.detach().cpu().clone() for k, v in actor.state_dict().items()}
        prefix = f"{tag} " if tag else ""
        val_msg = f"  val={history['val'][-1]:.3e}" if history["val"] else ""
        print(
            f"{prefix}fit {step + 1}/{n_steps}  loss={history['train'][-1]:.3e}{val_msg}  "
            f"max|err|={err:.3e}  best={best_err:.3e}",
            flush=True,
        )
        if best_err <= 1e-4:
            break
    if best_state is not None:
        actor.load_state_dict(best_state)
    return best_err, history


def predict_actions(actor, obs, device):
    actor.eval()
    with torch.no_grad():
        x = torch.as_tensor(np.asarray(obs), dtype=torch.float32, device=device)
        return actor(x).cpu().numpy()


def polarization_grid(p_min, p_max, episodes, default_range):
    if p_min is None or p_max is None:
        lo, hi = float(default_range[0]), float(default_range[1])
    elif p_min <= p_max:
        lo, hi = float(p_min), float(p_max)
    else:
        lo, hi = float(p_max), float(p_min)
    return np.unique(np.round(np.linspace(lo, hi, max(int(episodes), 1)), 6))


def load_dataset_rows(data_dir):
    """Spectra and programs stored in a dataset directory, in sample-id order."""
    fields = ("spectrum", "powers", "duration", "p0", "populations", "state_P", "state_Q")
    data = datagen.load_dataset(Path(data_dir), ["sample_id", *fields])
    n = len(data["spectrum"])
    return [{k: data[k][i] for k in fields} for i in range(n)]


def training_config(data_dir, material_name, preset):
    """Material and optimizer settings from a dataset manifest, or a preset material."""
    if data_dir:
        manifest = json.loads((Path(data_dir) / "manifest.json").read_text())
        name = material_name or manifest["config"]["materials"][0]
        mat = MaterialConfig.from_dict(manifest["materials"][name])
        cfg = datagen.merged_config(manifest["config"])
    else:
        name = material_name or "d_butanol_matched"
        mat = MaterialConfig.load(material_path(name))
        cfg = datagen.merged_config({"materials": [name]})
    if preset:
        cfg["design"]["preset"] = preset
        cfg = datagen.merged_config(cfg)
    return name, mat, cfg


def sample_targets(polarizations, mat, cfg, seed):
    rows = []
    for i, p0 in enumerate(polarizations):
        work = MaterialConfig.from_dict(mat.to_dict())
        work.parameters.update(p0=float(p0), q0=None, rf_enabled=False, dnp_enabled=False)
        model = work.make_model(preserve_state=False)
        out = datagen.design_from_model(model, work, cfg, np.random.default_rng([int(seed), i]))
        out["p0"] = float(p0)
        print(
            f"sample {i + 1}/{len(polarizations)}  P={float(p0):.3f}  "
            f"dQ={float(out['delta_Q']):.5e}  T={float(out['duration']):.4g}  status={out['status']}",
            flush=True,
        )
        rows.append(out)
    return rows


def frequency_axis(mat, n_bins):
    return np.linspace(float(mat.parameters["r_min"]), float(mat.parameters["r_max"]), int(n_bins))


def spread_indices(n, count):
    n = int(n)
    if n <= 0 or int(count) <= 0:
        return np.zeros(0, dtype=int)
    if int(count) >= n:
        return np.arange(n)
    return np.unique(np.rint(np.linspace(0, n - 1, int(count))).astype(int))


def predict_programs(actor, rows, bounds, device):
    """Power profile for each spectrum. A saved actor that still emits a duration returns ``(powers, duration)``."""
    u_max = float(bounds[0])
    pred = predict_actions(actor, np.stack([r["spectrum"] for r in rows]), device)
    n_bins = int(np.asarray(rows[0]["spectrum"]).shape[-1])
    programs = []
    for action in pred:
        action = np.asarray(action, np.float64).reshape(-1)
        if len(bounds) >= 3 and action.size == n_bins + 1:
            powers = np.clip(action[:-1], 0.0, 1.0) * u_max
            duration = float(bounds[1]) + float(np.clip(action[-1], 0.0, 1.0)) * (float(bounds[2]) - float(bounds[1]))
            programs.append((powers, float(duration)))
        else:
            programs.append(decode_action(action, u_max))
    return programs


def heldout_nrmse(actor, rows, bounds, device, noise_std, seed, draws=NOISE_DRAWS):
    """Mean power-profile NRMSE. Each held-out spectrum is noised ``draws`` times; the target stays clean."""
    spectra = np.stack([np.asarray(r["spectrum"], np.float64) for r in rows])
    targets = [np.asarray(r["powers"], np.float64) for r in rows]
    n, n_bins = spectra.shape
    std = float(noise_std)
    n_draws = 1 if std <= 0.0 else int(draws)
    rng = np.random.default_rng(int(seed))
    if std > 0.0:
        obs = spectra + rng.normal(0.0, std, size=(n_draws, n, n_bins))
    else:
        obs = spectra.reshape(1, n, n_bins)
    actions = predict_actions(actor, obs.reshape(n_draws * n, n_bins), device)
    u_max = float(bounds[0])
    scores = np.empty((n_draws, n), dtype=np.float64)
    for draw in range(n_draws):
        for i in range(n):
            powers = decode_action(actions[draw * n + i], u_max)
            scores[draw, i] = profile_nrmse(powers, targets[i])
    return scores.mean(axis=0)


def _band_pack(p0, values):
    v = np.asarray(values, np.float64)
    return {
        "mean": float(v.mean()),
        "median": float(np.median(v)),
        "std": float(np.std(v, ddof=1)) if v.size > 1 else 0.0,
        "bands": nrmse_by_band(p0, v),
    }


def _dist(values):
    v = np.asarray(list(values), dtype=np.float64)
    return {
        "mean": float(v.mean()),
        "median": float(np.median(v)),
        "min": float(v.min()),
        "max": float(v.max()),
        "p10": float(np.percentile(v, 10)),
        "p90": float(np.percentile(v, 90)),
    }


def profile_summary(rows, programs):
    records = []
    for src, powers in zip(rows, programs):
        target = np.asarray(src["powers"], dtype=np.float64)
        pred = np.asarray(powers, dtype=np.float64)
        diff = pred - target
        off = target <= 1e-8 * max(float(target.max()), 1e-12)
        pred_sum = float(pred.sum())
        records.append({
            "p0": float(src["p0"]),
            "power_rmse": float(np.sqrt(np.mean(diff ** 2))),
            "power_mae": float(np.mean(np.abs(diff))),
            "power_max_abs": float(np.max(np.abs(diff))),
            "off_support_power_fraction": float(pred[off].sum() / pred_sum) if pred_sum > 0.0 else 0.0,
            "total_power_target": float(target.sum()),
            "total_power_pred": pred_sum,
        })
    keys = (
        "power_rmse", "power_mae", "power_max_abs", "off_support_power_fraction",
        "total_power_target", "total_power_pred",
    )
    summary = {"n": len(records)}
    for key in keys:
        summary[key] = _dist(r[key] for r in records)
    summary["per_sample"] = records
    return summary


def physics_summary(scored):
    gain = np.array([
        (s["actor"] - s["no_rf"]) / max(s["optimizer"] - s["no_rf"], 1e-9) for s in scored
    ])
    per_sample = []
    for s, g in zip(scored, gain):
        per_sample.append({
            "p0": float(s["p0"]),
            "Q_state": float(s["state"]),
            "Q_no_rf": float(s["no_rf"]),
            "Q_optimizer": float(s["optimizer"]),
            "Q_actor": float(s["actor"]),
            "gain_fraction": float(g),
        })
    return {
        "n_evaluated": len(scored),
        "Q_state": _dist(s["state"] for s in scored),
        "Q_no_rf": _dist(s["no_rf"] for s in scored),
        "Q_optimizer": _dist(s["optimizer"] for s in scored),
        "Q_actor": _dist(s["actor"] for s in scored),
        "gain_fraction": _dist(gain),
        "fraction_above_no_rf": float(np.mean([s["actor"] > s["no_rf"] for s in scored])),
        "fraction_gain_at_least_0.9": float(np.mean(gain >= 0.9)),
        "per_sample": per_sample,
    }


def plot_examples(directory, frequency, rows, programs, noise_std=0.0, seed=0):
    directory = Path(directory)
    directory.mkdir(parents=True, exist_ok=True)
    rng = np.random.default_rng(seed)
    paths = []
    for src, powers in zip(rows, programs):
        spectrum = np.asarray(src["spectrum"], dtype=np.float64)
        target = np.asarray(src["powers"], dtype=np.float64)
        fig, axes = plt.subplots(2, 1, figsize=(9, 7), sharex=True)
        axes[0].plot(frequency, spectrum, color="0.15", lw=1.4, label="input spectrum")
        if float(noise_std) > 0.0:
            noisy = spectrum + rng.normal(0.0, float(noise_std), size=spectrum.shape)
            axes[0].plot(frequency, noisy, color="tab:red", lw=0.8, alpha=0.85, label="one noisy draw")
        axes[0].set_ylabel("intensity")
        axes[0].legend(fontsize=8)
        axes[0].grid(True, alpha=0.3)
        axes[1].step(frequency, target, where="mid", color="tab:orange", lw=1.6, label="designed")
        axes[1].step(frequency, powers, where="mid", color="tab:blue", lw=1.1, label="predicted")
        axes[1].set_ylabel("RF command U")
        axes[1].set_xlabel("R")
        axes[1].legend(fontsize=8)
        axes[1].grid(True, alpha=0.3)
        fig.suptitle(f"P={float(src['p0']):.3f}")
        path = directory / f"example_P{float(src['p0']):.3f}.png"
        fig.tight_layout()
        fig.savefig(path, dpi=140)
        plt.close(fig)
        paths.append(path)
    return paths


def kfold_splits(n, k):
    """Interleaved folds so each test set spans the P0 grid. ``k`` in ``2..n``."""
    n, k = int(n), int(k)
    if k < 2 or k > n:
        raise ValueError(f"kfold needs 2..{n} folds, got {k}")
    folds = [np.arange(i, n, k) for i in range(k)]
    return [(np.concatenate([f for j, f in enumerate(folds) if j != i]), folds[i]) for i in range(k)]


def profile_nrmse(pred, target):
    """RMSE of the power profile divided by the RMS of the target profile."""
    pred = np.asarray(pred, np.float64)
    target = np.asarray(target, np.float64)
    rmse = float(np.sqrt(np.mean((pred - target) ** 2)))
    denom = float(np.sqrt(np.mean(target ** 2)))
    if denom == 0.0:
        return 0.0 if rmse == 0.0 else float("inf")
    return rmse / denom


def nrmse_by_band(p0, nrmse, width_pct=5):
    """Half-open ``width_pct`` bands of initial P0. The top edge stays in the last band."""
    p0 = np.asarray(p0, np.float64).reshape(-1)
    nrmse = np.asarray(nrmse, np.float64).reshape(-1)
    pct = np.round(p0 * 100.0, 6)
    width = int(width_pct)
    lo = int(np.floor(pct.min() / width + 1e-9)) * width
    hi = int(np.ceil(pct.max() / width - 1e-9)) * width
    if hi <= lo:
        hi = lo + width
    edges = np.arange(lo, hi + width, width, dtype=np.float64)
    idx = np.clip(np.digitize(pct, edges) - 1, 0, len(edges) - 2)
    bands = []
    for b in range(len(edges) - 1):
        v = nrmse[idx == b]
        if v.size == 0:
            continue
        bands.append({
            "label": f"{int(edges[b])}-{int(edges[b + 1])}%",
            "n": int(v.size),
            "mean": float(v.mean()),
            "median": float(np.median(v)),
            "std": float(v.std(ddof=1)) if v.size > 1 else 0.0,
        })
    return bands


def _band_limits(label):
    text = str(label).replace("–", "-").replace("%", "")
    lo, hi = text.split("-")
    return int(lo), int(hi)


def plot_p0_nrmse(path, bands, n, lo_pct=None):
    """Mean and median held-out NRMSE by initial P0 band. Values on the axis are percent.

    By default the axis spans only measured bands. Set ``lo_pct`` lower to leave empty
  leading bins (e.g. 10 for a 10--60% axis when data start at 30%).
    """
    path = Path(path)
    parsed = [(_band_limits(b["label"]), b) for b in bands]
    width = (parsed[0][0][1] - parsed[0][0][0]) if parsed else 5
    data_lo = min(lo for (lo, _), _ in parsed) if parsed else 30
    data_hi = max(hi for (_, hi), _ in parsed) if parsed else data_lo + width
    start = data_lo if lo_pct is None else min(int(lo_pct), data_lo)
    start -= start % width
    edges = list(range(start, data_hi, width))
    by_lo = {lo: b for (lo, _), b in parsed}
    labels = [f"{lo}–{lo + width}%" for lo in edges]
    x = np.array([i for i, lo in enumerate(edges) if lo in by_lo], dtype=float)
    present = [by_lo[lo] for lo in edges if lo in by_lo]
    median = np.array([100.0 * b["median"] for b in present])
    mean = np.array([100.0 * b["mean"] for b in present])
    std = np.array([100.0 * b["std"] for b in present])
    bar = 0.36
    with plt.rc_context(PUBLICATION_RC):
        fig, ax = plt.subplots(figsize=(max(4.6, 0.92 * len(labels) + 1.8), 3.85))
        ax.bar(
            x - bar / 2, median, bar, color="#c5d0dc", edgecolor=_INK,
            linewidth=0.6, label="median", zorder=2,
        )
        ax.bar(
            x + bar / 2, mean, bar, color=_BLUE, edgecolor=_INK,
            linewidth=0.6, label="mean", zorder=2,
        )
        kw = dict(fmt="none", ecolor=_INK, elinewidth=0.8, capsize=2.6, capthick=0.8, zorder=3)
        ax.errorbar(x - bar / 2, median, yerr=std, **kw)
        ax.errorbar(x + bar / 2, mean, yerr=std, **kw)
        ax.set_xticks(np.arange(len(labels)))
        ax.set_xticklabels(labels)
        ax.set_ylabel("NRMSE (%)")
        ax.set_xlabel(r"initial $P_0$ band")
        ax.set_xlim(-0.6, len(labels) - 0.4)
        top = float(np.max(np.maximum(median, mean) + std)) if present else 1.0
        ylim = top * (1.22 if len(labels) > 2 else 1.7) if top > 0.0 else 1.0
        ax.set_ylim(0.0, ylim)
        step = 0.2 if ylim <= 1.5 else 0.5
        ax.yaxis.set_major_locator(MultipleLocator(step))
        ax.yaxis.set_minor_locator(MultipleLocator(step / 2.0))
        style_publication_axes(ax)
        ax.legend(
            frameon=False, loc="upper left",
            title=f"error bars: ±1σ of NRMSE\nn = {int(n)}",
            title_fontsize=9, handlelength=1.4, borderaxespad=0.3,
            labelspacing=0.25, handletextpad=0.4,
        )
        fig.savefig(path, dpi=400)
        plt.close(fig)
    return path


def loss_bounds(folds, key):
    """Per-step min and max of one loss across folds. A step needs two folds."""
    folds = [h for h in folds if h.get(key)]
    if len(folds) < 2:
        return None
    length = max(len(h[key]) for h in folds)
    stack = np.full((len(folds), length), np.nan)
    steps = None
    for i, h in enumerate(folds):
        vals = np.asarray(h[key], dtype=np.float64)
        stack[i, :len(vals)] = vals
        if steps is None or len(h["step"]) > len(steps):
            steps = np.asarray(h["step"], dtype=np.float64)
    keep = np.sum(np.isfinite(stack), axis=0) >= 2
    if not np.any(keep):
        return None
    return (
        steps[keep],
        np.nanmean(stack, axis=0)[keep],
        np.nanmin(stack, axis=0)[keep],
        np.nanmax(stack, axis=0)[keep],
    )


def plot_loss(path, history, folds=None):
    """Training and validation loss on one set of axes. No title.

    ``folds`` draws the mean k-fold loss and shades its min-max.
    """
    path = Path(path)
    step = np.asarray(history["step"], dtype=np.float64)
    train = np.asarray(history["train"], dtype=np.float64)
    val_step = step
    val = np.asarray(history.get("val") or [], dtype=np.float64)
    train_band = loss_bounds(folds, "train") if folds else None
    val_band = loss_bounds(folds, "val") if folds else None
    if train_band is not None:
        step, train = train_band[0], train_band[1]
    if val_band is not None:
        val_step, val = val_band[0], val_band[1]
    with plt.rc_context(PUBLICATION_RC):
        fig, ax = plt.subplots(figsize=(6.5, 3.7))
        if train_band is not None:
            ax.fill_between(
                train_band[0], train_band[2], train_band[3],
                color=_BLUE, alpha=0.22, lw=0, label="training range", zorder=2,
            )
        if val_band is not None:
            ax.fill_between(
                val_band[0], val_band[2], val_band[3],
                color=_RED, alpha=0.22, lw=0, label="validation range", zorder=2,
            )
        ax.semilogy(step, train, color=_BLUE, lw=1.35, solid_capstyle="round", label="training", zorder=3)
        if val.size and val.size == val_step.size:
            ax.semilogy(val_step, val, color=_RED, lw=1.35, solid_capstyle="round", label="validation", zorder=4)
        ax.set_xlabel("step")
        ax.set_ylabel("loss")
        style_publication_axes(ax)
        ax.legend(
            frameon=False, loc="upper right", handlelength=1.8,
            borderaxespad=0.3, labelspacing=0.25, handletextpad=0.45,
        )
        fig.savefig(path, dpi=400)
        plt.close(fig)
    return path


def noisy_draws(n_bins, n_rows, indices, noise_std, seed):
    """Noise added to each selected row, in the same draw order as ``plot_examples``."""
    rng = np.random.default_rng(int(seed))
    wanted = {int(i) for i in indices}
    found = {}
    std = float(noise_std)
    for i in range(int(n_rows)):
        draw = rng.normal(0.0, std, size=int(n_bins))
        if i in wanted:
            found[i] = draw
    return [found[int(i)] for i in indices]


def plot_noisy_examples(path, frequency, rows, programs, noise_std=0.0, seed=0, noisy_spectra=None):
    """Spectrum, power profile, and program residual for a few samples. Titles are initial P and Q, in percent."""
    path = Path(path)
    frequency = np.asarray(frequency, dtype=np.float64)
    n = len(rows)
    if n == 0:
        raise ValueError("no examples to plot")
    if noisy_spectra is None:
        rng = np.random.default_rng(int(seed))
        noisy_spectra = []
        for src in rows:
            spectrum = np.asarray(src["spectrum"], dtype=np.float64)
            if float(noise_std) > 0.0:
                noisy_spectra.append(spectrum + rng.normal(0.0, float(noise_std), size=spectrum.shape))
            else:
                noisy_spectra.append(spectrum)
    span = float(frequency[-1] - frequency[0]) if len(frequency) else 1.0
    major = 2.0 if span > 8.0 else 1.0
    rc = {
        **PUBLICATION_RC,
        "font.size": 22,
        "axes.labelsize": 24,
        "axes.titlesize": 22,
        "xtick.labelsize": 20,
        "ytick.labelsize": 20,
        "legend.fontsize": 16,
        "savefig.pad_inches": 0.06,
    }
    with plt.rc_context(rc):
        fig, axes = plt.subplots(
            3, n, figsize=(2.85 * n + 1.55, 8.6), sharex=True, sharey="row", squeeze=False,
            gridspec_kw={"height_ratios": [1.22, 0.82, 0.72], "hspace": 0.20, "wspace": 0.30},
        )
        spec_lo, spec_hi, pow_hi, resid_abs = 0.0, 0.0, 0.0, 0.0
        for col, (src, powers, noisy) in enumerate(zip(rows, programs, noisy_spectra)):
            shown = np.asarray(noisy if noisy is not None else src["spectrum"], dtype=np.float64)
            target = np.asarray(src["powers"], dtype=np.float64)
            pred = np.asarray(powers, dtype=np.float64)
            resid = pred - target
            top, mid, bot = axes[0, col], axes[1, col], axes[2, col]
            top.plot(frequency, shown, color=_RED, lw=0.85, solid_capstyle="round", label="input spectrum", zorder=3)
            spec_lo = min(spec_lo, float(np.min(shown)))
            spec_hi = max(spec_hi, float(np.max(shown)))
            pow_hi = max(pow_hi, float(np.max(target)), float(np.max(pred)))
            resid_abs = max(resid_abs, float(np.max(np.abs(resid))))
            p = 100.0 * float(src.get("state_P", src["p0"]))
            q = 100.0 * float(src["state_Q"])
            top.set_title(rf"$P = {p:.2f}\%$" "\n" rf"$Q = {q:.2f}\%$", pad=6)
            mid.fill_between(frequency, 0.0, target, step="mid", color=_BLUE, alpha=0.20, linewidth=0, zorder=2)
            mid.step(frequency, target, where="mid", color=_BLUE, lw=1.15, label="designed", zorder=3)
            mid.step(frequency, pred, where="mid", color=_INK, lw=0.95, label="predicted", zorder=4)
            bot.axhline(0.0, color="#8a8a8a", lw=0.6, zorder=1)
            bot.step(frequency, resid, where="mid", color=_RED, lw=1.05, label="predicted − designed", zorder=3)
            top.xaxis.set_major_locator(MultipleLocator(major))
            top.xaxis.set_minor_locator(MultipleLocator(major / 2.0))
            for ax in (top, mid, bot):
                style_publication_axes(ax)
        spec_span = spec_hi - spec_lo
        axes[0, 0].set_ylim(spec_lo - 0.06 * spec_span, spec_hi + 0.14 * spec_span)
        axes[1, 0].set_ylim(0.0, pow_hi * 1.22 if pow_hi > 0.0 else 1.0)
        resid_lim = resid_abs * 1.25 if resid_abs > 0.0 else 1.0
        axes[2, 0].set_ylim(-resid_lim, resid_lim)
        axes[0, 0].set_ylabel("Intensity")
        axes[1, 0].set_ylabel("arb. units")
        axes[2, 0].set_ylabel("residual")
        axes[2, n // 2].set_xlabel(r"$R$")
        for ax in (axes[0, 0], axes[1, 0], axes[2, 0]):
            ax.legend(
                loc="upper right", handlelength=1.6, borderaxespad=0.25,
                labelspacing=0.25, handletextpad=0.4,
            )
        fig.savefig(path, dpi=400)
        plt.close(fig)
    return path


def run_kfold(rows, evaluator, k, *, hidden, lr, steps, noise_std, device, seed, material, actor_cls=None):
    """Fit each interleaved fold and score held-out power-profile NRMSE and Q gain.

    Held-out spectra get the same Gaussian as training. The NRMSE is the mean over those draws.
    Q uses the predicted powers played for the designed duration. One row, one score.
    """
    n = len(rows)
    nrmse = np.empty(n, dtype=np.float64)
    p0 = np.empty(n, dtype=np.float64)
    d_opt = np.empty(n, dtype=np.float64)
    d_act = np.empty(n, dtype=np.float64)
    histories = []
    base = (float(evaluator.t_min), float(evaluator.t_max))
    n_bins = len(rows[0]["powers"])
    try:
        for fold, (train, test) in enumerate(kfold_splits(n, k)):
            evaluator.t_min, evaluator.t_max = base
            powers = np.stack([rows[i]["powers"] for i in train])
            duration = np.array([rows[i]["duration"] for i in train], dtype=np.float64)
            u_max, _, _ = action_bounds(powers, duration, evaluator)
            actions = encode_action(powers, u_max)
            held_powers = np.stack([rows[i]["powers"] for i in test])
            held_actions = encode_action(held_powers, u_max)
            torch.manual_seed(int(seed) + fold + 1)
            cls = Actor if actor_cls is None else actor_cls
            actor = cls(n_bins, n_bins, hidden=hidden).to(device)
            tag = f"fold {fold + 1}/{k}"
            err, hist = fit_actor(
                actor, np.stack([rows[i]["spectrum"] for i in train]), actions,
                lr=lr, steps=steps, noise_std=noise_std, device=device, tag=tag,
                val_obs=np.stack([rows[i]["spectrum"] for i in test]),
                val_actions=held_actions,
            )
            histories.append(hist)
            test_rows = [rows[i] for i in test]
            scored = heldout_nrmse(
                actor, test_rows, (u_max,), device,
                noise_std, seed=int(seed) + fold + 1,
            )
            programs = predict_programs(actor, test_rows, (u_max,), device)
            del actor
            if device.type == "cuda":
                torch.cuda.empty_cache()
            for i, score in zip(test, scored):
                p0[i] = float(rows[i]["p0"])
                nrmse[i] = float(score)
            for j, (i, pred) in enumerate(zip(test, programs)):
                src = rows[int(i)]
                scores = evaluator.score(
                    {
                        "sample_id": int(i),
                        "material": material,
                        "p0": src["p0"],
                        "populations": src["populations"],
                        "powers": src["powers"],
                        "duration": src["duration"],
                        "state_Q": src["state_Q"],
                    },
                    {"actor": (pred, float(src["duration"]))},
                )
                d_opt[i] = float(scores["optimizer"] - scores["no_rf"])
                d_act[i] = float(scores["actor"] - scores["no_rf"])
                if (j + 1) % 50 == 0 or j + 1 == len(test):
                    print(f"{tag} replay {j + 1}/{len(test)}", flush=True)
            print(
                f"{tag}  n_test={len(test)}  fit max|err|={err:.3e}  "
                f"held-out NRMSE median={float(np.median(nrmse[test])):.3e}",
                flush=True,
            )
    finally:
        evaluator.t_min, evaluator.t_max = base
    return p0, nrmse, histories, d_opt, d_act


def score_rows(rows, programs, material, evaluator):
    scored = []
    for k, (src, powers) in enumerate(zip(rows, programs)):
        row = {
            "sample_id": k,
            "material": material,
            "p0": src["p0"],
            "populations": src["populations"],
            "powers": src["powers"],
            "duration": src["duration"],
            "state_Q": src["state_Q"],
        }
        scores = evaluator.score(row, {"actor": (powers, float(src["duration"]))})
        scores["p0"] = float(src["p0"])
        gain = (scores["actor"] - scores["no_rf"]) / max(scores["optimizer"] - scores["no_rf"], 1e-9)
        print(
            f"replay {k + 1}/{len(rows)}  P={float(src['p0']):.3f}  "
            f"Q_actor={scores['actor']:.5f}  Q_opt={scores['optimizer']:.5f}  "
            f"Q_norf={scores['no_rf']:.5f}  gain={gain:.3f}",
            flush=True,
        )
        scored.append(scores)
    return scored


def pick_device(name):
    if name != "auto":
        return torch.device(name)
    if torch.cuda.is_available():
        return torch.device("cuda")
    if torch.backends.mps.is_available():
        return torch.device("mps")
    return torch.device("cpu")


def main(actor_cls=None, hidden_default=256, description=None, hidden_help=None):
    actor_cls = Actor if actor_cls is None else actor_cls
    ap = argparse.ArgumentParser(
        description=__doc__ if description is None else description,
        formatter_class=argparse.RawDescriptionHelpFormatter,
    )
    ap.add_argument("--out", required=True)
    ap.add_argument("--data", default=None, help="dataset dir; its rows are the training set. Omit to sample --episodes equilibria")
    ap.add_argument("--material", default=None, help="preset name, used when --data is omitted")
    ap.add_argument("--preset", default=None, choices=["fast", "standard", "full", "test"])
    ap.add_argument("--episodes", type=int, default=9, help="Boltzmann polarizations to design and fit when --data is omitted")
    ap.add_argument("--p-min", type=float, default=None)
    ap.add_argument("--p-max", type=float, default=None)
    ap.add_argument("--steps", type=int, default=15000, help="Adam steps")
    ap.add_argument("--lr", type=float, default=1e-3)
    hidden_kwargs = {"type": int, "default": hidden_default}
    if hidden_help is not None:
        hidden_kwargs["help"] = hidden_help
    ap.add_argument("--hidden", **hidden_kwargs)
    ap.add_argument("--noise-std", type=float, default=1e-4, help="Gaussian std redrawn on Ps each Adam step; the target program stays clean")
    ap.add_argument("--eval-max", type=int, default=4, help="sampled states replayed after the fit")
    ap.add_argument("--kfold", type=int, default=0, help="K-fold on the designs (0 skips). Held-out power-profile NRMSE by initial P0 band")
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--device", default="auto")
    args = ap.parse_args()
    torch.manual_seed(args.seed)
    np.random.seed(args.seed)
    out = Path(args.out)
    out.mkdir(parents=True, exist_ok=True)
    name, mat, cfg = training_config(args.data, args.material, args.preset)
    if POWER_CAP is not None:
        cfg["design"]["max_total_power"] = float(POWER_CAP)
    device = pick_device(args.device)
    if args.data:
        rows = load_dataset_rows(args.data)
        polarizations = np.array([float(r["p0"]) for r in rows], dtype=np.float64)
        print(
            f"Loaded {len(rows)} samples from {args.data} on {name}  "
            f"preset {cfg['design']['preset']}  device {device}",
            flush=True,
        )
    else:
        polarizations = polarization_grid(args.p_min, args.p_max, args.episodes, cfg["p0_range"])
        print(
            f"Sampling {len(polarizations)} equilibria on {name}  preset {cfg['design']['preset']}  "
            f"power cap {cfg['design']['max_total_power']}  "
            f"P [{polarizations[0]:.3f}, {polarizations[-1]:.3f}]  device {device}",
            flush=True,
        )
        rows = sample_targets(polarizations, mat, cfg, args.seed)
    powers = np.stack([r["powers"] for r in rows])
    duration = np.array([r["duration"] for r in rows], dtype=np.float64)
    manifest = {"materials": {name: mat.to_dict()}, "config": cfg}
    evaluator = PhysicsEvaluator(manifest)
    duration_clip = (float(evaluator.t_min), float(evaluator.t_max))
    u_max, t_min, t_max = action_bounds(powers, duration, evaluator)
    n_bins = int(powers.shape[1])
    print(f"bins {n_bins}  u_max {u_max:.4g}", flush=True)
    actions = encode_action(powers, u_max)
    spectra = np.stack([r["spectrum"] for r in rows])
    train_idx, val_idx = loss_split(len(rows))
    actor = actor_cls(n_bins, n_bins, hidden=args.hidden).to(device)
    n_trainable = sum(p.numel() for p in actor.parameters() if p.requires_grad)
    print(f"trainable parameters {n_trainable}  {actor_cls.__name__}", flush=True)
    err, history = fit_actor(
        actor, spectra[train_idx], actions[train_idx],
        lr=args.lr, steps=args.steps, noise_std=args.noise_std, device=device,
        val_obs=spectra[val_idx], val_actions=actions[val_idx],
    )
    loss_plot = plot_loss(out / "loss.png", history)
    print(
        f"fit max |action error| = {err:.3e}  noise std = {args.noise_std:.4g}  "
        f"train {len(train_idx)}  val {len(val_idx)}",
        flush=True,
    )
    print(f"Saved {loss_plot}", flush=True)
    torch.save(
        {
            "state_dict": actor.state_dict(),
            "arch": actor_cls.__name__,
            "obs_dim": n_bins,
            "action_dim": n_bins,
            "hidden": int(args.hidden),
            "u_max": u_max,
            "t_min": t_min,
            "t_max": t_max,
        },
        out / "actor.pt",
    )
    programs = predict_programs(actor, rows, (u_max,), device)
    frequency = frequency_axis(mat, n_bins)
    shown = spread_indices(len(rows), 3)
    paths = plot_examples(
        out, frequency, [rows[i] for i in shown], [programs[i] for i in shown],
        noise_std=args.noise_std, seed=args.seed,
    )
    draws = None
    if float(args.noise_std) > 0.0:
        draws = [
            np.asarray(rows[i]["spectrum"], dtype=np.float64) + noise
            for i, noise in zip(shown, noisy_draws(n_bins, len(rows), shown, args.noise_std, args.seed))
        ]
    panel = plot_noisy_examples(
        out / "noisy_examples.png", frequency,
        [rows[i] for i in shown], [programs[i] for i in shown],
        noise_std=args.noise_std, noisy_spectra=draws,
    )
    paths.append(panel)
    paths.append(loss_plot)
    for path in paths:
        print(f"Saved {path}", flush=True)
    picked = spread_indices(len(rows), args.eval_max)
    replay_rows = [rows[i] for i in picked]
    replay_programs = [programs[i] for i in picked]
    scored = score_rows(replay_rows, replay_programs, name, evaluator) if replay_rows else []
    physics = physics_summary(scored) if scored else {}
    profiles = profile_summary(rows, programs)
    if physics:
        print(json.dumps({
            "gain_fraction": physics["gain_fraction"],
            "fraction_above_no_rf": physics["fraction_above_no_rf"],
            "fraction_gain_at_least_0.9": physics["fraction_gain_at_least_0.9"],
            "power_rmse": profiles["power_rmse"],
        }, indent=1), flush=True)
    kfold = None
    if args.kfold:
        if not 2 <= args.kfold <= len(rows):
            raise ValueError(f"--kfold must be from 2 to {len(rows)}")
        print(f"K-fold {args.kfold} on {len(rows)} designs", flush=True)
        evaluator.t_min, evaluator.t_max = duration_clip
        p0_cv, nrmse_cv, fold_histories, d_opt, d_act = run_kfold(
            rows, evaluator, args.kfold,
            hidden=args.hidden, lr=args.lr, steps=args.steps,
            noise_std=args.noise_std, device=device, seed=args.seed,
            material=name, actor_cls=actor_cls,
        )
        loss_plot = plot_loss(out / "loss.png", history, fold_histories)
        print(f"Saved {loss_plot}", flush=True)
        bands = nrmse_by_band(p0_cv, nrmse_cv)
        plot = plot_p0_nrmse(out / "nrmse_p0.png", bands, n=len(rows))
        print(f"Saved {plot}", flush=True)
        for band in bands:
            print(
                f"  {band['label']}  n={band['n']}  "
                f"median={100 * band['median']:.3f}%  mean={100 * band['mean']:.3f}%  "
                f"std={100 * band['std']:.3f}%",
                flush=True,
            )
        kfold = {
            "k": int(args.kfold),
            "definition": "rmse(power) / rms(target power); held-out spectra include the training noise, mean over draws; plot is percent",
            "n": int(len(rows)),
            "nrmse": {
                "mean": float(np.mean(nrmse_cv)),
                "median": float(np.median(nrmse_cv)),
                "std": float(np.std(nrmse_cv, ddof=1)) if len(nrmse_cv) > 1 else 0.0,
            },
            "bands": bands,
            "per_sample": [
                {"p0": float(p), "nrmse": float(e)} for p, e in zip(p0_cv, nrmse_cv)
            ],
            "plot": str(plot),
            "q_gain": {
                "definition": "delta Q is Q after the program minus Q after the same duration with no RF. The actor plays its predicted powers for the designed duration. gain_fraction is actor delta Q over optimizer delta Q.",
                "delta_Q_optimizer": _band_pack(p0_cv, d_opt),
                "delta_Q_actor": _band_pack(p0_cv, d_act),
                "gain_fraction": _band_pack(p0_cv, d_act / np.maximum(d_opt, 1e-9)),
                "fraction_above_no_rf": float(np.mean(d_act > 0.0)),
                "fraction_gain_at_least_0.9": float(np.mean(d_act / np.maximum(d_opt, 1e-9) >= 0.9)),
            },
        }
        gain = d_act / np.maximum(d_opt, 1e-9)
        print(
            f"Q gain n={len(gain)}  median={float(np.median(gain)):.4f}  "
            f"mean={float(gain.mean()):.4f}  std={float(np.std(gain, ddof=1)):.4f}",
            flush=True,
        )
        for band in kfold["q_gain"]["gain_fraction"]["bands"]:
            print(
                f"  {band['label']}  n={band['n']}  gain median={band['median']:.4f}  "
                f"mean={band['mean']:.4f}  std={band['std']:.4f}",
                flush=True,
            )
    report = {
        "model": actor_cls.__name__,
        "material": name,
        "preset": cfg["design"]["preset"],
        "data": None if args.data is None else str(args.data),
        "n_sampled": len(rows),
        "polarizations": [float(p) for p in polarizations],
        "u_max": u_max,
        "t_min": t_min,
        "t_max": t_max,
        "noise_std": float(args.noise_std),
        "max_total_power": cfg["design"]["max_total_power"],
        "fit_max_abs_err": err,
        "loss": {
            "n_train": int(len(train_idx)),
            "n_val": int(len(val_idx)),
            "final_train": None if not history["train"] else float(history["train"][-1]),
            "final_val": None if not history["val"] else float(history["val"][-1]),
            "plot": str(loss_plot),
        },
        "profile": profiles,
        "physics": physics,
        "plots": [str(path) for path in paths],
    }
    if kfold is not None:
        report["kfold"] = kfold
    (out / "report.json").write_text(json.dumps(report, indent=1))
    print(f"Saved {out / 'actor.pt'} and {out / 'report.json'}", flush=True)


if __name__ == "__main__":
    main()
