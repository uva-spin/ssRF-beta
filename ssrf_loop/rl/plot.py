"""Generate training-history and evaluation plots for ssrf_loop RL runs.

Example:
  python3 -m ssrf_loop.rl.plot --run results/loop_rl --eval results/loop_rl/eval.json
"""
from __future__ import annotations

import argparse
import json
from pathlib import Path
from typing import Any, Dict, List, Optional, Sequence

import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
import numpy as np

from ssrf_loop.rl.rf_masks import RF_REGIONS

STYLE_RC = {
    'font.family': 'DejaVu Sans',
    'font.size': 10,
    'axes.titlesize': 11,
    'axes.labelsize': 10,
    'axes.linewidth': 0.8,
    'xtick.labelsize': 9,
    'ytick.labelsize': 9,
    'xtick.direction': 'in',
    'ytick.direction': 'in',
    'xtick.top': True,
    'ytick.right': True,
    'legend.fontsize': 8.5,
    'legend.frameon': True,
    'legend.framealpha': 0.9,
    'figure.dpi': 150,
    'savefig.bbox': 'tight',
    'savefig.pad_inches': 0.08,
}

C_BLUE = '#1d4e89'
C_RED = '#b42318'
C_GREEN = '#1f7a4c'
C_ORANGE = '#d97706'
C_PURPLE = '#6d28d9'
C_SLATE = '#475569'
C_TEAL = '#0f766e'


def _style_ax(ax: plt.Axes) -> None:
    ax.set_axisbelow(True)
    ax.grid(True, which='major', color='#cbd5e1', lw=0.6, alpha=0.8)
    for spine in ax.spines.values():
        spine.set_linewidth(0.8)


def _moving_avg(values: np.ndarray, window: int) -> np.ndarray:
    arr = np.asarray(values, dtype=np.float64)
    w = max(1, min(int(window), arr.size))
    if w == 1:
        return arr.copy()
    out = np.empty_like(arr)
    csum = np.cumsum(np.insert(arr, 0, 0.0))
    for i in range(arr.size):
        lo = max(0, i - w + 1)
        out[i] = (csum[i + 1] - csum[lo]) / float(i - lo + 1)
    return out


def plot_training_metrics(summary: Dict[str, Any], out_path: Path, smooth: int = 10) -> Path:
    """2x2 panel: return, terminal Q & dQ, PPO losses, and entropy / alarm rate."""
    hist = summary['history']
    ep = np.array([h['episodes'] for h in hist], dtype=np.float64)
    ret = np.array([h['mean_return'] for h in hist], dtype=np.float64)
    term_q = np.array([h['mean_terminal_q'] for h in hist], dtype=np.float64)
    dq = np.array([h['mean_delta_q'] for h in hist], dtype=np.float64)
    pi_loss = np.array([h['policy_loss'] for h in hist], dtype=np.float64)
    v_loss = np.array([h['value_loss'] for h in hist], dtype=np.float64)
    ent = np.array([h['entropy'] for h in hist], dtype=np.float64)
    alarm = 100.0 * np.array([h['alarm_rate'] for h in hist], dtype=np.float64)

    with plt.rc_context(STYLE_RC):
        fig, axes = plt.subplots(2, 2, figsize=(11.5, 7.6), sharex=True)

        # 1. Episode return
        ax = axes[0, 0]
        _style_ax(ax)
        ax.plot(ep, ret, color=C_BLUE, alpha=0.30, lw=1.0, label='Update mean')
        ax.plot(ep, _moving_avg(ret, smooth), color=C_BLUE, lw=2.0, label=f'{smooth}-update MA')
        ax.axhline(0.0, color=C_SLATE, ls='--', lw=0.8, alpha=0.7)
        ax.set_ylabel('Mean episode return')
        ax.set_title('Episode Return')
        ax.legend(loc='lower right')

        # 2. Terminal Q and cumulative delta Q
        ax = axes[0, 1]
        _style_ax(ax)
        ax.plot(ep, term_q, color=C_GREEN, alpha=0.28, lw=1.0)
        ax.plot(ep, _moving_avg(term_q, smooth), color=C_GREEN, lw=2.0, label='Terminal Q (MA)')
        best_i = int(np.argmax(term_q))
        ax.scatter(
            [ep[best_i]],
            [term_q[best_i]],
            color=C_GREEN,
            edgecolors='white',
            s=45,
            zorder=5,
            label=f'Best term Q ({term_q[best_i]:.4f})',
        )
        ax.plot(ep, dq, color=C_ORANGE, alpha=0.28, lw=1.0)
        ax.plot(ep, _moving_avg(dq, smooth), color=C_ORANGE, lw=2.0, label='Net ΔQ (MA)')
        ax.axhline(0.0, color=C_SLATE, ls='--', lw=0.8, alpha=0.7)
        ax.set_ylabel('Tensor polarization Q')
        ax.set_title('Terminal Q and Cumulative ΔQ')
        ax.legend(loc='best')

        # 3. PPO losses
        ax = axes[1, 0]
        _style_ax(ax)
        ax.plot(ep, pi_loss, color=C_PURPLE, alpha=0.30, lw=1.0)
        ax.plot(ep, _moving_avg(pi_loss, smooth), color=C_PURPLE, lw=1.9, label='Policy loss (MA)')
        ax.plot(ep, v_loss, color=C_RED, alpha=0.30, lw=1.0)
        ax.plot(ep, _moving_avg(v_loss, smooth), color=C_RED, lw=1.9, label='Value loss (MA)')
        ax.axhline(0.0, color=C_SLATE, ls='--', lw=0.8, alpha=0.7)
        ax.set_xlabel('Episodes')
        ax.set_ylabel('Loss')
        ax.set_title('PPO Policy & Value Loss')
        ax.legend(loc='upper right')

        # 4. Entropy and alarm rate (dual y-axis)
        ax = axes[1, 1]
        _style_ax(ax)
        l1 = ax.plot(ep, ent, color=C_TEAL, lw=2.0, label='Total policy entropy')
        ax.set_xlabel('Episodes')
        ax.set_ylabel('Entropy (nats)', color=C_TEAL)
        ax.tick_params(axis='y', labelcolor=C_TEAL)
        ax2 = ax.twinx()
        l2 = ax2.plot(ep, alarm, color=C_RED, lw=1.8, ls='-', alpha=0.85, label='Alarm rate (%)')
        ax2.set_ylabel('Alarm rate (%)', color=C_RED)
        ax2.tick_params(axis='y', labelcolor=C_RED)
        ax2.set_ylim(-2.0, max(55.0, float(alarm.max()) * 1.1))
        ax.set_title('Policy Entropy & Alarm Rate')
        lines = l1 + l2
        ax.legend(lines, [ln.get_label() for ln in lines], loc='upper right')

        mat = summary.get('material', 'unknown')
        total_min = float(hist[-1].get('elapsed_s', 0.0)) / 60.0 if hist else 0.0
        fig.suptitle(
            f"Loop Control PPO Training — {mat} ({summary['episodes']} episodes, "
            f"{summary['max_steps']} steps/ep, {total_min:.1f} min)",
            fontsize=12.5,
            fontweight='bold',
            y=0.995,
        )
        fig.tight_layout(rect=(0, 0, 1, 0.965))
        out_path.parent.mkdir(parents=True, exist_ok=True)
        fig.savefig(out_path)
        plt.close(fig)
    return out_path


def plot_action_evolution(summary: Dict[str, Any], out_path: Path, smooth: int = 8) -> Path:
    """2-panel action evolution across training: RF region, plus DNP & alarm.

    Loop delay is not plotted: it is hardcoded from the alarm flag
    (``normal_rf_delay`` vs ``alarm_timeout_s``), not a trainable head.
    """
    hist = summary['history']
    ep = np.array([h['episodes'] for h in hist], dtype=np.float64)
    steps = np.array([max(int(h['steps']), 1) for h in hist], dtype=np.float64)

    rf_fracs = {
        r: 100.0 * np.array([h['action_histogram']['rf_region'].get(r, 0) for h in hist]) / steps
        for r in RF_REGIONS
    }
    dnp_on = 100.0 * np.array([h['action_histogram']['dnp'].get('on', 0) for h in hist]) / steps
    alarm_yes = 100.0 * np.array([h['action_histogram']['alarm'].get('yes', 0) for h in hist]) / steps

    with plt.rc_context(STYLE_RC):
        fig, axes = plt.subplots(2, 1, figsize=(11.0, 6.4), sharex=True)

        # 1. RF region stacked area (smoothed)
        ax = axes[0]
        _style_ax(ax)
        rf_colors = [C_SLATE, C_BLUE, C_ORANGE, C_GREEN]
        rf_smooth = [_moving_avg(rf_fracs[r], smooth) for r in RF_REGIONS]
        ax.stackplot(ep, rf_smooth, labels=list(RF_REGIONS), colors=rf_colors, alpha=0.82)
        ax.set_ylim(0, 100)
        ax.set_ylabel('Share (%)')
        ax.set_title(f'RF Region Action Share ({smooth}-update MA)')
        ax.legend(loc='upper right', ncol=4)

        # 2. DNP on & alarm rate (alarm also selects the hardcoded timeout wait)
        ax = axes[1]
        _style_ax(ax)
        ax.plot(ep, dnp_on, color=C_BLUE, alpha=0.25, lw=1.0)
        ax.plot(ep, _moving_avg(dnp_on, smooth), color=C_BLUE, lw=2.0, label='DNP ON (%)')
        ax.plot(ep, alarm_yes, color=C_RED, alpha=0.25, lw=1.0)
        ax.plot(
            ep,
            _moving_avg(alarm_yes, smooth),
            color=C_RED,
            lw=2.0,
            label='Alarm / data-timeout (%)',
        )
        ax.set_ylim(-2, 102)
        ax.set_xlabel('Episodes')
        ax.set_ylabel('Share (%)')
        ax.set_title('Binary Control Heads: DNP & Alarm (timeout wait)')
        ax.legend(loc='upper right')

        fig.suptitle(
            f"Learned Action Policy Evolution — {summary.get('material', '')}",
            fontsize=12.5,
            fontweight='bold',
            y=0.995,
        )
        fig.tight_layout(rect=(0, 0, 1, 0.965))
        out_path.parent.mkdir(parents=True, exist_ok=True)
        fig.savefig(out_path)
        plt.close(fig)
    return out_path


def plot_evaluation(eval_data: Dict[str, Any], out_path: Path) -> Path:
    """2-panel evaluation comparison: terminal Q vs P0 and summary bar chart of mean terminal Q / ΔQ."""
    baselines = eval_data['baselines']
    order = [k for k in ('random', 'always_both_dnp_on', 'trained_policy', 'oracle_one_step') if k in baselines]
    for k in baselines:
        if k not in order:
            order.append(k)

    display_names = {
        'random': 'Random',
        'always_both_dnp_on': 'Always Both\n+ DNP On',
        'trained_policy': 'Trained PPO\nPolicy',
        'oracle_one_step': '1-Step Oracle\n(Ref)',
    }
    colors = {
        'random': C_SLATE,
        'always_both_dnp_on': C_ORANGE,
        'trained_policy': C_BLUE,
        'oracle_one_step': C_GREEN,
    }
    markers = {
        'random': 'x',
        'always_both_dnp_on': 's',
        'trained_policy': 'o',
        'oracle_one_step': '^',
    }

    with plt.rc_context(STYLE_RC):
        fig, axes = plt.subplots(1, 2, figsize=(12.0, 4.8))

        # Left: Terminal Q across P0 grid (plus initial Boltzmann Q reference)
        ax = axes[0]
        _style_ax(ax)
        first_eps = baselines[order[0]]['per_episode']
        p0_vals = np.array([e['p0'] for e in first_eps], dtype=np.float64)
        init_q = np.array([e['initial_q'] for e in first_eps], dtype=np.float64)
        ax.plot(
            100.0 * p0_vals,
            init_q,
            color='#64748b',
            ls=':',
            lw=1.6,
            marker='.',
            label='Initial Boltzmann Q',
        )
        for key in order:
            eps = baselines[key]['per_episode']
            xs = 100.0 * np.array([e['p0'] for e in eps], dtype=np.float64)
            ys = np.array([e['terminal_q'] for e in eps], dtype=np.float64)
            ls = '--' if key == 'oracle_one_step' else '-'
            ax.plot(
                xs,
                ys,
                color=colors.get(key, C_PURPLE),
                marker=markers.get(key, 'o'),
                lw=2.0,
                ls=ls,
                label=display_names.get(key, key).replace('\n', ' '),
            )
        ax.set_xlabel('Initial vector polarization P₀ (%)')
        ax.set_ylabel('Terminal tensor polarization Q')
        ax.set_title('Terminal Q Across Held-Out P₀ Grid')
        ax.legend(loc='upper left')

        # Right: Mean terminal Q and cumulative delta Q grouped bars
        ax = axes[1]
        _style_ax(ax)
        x = np.arange(len(order))
        width = 0.36
        term_means = [baselines[k]['terminal_q']['mean'] for k in order]
        term_stds = [baselines[k]['terminal_q']['std'] for k in order]
        dq_means = [baselines[k]['cumulative_delta_q']['mean'] for k in order]
        dq_stds = [baselines[k]['cumulative_delta_q']['std'] for k in order]

        b1 = ax.bar(
            x - width / 2,
            term_means,
            width,
            yerr=term_stds,
            capsize=3,
            color=C_BLUE,
            alpha=0.88,
            label='Mean Terminal Q (±SD)',
        )
        b2 = ax.bar(
            x + width / 2,
            dq_means,
            width,
            yerr=dq_stds,
            capsize=3,
            color=C_TEAL,
            alpha=0.85,
            label='Mean Cumulative ΔQ (±SD)',
        )
        ax.axhline(0.0, color=C_SLATE, ls='--', lw=0.8)
        for bars, errs in ((b1, term_stds), (b2, dq_stds)):
            for bar, err in zip(bars, errs):
                h = bar.get_height()
                if h >= 0:
                    y_txt = h + err + 0.006
                    va = 'bottom'
                else:
                    y_txt = h - err - 0.006
                    va = 'top'
                ax.text(
                    bar.get_x() + bar.get_width() / 2.0,
                    y_txt,
                    f'{h:+.3f}',
                    ha='center',
                    va=va,
                    fontsize=8,
                )
        lo_y = min(m - s for m, s in zip(dq_means, dq_stds)) - 0.035
        hi_y = max(m + s for m, s in zip(term_means, term_stds)) + 0.055
        ax.set_ylim(min(lo_y, -0.05), hi_y)
        ax.set_xticks(x)
        ax.set_xticklabels([display_names.get(k, k) for k in order])
        ax.set_ylabel('Tensor polarization Q / ΔQ')
        ax.set_title('Aggregate Evaluation Summary')
        ax.legend(loc='upper left')

        fig.suptitle(
            f"Evaluation vs Baselines — {eval_data.get('material', '')} "
            f"({eval_data.get('max_steps', '')} steps/ep, {len(eval_data.get('p0_grid', []))} P₀ points)",
            fontsize=12.5,
            fontweight='bold',
            y=0.995,
        )
        fig.tight_layout(rect=(0, 0, 1, 0.94))
        out_path.parent.mkdir(parents=True, exist_ok=True)
        fig.savefig(out_path)
        plt.close(fig)
    return out_path


def generate_plots(
    run_dir: Path,
    eval_path: Optional[Path] = None,
    out_dir: Optional[Path] = None,
    smooth: int = 10,
) -> List[Path]:
    """Generate training, action-evolution, and (if present) evaluation PNGs."""
    run = Path(run_dir)
    target = Path(out_dir) if out_dir is not None else run
    created: List[Path] = []

    summary_path = run / 'train_summary.json'
    if summary_path.exists():
        summary = json.loads(summary_path.read_text())
        created.append(plot_training_metrics(summary, target / 'training_metrics.png', smooth=smooth))
        created.append(plot_action_evolution(summary, target / 'action_evolution.png', smooth=max(1, smooth - 2)))

    resolved_eval = eval_path if eval_path is not None else (run / 'eval.json')
    if resolved_eval.exists():
        eval_data = json.loads(resolved_eval.read_text())
        created.append(plot_evaluation(eval_data, target / 'evaluation.png'))

    return created


def build_arg_parser() -> argparse.ArgumentParser:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument('--run', type=Path, default=Path('results/loop_rl'), help='training run directory')
    ap.add_argument('--eval', type=Path, default=None, dest='eval_path', help='optional eval.json path')
    ap.add_argument('--out', type=Path, default=None, help='output directory for PNGs (default: --run)')
    ap.add_argument('--smooth', type=int, default=10, help='moving-average window in PPO updates')
    return ap


def main(argv: Optional[Sequence[str]] = None) -> int:
    args = build_arg_parser().parse_args(argv)
    paths = generate_plots(args.run, eval_path=args.eval_path, out_dir=args.out, smooth=args.smooth)
    for p in paths:
        print(f'wrote {p}')
    return 0


if __name__ == '__main__':
    raise SystemExit(main())
