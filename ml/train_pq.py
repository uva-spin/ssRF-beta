"""Train a network that reads a spectrum and outputs the vector and tensor polarization.

  python3 generate_training_data.py generate --out data/pq --samples 20000 --states-only --p0-range 10 60
  python3 -m ml.train_pq --data data/pq --out ml_runs/pq --epochs 200 --noise 0.002 --noise-copies 5

Input:  the total spectrum (and its mirror R -> -R), on the dataset's grid.
Output: P and Q, plus (auxiliary) the I+ branch signal, from which I- = total - I+.
        Learning the branch split is what makes Q recoverable: Q = A+ - A- (branch areas),
        P = A+ + A-.

Evaluation on held-out samples, separately for unmanipulated (Boltzmann) and manipulated
states, against two classical baselines:
  - area method:       P from the total area (linear calibration on the training set);
  - Boltzmann relation: Q = 2 - sqrt(4 - 3P^2) from the area-method P. This is exact only
                        for unmanipulated states.

Also writes loss.png (train and val loss vs epoch), pq_parity.png (predicted vs true
P and Q, in percent) and examples.png (a few test inputs, including the added noise,
titled with true and predicted P and Q).
"""
import argparse
import json
import sys
import time
from pathlib import Path

_ROOT = Path(__file__).resolve().parents[1]
if str(_ROOT) not in sys.path:
    sys.path.insert(0, str(_ROOT))

import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F

from ml.data import split_groups
from ml.model import ConvBlock
from ssrf_realtime.datagen import load_dataset


class SpectrumToPQ(nn.Module):
    """1D U-Net trunk: per-bin head for the I+ branch, pooled head for (P, Q)."""
    def __init__(self, width=32, in_channels=2):
        super().__init__()
        w = width
        self.enc1, self.enc2, self.enc3 = ConvBlock(in_channels, w), ConvBlock(w, 2*w), ConvBlock(2*w, 4*w)
        self.dec2, self.dec1 = ConvBlock(6*w, 2*w), ConvBlock(3*w, w)
        self.branch = nn.Conv1d(w, 1, 1)
        self.pq = nn.Sequential(nn.Linear(8*w, 64), nn.GELU(), nn.Linear(64, 2))

    def forward(self, x):
        e1 = self.enc1(x); e2 = self.enc2(F.max_pool1d(e1, 2)); e3 = self.enc3(F.max_pool1d(e2, 2))
        pq = self.pq(torch.cat([e3.mean(-1), e3.amax(-1)], 1))
        d2 = self.dec2(torch.cat([F.interpolate(e3, size=e2.shape[-1], mode='linear'), e2], 1))
        d1 = self.dec1(torch.cat([F.interpolate(d2, size=e1.shape[-1], mode='linear'), e1], 1))
        return pq, self.branch(d1).squeeze(1)


def unmanipulated_mask(events_json):
    """True where the history had no RF burn and no AFP (pure Boltzmann + evolution)."""
    return np.array([not any(e['kind'] in ('burn', 'afp') for e in json.loads(s)) for s in events_json])


def plot_examples(out, data_dir, signal, true, pred, unm):
    """Parity plot of P and Q, plus a few noisy test inputs the network actually saw."""
    out = Path(out)
    man = Path(data_dir)/'manifest.json'
    R = np.asarray(json.loads(man.read_text())['grid']['R'], float) if man.exists() else np.arange(signal.shape[1])
    fig, ax = plt.subplots(1, 2, figsize=(8.4, 4.1))
    for col, name in enumerate(('P', 'Q')):
        t, p = 100*true[:, col], 100*pred[:, col]
        for mask, label, color in ((unm, 'unmanipulated', '#3b6ea5'), (~unm, 'manipulated', '#c45c26')):
            if mask.any():
                ax[col].scatter(t[mask], p[mask], s=10, alpha=0.4, c=color, label=label, linewidths=0)
        lo, hi = min(t.min(), p.min()), max(t.max(), p.max())
        pad = 0.04*(hi-lo if hi > lo else 1.0)
        ax[col].plot([lo-pad, hi+pad], [lo-pad, hi+pad], color='0.45', lw=1)
        ax[col].set_xlim(lo-pad, hi+pad); ax[col].set_ylim(lo-pad, hi+pad)
        ax[col].set_aspect('equal', adjustable='box')
        ax[col].set_xlabel(f'true {name} (%)'); ax[col].set_ylabel(f'predicted {name} (%)')
        ax[col].grid(True, alpha=0.3); ax[col].set_axisbelow(True)
    ax[0].legend(frameon=False, loc='upper left')
    fig.tight_layout()
    parity = out/'pq_parity.png'
    fig.savefig(parity, dpi=160); plt.close(fig)

    order = np.argsort(true[:, 0])
    chosen = [(int(order[0]), 'lowest P'), (int(order[len(order)//2]), 'median P'), (int(order[-1]), 'highest P')]
    manip = np.flatnonzero(~unm)
    if len(manip):
        qerr = np.abs(pred[manip, 1]-true[manip, 1])
        chosen[1] = (int(manip[np.argmax(qerr)]), 'worst Q, manipulated')
    rows, seen = [], set()
    for item in chosen:
        if item[0] not in seen:
            seen.add(item[0]); rows.append(item)
    fig, ax = plt.subplots(len(rows), 1, figsize=(8.6, 2.55*len(rows)), sharex=True, squeeze=False)
    for row, (i, tag) in enumerate(rows):
        kind = 'unmanipulated' if unm[i] else 'manipulated'
        a = ax[row, 0]
        a.plot(R, signal[i], color='#3b6ea5', lw=1.0)
        a.set_ylabel('intensity')
        a.set_title(f'{tag} ({kind}):  P {100*true[i, 0]:.2f}% → {100*pred[i, 0]:.2f}%'
                    f'    Q {100*true[i, 1]:.2f}% → {100*pred[i, 1]:.2f}%')
        a.grid(True, alpha=0.3); a.set_axisbelow(True)
    ax[-1, 0].set_xlabel('R')
    fig.tight_layout()
    examples = out/'examples.png'
    fig.savefig(examples, dpi=160); plt.close(fig)
    print(f'Wrote {parity}')
    print(f'Wrote {examples}')


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument('--data', required=True); ap.add_argument('--out', required=True)
    ap.add_argument('--epochs', type=int, default=200); ap.add_argument('--batch', type=int, default=64)
    ap.add_argument('--lr', type=float, default=2e-3); ap.add_argument('--width', type=int, default=32)
    ap.add_argument('--noise', type=float, default=0.0, help='Gaussian noise added to inputs, relative to the max |signal|')
    ap.add_argument('--noise-copies', type=int, default=20,
                    help='replicate the training set this many times, each with differently-seeded noise')
    ap.add_argument('--branch-weight', type=float, default=1.0, help='weight of the auxiliary I+ branch loss')
    ap.add_argument('--seed', type=int, default=0)
    ap.add_argument('--device', default='cuda' if torch.cuda.is_available() else
                    'mps' if torch.backends.mps.is_available() else 'cpu')
    a = ap.parse_args()
    torch.manual_seed(a.seed); np.random.seed(a.seed)
    out = Path(a.out); out.mkdir(parents=True, exist_ok=True)
    d = load_dataset(a.data, ['sample_id', 'group', 'spectrum', 'spectrum_plus', 'state_P', 'state_Q', 'events_json'])
    groups = d['group'] if 'group' in d else d['sample_id']
    tr, va, te = split_groups(groups, a.seed)
    # Absolute scale matters (P is proportional to area), so use ONE global scale, not per-sample.
    scale = float(np.abs(d['spectrum'][tr]).max())
    X = d['spectrum']/scale; B = d['spectrum_plus']/scale
    Y = np.c_[d['state_P'], d['state_Q']].astype(np.float32)
    feats = lambda x: torch.from_numpy(np.stack([x, x[:, ::-1]], 1).astype(np.float32).copy())
    dev = torch.device(a.device)
    gpu = f' ({torch.cuda.get_device_name(dev)})' if dev.type == 'cuda' else ''
    print(f'device {dev}{gpu}', flush=True)
    model = SpectrumToPQ(a.width).to(dev)
    opt = torch.optim.AdamW(model.parameters(), lr=a.lr, weight_decay=1e-4)
    # SGDR: cosine decay, then restart. First period is epochs/4, then each period doubles.
    sched = torch.optim.lr_scheduler.CosineAnnealingWarmRestarts(
        opt, T_0=max(1, a.epochs // 4), T_mult=2)
    # Expand training data: N differently-seeded noisy copies of each train spectrum (labels unchanged).
    n_copies = max(1, a.noise_copies) if a.noise > 0 else 1
    x_parts = []
    for k in range(n_copies):
        xk = X[tr].astype(np.float32)
        if a.noise > 0:
            rng = np.random.default_rng(a.seed + 1000 + k)
            xk = xk + a.noise * rng.standard_normal(xk.shape).astype(np.float32)
        x_parts.append(xk)
    # ponytail: whole train set stays on device; per-batch .to() if it stops fitting
    Xtr = torch.from_numpy(np.concatenate(x_parts)).to(dev)
    Btr = torch.from_numpy(np.tile(B[tr].astype(np.float32), (n_copies, 1))).to(dev)
    Ytr = torch.from_numpy(np.tile(Y[tr], (n_copies, 1))).to(dev)
    n_train = len(Xtr)
    best, t0 = np.inf, time.time()
    ref = va if len(va) else tr
    x_ref = feats(X[ref]).to(dev)
    y_ref = torch.from_numpy(Y[ref]).to(dev)
    b_ref = torch.from_numpy(B[ref].astype(np.float32)).to(dev)
    hist_tr, hist_va = [], []
    for ep in range(a.epochs):
        model.train(); perm = torch.randperm(n_train, device=dev); running = 0.0
        for i in range(0, len(perm), a.batch):
            b = perm[i:i+a.batch]; x = Xtr[b]
            xin = torch.stack([x, torch.flip(x, [1])], 1)
            pq, br = model(xin)
            loss = F.mse_loss(pq, Ytr[b])+a.branch_weight*F.mse_loss(br, Btr[b])
            opt.zero_grad(); loss.backward(); opt.step()
            running += loss.item()*len(b)
        sched.step(); model.eval()
        with torch.no_grad():
            pq, br = model(x_ref)
            vl = F.mse_loss(pq, y_ref).item()
            bl = F.mse_loss(br, b_ref).item()
        hist_tr.append(running/n_train); hist_va.append(vl+a.branch_weight*bl)
        if vl < best:
            best = vl; torch.save(model.state_dict(), out/'model_pq.pt')
        # if ep % 25 == 0 or ep == a.epochs-1:
        print(f'epoch {ep:4d}  val MSE(P,Q) {vl:.3e}  {time.time()-t0:.0f}s', flush=True)
    fig, ax = plt.subplots(figsize=(6.4, 3.6))
    ax.semilogy(hist_tr, color='#3b6ea5', label='train')
    ax.semilogy(hist_va, color='#c45c26', label='val')
    ax.set_xlabel('epoch'); ax.set_ylabel('loss')
    ax.grid(True, alpha=0.3); ax.set_axisbelow(True)
    ax.legend(frameon=False)
    fig.tight_layout()
    loss_png = out/'loss.png'
    fig.savefig(loss_png, dpi=160); plt.close(fig)
    print(f'Wrote {loss_png}')
    model.load_state_dict(torch.load(out/'model_pq.pt', map_location=dev)); model.eval()

    if len(te) == 0:
        print('No test samples.'); return
    with torch.no_grad():
        xt = X[te]
        if a.noise > 0:
            xt = xt+a.noise*np.random.default_rng(1).standard_normal(xt.shape)
        pq, _ = model(feats(xt).to(dev))
    pq = pq.cpu().numpy()
    # Classical baselines: area calibration for P, Boltzmann relation for Q.
    area = lambda x: x.sum(1)
    k = np.polyfit(area(X[tr]), Y[tr, 0], 1)
    P_area = np.polyval(k, area(xt)); Q_boltz = 2-np.sqrt(np.clip(4-3*P_area**2, 0, None))
    unm = unmanipulated_mask(d['events_json'][te])
    # MAE: percentage points of polarization. RPE: |error|/|true| in percent; true=0 omitted.
    def mae(pred, true, m):
        return None if not m.any() else float(100*np.mean(np.abs(pred[m]-true[m])))
    def rpe(pred, true, m):
        if not m.any(): return None
        den = np.abs(true[m]); ok = den > 0
        if not ok.any(): return None
        e = 100*np.abs(pred[m][ok]-true[m][ok])/den[ok]
        return dict(mean=float(e.mean()), median=float(np.median(e)), std=float(e.std()))
    report = {}
    for name, m in (('all', np.ones(len(te), bool)), ('unmanipulated', unm), ('manipulated', ~unm)):
        report[name] = dict(n=int(m.sum()),
                            network=dict(P_MAE=mae(pq[:, 0], Y[te, 0], m), Q_MAE=mae(pq[:, 1], Y[te, 1], m),
                                         P_RPE=rpe(pq[:, 0], Y[te, 0], m), Q_RPE=rpe(pq[:, 1], Y[te, 1], m)),
                            area_and_boltzmann=dict(P_MAE=mae(P_area, Y[te, 0], m), Q_MAE=mae(Q_boltz, Y[te, 1], m),
                                                    P_RPE=rpe(P_area, Y[te, 0], m), Q_RPE=rpe(Q_boltz, Y[te, 1], m)))
    (out/'report_pq.json').write_text(json.dumps(dict(args=vars(a), scale=scale, best_val=best, test=report), indent=1))
    print(json.dumps(report, indent=1))
    plot_examples(out, a.data, xt*scale, Y[te], pq, unm)


if __name__ == '__main__':
    main()
