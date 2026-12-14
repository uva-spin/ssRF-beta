"""Q gain for every design, scored by the 10-fold model that did not train on it."""
import json
from pathlib import Path

import numpy as np
import torch

from ml.physics_eval import PhysicsEvaluator
from ml.profile_mlp import (
    Actor,
    action_bounds,
    encode_action,
    fit_actor,
    kfold_splits,
    load_dataset_rows,
    nrmse_by_band,
    predict_programs,
    training_config,
)

DATA = Path("data/run")
OUT = Path("results/rf_profile_rl_10_60/q_gain_kfold.json")
K = 10
HIDDEN = 256
LR = 1e-3
STEPS = 20000
NOISE = 1e-3
SEED = 0


def pack(p0, values):
    v = np.asarray(values, np.float64)
    return {
        "mean": float(v.mean()),
        "median": float(np.median(v)),
        "std": float(np.std(v, ddof=1)) if v.size > 1 else 0.0,
        "bands": nrmse_by_band(p0, v),
    }


def write_report(records):
    order = np.argsort([r["index"] for r in records])
    rows = [records[i] for i in order]
    p0 = np.array([r["p0"] for r in rows])
    d_opt = np.array([r["delta_Q_optimizer"] for r in rows])
    d_act = np.array([r["delta_Q_actor"] for r in rows])
    gain = np.array([r["gain_fraction"] for r in rows])
    report = {
        "data": str(DATA),
        "n": len(rows),
        "k": K,
        "steps": STEPS,
        "noise_std": NOISE,
        "seed": SEED,
        "held_out": "each profile is scored by the interleaved 10-fold model that did not train on it",
        "definition": "delta Q is Q after the program minus Q after the same duration with no RF. gain_fraction is actor delta Q over optimizer delta Q.",
        "delta_Q_optimizer": pack(p0, d_opt),
        "delta_Q_actor": pack(p0, d_act),
        "gain_fraction": pack(p0, gain),
        "fraction_above_no_rf": float(np.mean(d_act > 0.0)),
        "fraction_gain_at_least_0.9": float(np.mean(gain >= 0.9)),
        "per_sample": rows,
    }
    OUT.write_text(json.dumps(report, indent=1))
    print(
        f"n={len(rows)} gain median={float(np.median(gain)):.4f} "
        f"mean={float(gain.mean()):.4f} std={float(np.std(gain, ddof=1)):.4f}",
        flush=True,
    )
    print(f"saved {OUT}", flush=True)


def main():
    name, _, _ = training_config(DATA, None, None)
    rows = load_dataset_rows(DATA)
    manifest = json.loads((DATA / "manifest.json").read_text())
    evaluator = PhysicsEvaluator(manifest)
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    n = len(rows)
    n_bins = len(rows[0]["powers"])
    base = (float(evaluator.t_min), float(evaluator.t_max))
    print(f"Loaded {n} samples  material {name}  device {device}", flush=True)
    records = []
    try:
        for fold, (train, test) in enumerate(kfold_splits(n, K)):
            evaluator.t_min, evaluator.t_max = base
            powers = np.stack([rows[i]["powers"] for i in train])
            duration = np.array([rows[i]["duration"] for i in train], dtype=np.float64)
            u_max, _, _ = action_bounds(powers, duration, evaluator)
            actions = encode_action(powers, u_max)
            held_actions = encode_action(np.stack([rows[i]["powers"] for i in test]), u_max)
            torch.manual_seed(int(SEED) + fold + 1)
            actor = Actor(n_bins, n_bins, hidden=HIDDEN).to(device)
            tag = f"fold {fold + 1}/{K}"
            err, _ = fit_actor(
                actor,
                np.stack([rows[i]["spectrum"] for i in train]),
                actions,
                lr=LR,
                steps=STEPS,
                noise_std=NOISE,
                device=device,
                tag=tag,
                val_obs=np.stack([rows[i]["spectrum"] for i in test]),
                val_actions=held_actions,
            )
            programs = predict_programs(
                actor, [rows[i] for i in test], (u_max,), device,
            )
            del actor
            if device.type == "cuda":
                torch.cuda.empty_cache()
            for j, (i, pred_powers) in enumerate(zip(test, programs)):
                src = rows[int(i)]
                scores = evaluator.score(
                    {
                        "sample_id": int(i),
                        "material": name,
                        "p0": src["p0"],
                        "populations": src["populations"],
                        "powers": src["powers"],
                        "duration": src["duration"],
                        "state_Q": src["state_Q"],
                    },
                    {"actor": (pred_powers, float(src["duration"]))},
                )
                d_opt = float(scores["optimizer"] - scores["no_rf"])
                d_act = float(scores["actor"] - scores["no_rf"])
                records.append({
                    "index": int(i),
                    "fold": fold,
                    "p0": float(src["p0"]),
                    "Q_state": float(scores["state"]),
                    "Q_no_rf": float(scores["no_rf"]),
                    "Q_optimizer": float(scores["optimizer"]),
                    "Q_actor": float(scores["actor"]),
                    "delta_Q_optimizer": d_opt,
                    "delta_Q_actor": d_act,
                    "gain_fraction": d_act / max(d_opt, 1e-9),
                })
                if (j + 1) % 50 == 0 or j + 1 == len(test):
                    print(f"{tag} replay {j + 1}/{len(test)}", flush=True)
            print(f"{tag}  n_test={len(test)}  fit max|err|={err:.3e}", flush=True)
            write_report(records)
    finally:
        evaluator.t_min, evaluator.t_max = base


if __name__ == "__main__":
    main()
