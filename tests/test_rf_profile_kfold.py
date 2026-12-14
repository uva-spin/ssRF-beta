"""python tests/test_rf_profile_kfold.py"""
import sys
from pathlib import Path

_ROOT = Path(__file__).resolve().parents[1]
if str(_ROOT) not in sys.path:
    sys.path.insert(0, str(_ROOT))

import tempfile

import numpy as np
import torch

from ml.rf_profile_rl import kfold_splits, nrmse_by_band, plot_p0_nrmse, profile_nrmse, run_kfold


class _Lim:
    def __init__(self):
        self.t_min = 0.01
        self.t_max = 5.0


def _check():
    splits = kfold_splits(10, 4)
    test = np.sort(np.concatenate([te for _, te in splits]))
    assert test.tolist() == list(range(10))
    for train, held in splits:
        assert len(np.intersect1d(train, held)) == 0
        assert len(train) + len(held) == 10
    try:
        kfold_splits(4, 1)
    except ValueError:
        pass
    else:
        raise AssertionError("k=1 should fail")

    assert profile_nrmse(np.zeros(4), np.zeros(4)) == 0.0
    target = np.array([0.0, 2.0, 0.0, 0.0])
    pred = np.zeros(4)
    rmse = np.sqrt(np.mean((pred - target) ** 2))
    rms = np.sqrt(np.mean(target ** 2))
    assert abs(profile_nrmse(pred, target) - rmse / rms) < 1e-12

    bands = nrmse_by_band([0.12, 0.13, 0.22], [0.1, 0.3, 0.5])
    assert [b["label"] for b in bands] == ["10-15%", "20-25%"]
    assert bands[0]["n"] == 2 and abs(bands[0]["mean"] - 0.2) < 1e-12
    assert bands[1]["n"] == 1 and bands[1]["std"] == 0.0
    edge = {b["label"]: b["n"] for b in nrmse_by_band([0.10, 0.15, 0.60], [1.0, 2.0, 3.0])}
    assert edge == {"10-15%": 1, "15-20%": 1, "55-60%": 1}
    closed = nrmse_by_band([0.10, 0.15], [1.0, 2.0])
    assert [b["label"] for b in closed] == ["10-15%"] and closed[0]["n"] == 2
    assert [b["label"] for b in nrmse_by_band([0.60], [1.0])] == ["60-65%"]

    rows = []
    for i in range(6):
        powers = np.zeros(4)
        powers[i % 4] = 0.2 + 0.05 * i
        rows.append({
            "p0": 0.1 + 0.08 * i,
            "powers": powers,
            "duration": 1.0 + 0.1 * i,
            "spectrum": np.full(4, 0.1 * (i + 1)),
        })
    lim = _Lim()
    p0, err, histories = run_kfold(
        rows, lim, 3, hidden=8, lr=1e-2, steps=5, noise_std=0.0,
        device=torch.device("cpu"), seed=0,
    )
    assert len(histories) == 3
    assert all(len(h["train"]) == len(h["val"]) > 0 for h in histories)
    assert lim.t_min == 0.01 and lim.t_max == 5.0
    assert np.isfinite(err).all() and len(p0) == 6
    folded = nrmse_by_band(p0, err)
    with tempfile.TemporaryDirectory() as tmp:
        path = plot_p0_nrmse(Path(tmp) / "nrmse_p0.png", folded, n=len(rows))
        assert path.is_file() and path.stat().st_size > 0
    print("ok")


if __name__ == "__main__":
    _check()
