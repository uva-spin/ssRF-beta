"""The migrated actor encodes this repo's power profiles, not a fixed cap of 20."""
import numpy as np
import pytest
import torch

from ml.rf_profile_rl import (
    Actor, decode_action, encode_action, fit_actor, load_dataset_rows, loss_bounds,
    plot_examples, plot_loss, polarization_grid, profile_summary,
)


def test_unit_action_round_trips_a_stored_program():
    powers = np.array([0.0, 0.02, 0.04])
    action = encode_action(powers, 10.0, u_max=0.04, t_min=0.01, t_max=60.0)
    got, duration = decode_action(action, u_max=0.04, t_min=0.01, t_max=60.0)
    assert np.allclose(got, powers)
    assert duration == pytest.approx(10.0, abs=1e-5)


def test_polarization_grid_uses_the_config_range_when_bounds_are_omitted():
    grid = polarization_grid(None, None, 5, (0.1, 0.6))
    assert grid[0] == pytest.approx(0.1)
    assert grid[-1] == pytest.approx(0.6)
    assert len(grid) == 5


def test_example_plot_records_profile_error(tmp_path):
    rows = [{
        "p0": 0.4,
        "spectrum": np.linspace(0.0, 1.0, 4, dtype=np.float32),
        "powers": np.array([0.0, 0.2, 0.0, 0.1]),
        "duration": 1.0,
    }]
    programs = [(np.array([0.0, 0.2, 0.05, 0.1]), 1.5)]
    paths = plot_examples(tmp_path, np.linspace(-1.0, 1.0, 4), rows, programs)
    assert paths[0].is_file()
    summary = profile_summary(rows, programs)
    assert summary["power_rmse"]["mean"] > 0.0
    assert summary["duration_abs_err"]["mean"] == pytest.approx(0.5)
    assert summary["per_sample"][0]["off_support_power_fraction"] == pytest.approx(0.05 / 0.35)


def test_dataset_rows_come_from_shards_in_sample_order(tmp_path):
    np.savez_compressed(
        tmp_path / "shard_00000000.npz",
        sample_id=np.array([1, 0]),
        spectrum=np.arange(8, dtype=np.float32).reshape(2, 4),
        powers=np.ones((2, 4), dtype=np.float32),
        duration=np.array([3.0, 4.0]),
        p0=np.array([0.2, 0.1]),
        populations=np.zeros((2, 4, 3), dtype=np.float32),
        state_P=np.array([0.2, 0.1]),
        state_Q=np.array([0.0, 0.01]),
    )
    rows = load_dataset_rows(tmp_path)
    assert [float(r["p0"]) for r in rows] == [0.1, 0.2]
    assert np.allclose(rows[0]["spectrum"], [4, 5, 6, 7])
    assert float(rows[0]["duration"]) == 4.0
    assert rows[0]["populations"].shape == (4, 3)


def test_loss_bounds_are_the_fold_min_and_max():
    folds = [
        {"step": [1, 2], "train": [1.0, 0.4], "val": [2.0, 0.8]},
        {"step": [1, 2, 3], "train": [1.4, 0.2, 0.1], "val": [1.5, 1.0, 0.3]},
    ]
    step, mean, lo, hi = loss_bounds(folds, "train")
    assert step.tolist() == [1, 2]
    assert np.allclose(mean, [1.2, 0.3])
    assert lo.tolist() == [1.0, 0.2]
    assert hi.tolist() == [1.4, 0.4]
    _, vmean, vlo, vhi = loss_bounds(folds, "val")
    assert np.allclose(vmean, [1.75, 0.9])
    assert vlo.tolist() == [1.5, 0.8]
    assert vhi.tolist() == [2.0, 1.0]


def test_loss_plot_draws_kfold_ranges(tmp_path):
    history = {"step": [1, 2], "train": [1.0, 0.5], "val": [1.2, 0.7]}
    folds = [
        {"step": [1, 2], "train": [1.1, 0.6], "val": [1.4, 0.9]},
        {"step": [1, 2], "train": [0.9, 0.4], "val": [1.0, 0.5]},
    ]
    path = plot_loss(tmp_path / "loss.png", history, folds)
    assert path.is_file() and path.stat().st_size > 0


def test_fit_steps_use_batches_of_32():
    obs = np.zeros((70, 3), dtype=np.float32)
    actions = np.zeros((70, 2), dtype=np.float32)
    actor = Actor(3, 2, hidden=4)
    seen = []
    raw = actor.raw

    def record(x):
        seen.append(int(x.shape[0]))
        return raw(x)

    actor.raw = record
    fit_actor(actor, obs, actions, lr=1e-2, steps=1, noise_std=0.0, device=torch.device("cpu"))
    assert seen[0] == 32


def test_fit_reduces_action_error():
    torch.manual_seed(0)
    obs = np.zeros((8, 4), dtype=np.float32)
    obs[:, 0] = np.linspace(0.1, 0.8, 8)
    actions = np.zeros((8, 5), dtype=np.float32)
    actions[:, 1] = 0.5
    actions[:, -1] = 0.25
    actor = Actor(4, 5, hidden=16)
    with torch.no_grad():
        before = float((actor(torch.as_tensor(obs)) - torch.as_tensor(actions)).abs().max())
    err, _ = fit_actor(actor, obs, actions, lr=1e-2, steps=40, noise_std=0.0, device=torch.device("cpu"))
    assert err < before
