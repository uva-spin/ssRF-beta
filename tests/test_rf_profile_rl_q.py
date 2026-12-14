"""Adjoint reward gradient for the spectrum actor's Q fine-tune."""
import numpy as np
import pytest
import torch

from ml.physics_eval import PhysicsEvaluator
from ml.rf_profile_rl import Actor
from ml.rf_profile_rl_q import fit_q, legalize_torch, reward_grad
from ssrf_realtime.ideal_model import IdealBinModel, IdealBinParams
from ssrf_realtime.material_config import MaterialConfig, PopulationSnapshot
from ssrf_realtime.tensor_optimizer import FrozenDynamics, OptimizerSettings, polarizations


def _model():
    return IdealBinModel(IdealBinParams(n_bins=31, p0=0.4, dnp_enabled=True, t1_rate=0.02))


def _reward(dyn, powers, duration, dt):
    zeros = np.zeros_like(powers)
    Q = dyn.evaluate(powers, duration, dt, max_steps=10**7)[0]
    Q0 = dyn.evaluate(zeros, duration, dt, max_steps=10**7)[0]
    return Q - Q0


def test_power_gradient_matches_reward_finite_difference():
    dyn = FrozenDynamics(PopulationSnapshot.capture(_model()))
    rng = np.random.default_rng(0)
    u = rng.random(dyn.N) * 0.4
    T, dt = 0.05, 0.01
    _, gu, _ = reward_grad(dyn, u, T, dt, 0.01, 0.2, None)
    eps = 1e-4
    du = np.zeros(dyn.N)
    du[7] = 1.0
    fd = (_reward(dyn, u + eps * du, T, dt) - _reward(dyn, u - eps * du, T, dt)) / (2 * eps)
    assert fd == pytest.approx(float(gu[7]), rel=2e-3, abs=1e-5)


def test_duration_derivative_agrees_with_a_shorter_step():
    dyn = FrozenDynamics(PopulationSnapshot.capture(_model()))
    u = np.full(dyn.N, 0.15)
    T, dt = 0.06, 0.01
    reward, _, dRdT = reward_grad(dyn, u, T, dt, 0.01, 0.2, None)
    half = 0.002
    slope = (_reward(dyn, u, T + half, dt) - reward) / half
    assert slope == pytest.approx(dRdT, rel=0.25, abs=1e-4)


def test_legalize_matches_evaluator_caps():
    manifest = {
        "config": {"design": {
            "dnp_during_pulse": False,
            "max_total_power": 1.0,
            "max_total_exposure": 0.04,
            "overrides": {"min_duration": 0.01, "max_duration": 0.2, "search_dt": 0.03},
        }},
        "materials": {},
    }
    evaluator = PhysicsEvaluator(manifest)
    raw = torch.tensor([0.4, 0.4, 0.4, 0.4], dtype=torch.float64)
    duration = torch.tensor(0.1, dtype=torch.float64)
    u, T = legalize_torch(raw, duration, evaluator.cap_power, evaluator.cap_exposure, evaluator.t_min, evaluator.t_max)
    ref_u, ref_T = evaluator.legalize(raw.numpy(), float(duration))
    np.testing.assert_allclose(u.detach().numpy(), ref_u, rtol=1e-12, atol=1e-12)
    assert float(T.detach()) == pytest.approx(ref_T, rel=1e-12, abs=1e-12)
    assert float(u.sum()) == pytest.approx(1.0)
    assert float(T) == pytest.approx(0.04)


def test_fit_q_steps_an_interior_actor():
    model = _model()
    material = MaterialConfig.capture(model, optimizer=OptimizerSettings())
    manifest = {
        "config": {"design": {
            "dnp_during_pulse": True,
            "max_total_power": None,
            "max_total_exposure": None,
            "overrides": {"min_duration": 0.02, "max_duration": 0.08, "search_dt": 0.02},
        }},
        "materials": {"toy": material.to_dict()},
    }
    evaluator = PhysicsEvaluator(manifest)
    _, _, _, spectrum = model.spectrum_from_state(model.n)
    row = {
        "spectrum": spectrum.astype(np.float32),
        "p0": 0.4,
        "populations": np.asarray(model.n, np.float64),
        "powers": np.full(spectrum.shape[0], 0.2, np.float32),
        "duration": 0.05,
        "state_Q": float(polarizations(model.n)["Q"]),
    }
    actor = Actor(spectrum.shape[0], spectrum.shape[0] + 1, hidden=8)
    torch.nn.init.zeros_(actor.net[-1].weight)
    torch.nn.init.constant_(actor.net[-1].bias, 0.3)
    reward = fit_q(
        actor, [row], (1.0, 0.02, 0.08), evaluator, "toy",
        lr=1e-2, steps=1, device=torch.device("cpu"),
    )
    pred = actor(torch.as_tensor(row["spectrum"]).unsqueeze(0))
    assert np.isfinite(reward)
    assert pred.shape == (1, spectrum.shape[0] + 1)
    assert torch.all((pred >= 0) & (pred <= 1))
