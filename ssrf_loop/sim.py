import numpy as np

from ssrf_realtime.afp import qneg_sweep_indices
from ssrf_realtime.tensor_optimizer import synchronized_program


def advance(model, duration, rf_on, dnp_on):
    duration = float(duration)
    if duration <= 0.0:
        return
    end = float(model.t) + duration
    dt = float(model.params.dt)
    try:
        n = int((end - model.t) / dt)
        for _ in range(n):
            model.step(1, rf_on=rf_on, dnp_on=dnp_on)
        if model.t < end - 1e-12:
            model.params.dt = end - model.t
            model.step(1, rf_on=rf_on, dnp_on=dnp_on)
    finally:
        model.params.dt = dt


def coast(model, duration, dnp_on):
    model.stop_program()
    advance(model, duration, False, dnp_on)


def play(model, powers, duration, dnp_on):
    powers = np.asarray(powers, float)
    if duration <= 0.0 or not np.any(powers > 0.0):
        coast(model, duration, dnp_on)
        return
    model.set_program(synchronized_program(model.Rplus, powers, duration))
    model.start_program(True)
    try:
        advance(model, duration, True, dnp_on)
    finally:
        model.stop_program()


def average_sweeps(spectra, noise_std, rng):
    """Mean of successive spectra. Each sweep gets its own noise draw."""
    acc = None
    n = 0
    std = float(noise_std)
    for y in spectra:
        z = np.asarray(y, float).copy()
        if std > 0.0:
            z = z + rng.normal(0.0, std, size=z.shape)
        acc = z if acc is None else acc + z
        n += 1
    if n == 0:
        raise ValueError('Sweeps must be at least 1')
    return acc / n


def snapshot(model):
    freq, _ip, _im, total = model.spectrum_from_state(model.n)
    return np.asarray(freq, float), np.asarray(total, float)


def run_afp(model):
    _f, ip, im, _t = model.spectrum_from_state(model.n)
    subset = qneg_sweep_indices(np.asarray(ip) - np.asarray(im))
    if subset:
        model.afp_sweep(subset)
    return len(subset)