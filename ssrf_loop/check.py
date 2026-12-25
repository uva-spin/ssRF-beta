import math
import socket
import time

import numpy as np

from ssrf_loop.constants import STEP_DT
from ssrf_loop.engine import LoopEngine
from ssrf_loop.gui.window import LoopWindow
from ssrf_loop.rl.actions import LoopAction
from ssrf_loop.rl.env import EnvConfig, FrozenModels, LoopControlEnv
from ssrf_loop.sim import snapshot
from ssrf_loop.status import status_text


def run_gui_check(args, QtWidgets):
    blank = dict(
        cycles=1, rf_pending=1, rf_eta=None, nmr_pending=0, nmr_eta=None,
        acq_n=None, acq_need=None, pq=None, true_p=0.1, true_q=-0.2,
        pq_dt=None, pulse_dt=None, rf_delay=0.4,
    )
    full = dict(
        blank, rf_eta=0.4, nmr_eta=12.0, acq_n=3, acq_need=8, pq=(0.12, -0.034),
        pq_dt=0.0005, pulse_dt=0.012, rf_delay=1.25, true_p=-0.5, true_q=0.25,
    )
    assert len(status_text(blank).splitlines()) == len(status_text(full).splitlines()) == 3
    eng = LoopEngine(args.material, args.polarization, args.rf_profile)
    eng.cfg.rf_delay = 0.0
    eng.cfg.sweep_delay = 10.0
    eng.cfg.sweeps = 1
    eng.cfg.sim_step = 0.06
    eng.cfg.ssrf = True
    eng.reset()
    win = LoopWindow(eng, False)
    assert abs(win.nmr_overhead.value() - 0.075) < 1e-12
    assert win.rf_delay_std.value() == 0.0 and win.sweep_delay_std.value() == 0.0
    assert win.styleSheet() == '' and win.status.styleSheet() == ''
    titles = {box.title() for box in win.findChildren(QtWidgets.QGroupBox)}
    assert {'Run / Hold / Reset', 'Delays & Clock', 'ss-RF / AFP', 'Instrument (experimental)'} <= titles
    assert win.findChildren(QtWidgets.QSplitter)
    assert eng.pq is not None and math.isfinite(eng.pq[0]) and math.isfinite(eng.pq[1])
    assert 'true P' in win.status.text() and 'true Q' in win.status.text()
    assert eng.clock.pending('rf') == 1
    eng.clock.cycles = 1
    t_before = float(eng.model.t)
    eng._on_cycle()
    assert float(eng.model.t) == t_before
    assert eng.clock.pending('nmr') == 0 and eng.acq is not None and eng.acq['n'] == 0
    eng.clock.cycles = 2
    eng._on_cycle()
    assert float(eng.model.t) == t_before
    assert abs(float(eng.model.params.dt) - STEP_DT) < 1e-15
    assert eng.step == 0.0
    eng._sim(0.06)
    assert abs(float(eng.model.t) - t_before - 0.06) < 1e-9
    snap_live = eng.snapshot()
    assert snap_live['live_y'] is not None and len(snap_live['live_trace_t']) >= 1
    assert abs(eng.playback - 0.06) < 1e-9
    eng._infer()
    assert abs(eng.step - 0.06 / STEP_DT) < 1e-6
    assert eng.readout is None and eng.acq['n'] == 0
    assert len(eng.pq_t) >= 3
    assert eng.pq_dt >= 0.0 and eng.pulse_dt >= 0.0
    win.apply(eng.snapshot())
    text = win.status.text()
    assert 'Infer' in text and 'P/Q' in text and 'program' in text and 'ms' in text
    assert 'cycles' in text and 'RF' in text and 'NMR' in text
    remain = float(eng.burn[1])
    played = eng.playback + remain
    eng.held = None
    eng._sim(remain + 0.25)
    assert eng.burn is None and abs(eng.playback - played) < 1e-6
    eng._infer()
    assert abs(eng.step - played / STEP_DT) < 1e-4
    eng._sim(0.3)
    assert abs(eng.playback - played) < 1e-6
    eng._begin({'powers': np.full(eng.obs_dim, 0.01), 'duration': 1.0})
    assert abs(eng.playback - played) < 1e-6
    eng._sim(0.15)
    assert abs(eng.playback - played - 0.15) < 1e-6
    eng._infer()
    assert abs(eng.step - eng.playback / STEP_DT) < 1e-4
    assert math.isfinite(eng.pq[0]) and math.isfinite(eng.pq[1])
    eng.cfg.nmr_noise = 0.05
    eng.cfg.sweeps = 2
    eng.cfg.sweep_delay = 0.01
    eng.cfg.sweep_delay_std = 0.0
    eng.cfg.nmr_overhead = 0.0
    clean = snapshot(eng.model)[1].copy()
    eng._start_acq()
    eng._sim(0.02)
    win.apply(eng.snapshot())
    shown = np.asarray(win.ax_s.lines[0].get_ydata(), float)
    assert eng.readout is not None and shown.shape == clean.shape
    assert not np.allclose(shown, clean)
    assert 'NMR average' in win.ax_s.get_title() and '0.05' in win.ax_s.get_title()
    eng.cfg.nmr_noise = 0.0
    eng.cfg.sweeps = 1
    eng.cfg.sweep_delay = 0.02
    eng.cfg.sweep_delay_std = 0.0
    eng.cfg.nmr_overhead = 0.075
    eng.readout = None
    t_acq = float(eng.model.t)
    eng._start_acq()
    eng._sim(0.02)
    assert eng.readout is None and eng.acq is not None and eng.acq['n'] == 1 and eng.acq['settle']
    eng._sim(0.075)
    assert eng.readout is not None and abs(float(eng.model.t) - t_acq - 0.095) < 1e-9
    assert eng._gauss_delay(0.4, 0.0) == 0.4

    class _NegRng:
        def normal(self, _mean, _std):
            return -1.0

    eng.rng = _NegRng()
    assert eng._gauss_delay(0.4, 0.2) == 0.0
    eng.rng = np.random.default_rng()
    eng.cfg.nmr_port = 0
    eng.set_mode(True)
    deadline = time.monotonic() + 2.0
    while eng.nmr.bound_port() is None and time.monotonic() < deadline:
        if eng.nmr.error():
            raise AssertionError(eng.nmr.error())
        time.sleep(0.01)
    assert eng.nmr.bound_port()
    eng._refresh_instrument()
    assert eng.pq_input.startswith('waiting for NMR')
    vals = np.linspace(0.01, 0.02, eng.obs_dim)
    with socket.create_connection(('127.0.0.1', eng.nmr.bound_port()), timeout=2) as sock:
        sock.sendall((','.join(repr(float(v)) for v in vals) + '\n').encode())
        got = None
        deadline = time.monotonic() + 2.0
        while time.monotonic() < deadline:
            eng._refresh_instrument()
            if eng.pq_input == 'NMR socket':
                got = np.asarray(eng.readout['y'], float)
                break
            time.sleep(0.01)
    assert got is not None and np.allclose(got, vals)
    eng._refresh_instrument()
    assert eng.pq_input == 'NMR socket' and eng.err == ''
    eng.cfg.gen_addr = ''
    eng.send()
    assert 'empty' in eng.err.lower()
    win.apply(eng.snapshot())
    err_text = win.error_line.text().lower()
    assert 'empty' in err_text or 'address' in err_text
    eng.set_mode(False)
    win.apply(eng.snapshot())
    if abs(win.p0.value() - 0.30) < 1e-12:
        win.p0.setValue(0.0)
    win.p0.setValue(0.30)
    assert eng.step == 0.0
    assert abs(float(eng.model.params.p0) - 0.30) < 1e-9
    assert len(win.ax_s.lines[0].get_xdata()) == 0
    assert not win.p0.isEnabled()
    win.mode.setChecked(True)
    assert not win.period.isEnabled() and win.send_btn.isEnabled()
    win.mode.setChecked(False)
    assert win.period.isEnabled() and win.send_btn.isEnabled() and not win.nmr_port.isEnabled()
    win.hold_btn.click()
    assert win.p0.isEnabled()
    # model input: the simulated sample, paced by LabVIEW (one spectrum = one loop, the RF played on the sample)
    eng.run()
    eng.cfg.nmr_port = 0
    eng.set_mode(True)
    deadline = time.monotonic() + 2.0
    while eng.nmr.bound_port() is None and time.monotonic() < deadline:
        time.sleep(0.01)
    eng.command('cfg', {'model_input': 'sim'})
    n_real, t_sim = eng.nmr_real_n, float(eng.model.t)
    with socket.create_connection(('127.0.0.1', eng.nmr.bound_port()), timeout=2) as sock:
        sock.sendall((','.join(repr(float(v)) for v in vals) + '\n').encode())
        deadline = time.monotonic() + 2.0
        while eng.nmr_real_n == n_real and time.monotonic() < deadline:
            eng.tick()
            time.sleep(0.01)
    assert eng.nmr_real_n == n_real + 1 and eng.pq_input.startswith('simulated sample'), eng.pq_input
    assert eng.program is not None, eng.err
    assert not np.allclose(eng.readout['y'], vals), 'the model read the LabVIEW spectrum'
    assert eng.burn is not None or eng.held is not None, 'the program was not played on the simulated sample'
    assert float(eng.model.t) >= t_sim
    win.apply(eng.snapshot())
    assert 'SIMULATED' in win.status_detail.text() and win.model_input.currentData() == 'sim'
    eng.command('cfg', {'model_input': 'real'})
    eng.set_mode(False)
    win.close()

    frozen = FrozenModels(
        polarization_net=eng.polarization_net,
        polarization_stats=eng.polarization_stats,
        rf_profile=eng.rf_profile,
        rf_bounds=eng.rf_bounds,
        obs_dim=eng.obs_dim,
    )
    rl_env = LoopControlEnv(
        EnvConfig(
            material=args.material,
            max_steps=2,
            history_prob=0.0,
            max_program_duration=0.1,
            normal_rf_delay=0.05,
            alarm_timeout_s=0.1,
            seed=0,
        ),
        models=frozen,
    )
    rl_obs0, _ = rl_env.reset(seed=0, p0=0.45, apply_history=False)
    rl_obs1, rl_rew, rl_done, rl_info = rl_env.step(
        LoopAction(dnp=True, rf_region='peak', alarm=False)
    )
    assert rl_obs0.shape == rl_obs1.shape == (rl_env.obs_dim,)
    assert np.all(np.isfinite(rl_obs1)) and math.isfinite(rl_rew) and not rl_done
    assert math.isfinite(rl_info['true_q'])