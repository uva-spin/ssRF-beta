"""Clocked lineshape loop: sim, P/Q model, pulse model, RF delay, NMR delay.

    python3 run_loop.py
    python3 run_loop.py --check

The lineshape is the existing material model. The RF generator and the NMR
readout are delay boxes: no electronics are simulated. Both delays are rounded
up to the clock. ss-RF plays the program that clears the RF delay. AFP, when
checked, runs once on that same release.

The window only paints worker snapshots. Inference and the generator socket
run on that worker, not on the GUI thread.
"""
from __future__ import annotations

import argparse
import math
import socket
import sys
import tempfile
import threading
import time
from collections import deque
from pathlib import Path

import numpy as np
import torch

_ROOT = Path(__file__).resolve().parent
if str(_ROOT) not in sys.path:
    sys.path.insert(0, str(_ROOT))

from ml.profile_mlp import Actor, predict_programs
from ssrf_realtime.afp import qneg_sweep_indices
from ssrf_realtime.material_config import MaterialConfig
from ssrf_realtime.presets import DEFAULT, material_path
from ssrf_realtime.tensor_optimizer import synchronized_program

LSTM_WEIGHTS = _ROOT.parent / 'Spin-1-Manipulation/ml/results/lstm/lstm_v15/lstm_best.pth'
ACTOR_WEIGHTS = _ROOT / 'results/rf_profile_rl_batch_32_v3/actor.pt'
STEP_DT = 0.015  # playback_dt on the run_v2 frames this LSTM was trained on
TRACE = 2000


class LstmPQ(torch.nn.Module):
    """Bidirectional LSTM over frequency bins. Channels are spectrum, then step."""

    def __init__(self, input_size, hidden_size, num_layers, dropout):
        super().__init__()
        self.encoder = torch.nn.LSTM(
            input_size=input_size, hidden_size=hidden_size, num_layers=num_layers,
            batch_first=True, bidirectional=True,
            dropout=dropout if num_layers > 1 else 0.0)
        trunk = 2 * hidden_size
        self.head_p = torch.nn.Linear(trunk, 1)
        self.head_q = torch.nn.Linear(trunk, 1)

    def forward(self, x):
        enc, _state = self.encoder(x)
        ctx = enc.mean(dim=1)
        return self.head_p(ctx).squeeze(-1), self.head_q(ctx).squeeze(-1)


class Clock:
    """Edges at t0 + k*period. A delay releases on the next edge at or after it.

    Missed edges are skipped: one sim step per wake, not a catch-up burst.
    ponytail: drop missed edges. Replay them only if a skipped sim step matters.
    """

    def __init__(self, period, now):
        self.period = float(period)
        self.t0 = float(now)
        self.edge = 0
        self.q = []

    def edge_time(self):
        return self.t0 + self.edge * self.period

    def align(self, now):
        k = int((now - self.t0) / self.period)
        if k <= self.edge:
            return None
        self.edge = k
        return k

    def hold(self, seconds):
        self.t0 += float(seconds)

    def set_period(self, period, now):
        self.period = float(period)
        self.t0 = float(now) - self.edge * self.period

    def enqueue(self, delay, kind, payload):
        ready = self.edge_time() + float(delay)
        k = math.ceil((ready - self.t0) / self.period - 1e-9)
        self.q.append((max(int(k), self.edge + 1), kind, payload))

    def pop(self):
        due = [item for item in self.q if item[0] <= self.edge]
        self.q = [item for item in self.q if item[0] > self.edge]
        due.sort(key=lambda item: item[0])
        return due

    def pending(self, kind):
        return sum(1 for _e, k, _p in self.q if k == kind)

    def eta(self, kind, now):
        edges = [e for e, k, _p in self.q if k == kind]
        if not edges:
            return None
        return self.t0 + min(edges) * self.period - now


def _load_torch(path):
    try:
        return torch.load(path, map_location='cpu', weights_only=False)
    except TypeError:
        return torch.load(path, map_location='cpu')


def load_lstm(path):
    ckpt = _load_torch(path)
    stats = ckpt['stats']
    if stats.get('inputs') != 'spectra,steps':
        raise ValueError(f'{path} inputs are {stats.get("inputs")}, expected spectra,steps')
    net = LstmPQ(int(ckpt['input_size']), int(ckpt['hidden_size']),
                 int(ckpt['num_layers']), float(ckpt['dropout']))
    net.load_state_dict(ckpt['model_state_dict'])
    net.eval()
    return net, stats


def load_actor(path):
    ckpt = _load_torch(path)
    actor = Actor(int(ckpt['obs_dim']), int(ckpt['action_dim']), hidden=int(ckpt['hidden']))
    actor.load_state_dict(ckpt['state_dict'])
    actor.eval()
    bounds = (float(ckpt['u_max']), float(ckpt['t_min']), float(ckpt['t_max']))
    return actor, bounds, int(ckpt['obs_dim'])


def predict_lstm(net, stats, spectrum, elapsed):
    """Spectrum plus RF-playback seconds since reset / STEP_DT."""
    spec = np.asarray(spectrum, np.float32)
    step = float(elapsed) / STEP_DT
    ps = (spec - float(stats['ps_mean'])) / float(stats['ps_std'])
    step_n = (step - float(stats['steps_mean'])) / float(stats['steps_std'])
    cols = np.stack([ps, np.full(ps.shape, step_n, np.float32)], axis=-1)
    with torch.no_grad():
        pz, qz = net(torch.from_numpy(cols[None]))
    p = float(pz[0]) * float(stats['P_std']) + float(stats['P_mean'])
    q = float(qz[0]) * float(stats['Q_std']) + float(stats['Q_mean'])
    return p, q, step


def _advance(model, duration, rf_on, dnp_on):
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


def _coast(model, duration, dnp_on):
    model.stop_program()
    _advance(model, duration, False, dnp_on)


def _play(model, powers, duration, dnp_on):
    powers = np.asarray(powers, float)
    if duration <= 0.0 or not np.any(powers > 0.0):
        _coast(model, duration, dnp_on)
        return
    model.set_program(synchronized_program(model.Rplus, powers, duration))
    model.start_program(True)
    try:
        _advance(model, duration, True, dnp_on)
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


def read_nmr_csv(path, n_bins, fallback_freq):
    """One column of intensities, or frequency,intensity. Length must match the model."""
    text = str(path).strip()
    if not text:
        raise ValueError('NMR CSV path is empty')
    file = Path(text)
    if not file.is_file():
        raise ValueError(f'NMR file not found: {file}')
    try:
        raw = np.loadtxt(file, delimiter=',', comments='#')
    except ValueError:
        raw = np.loadtxt(file, comments='#')
    raw = np.asarray(raw, float)
    if raw.size == 0:
        raise ValueError(f'NMR CSV has no numbers: {file}')
    if raw.ndim == 1:
        y = raw
        freq = np.asarray(fallback_freq, float)
    else:
        y = raw[:, 1] if raw.shape[1] >= 2 else raw[:, 0]
        freq = raw[:, 0] if raw.shape[1] >= 2 else np.asarray(fallback_freq, float)
    if int(y.size) != int(n_bins):
        raise ValueError(f'NMR CSV has {y.size} points, model expects {n_bins}')
    if int(freq.size) != int(y.size):
        raise ValueError('NMR frequency and intensity lengths differ')
    return freq, y


def parse_address(address, default_port=5025):
    text = str(address).strip()
    if not text:
        raise ValueError('Generator address is empty')
    if text.upper().startswith('TCPIP'):
        parts = text.split('::')
        if len(parts) < 2 or not parts[1]:
            raise ValueError(f'Unrecognized VISA address {address!r}')
        port = int(parts[2]) if len(parts) >= 3 and parts[2].isdigit() else default_port
        return parts[1], port
    if text.count(':') == 1:
        host, port_text = text.rsplit(':', 1)
        if port_text.isdigit():
            return host, int(port_text)
    return text, default_port


def scpi_list(frequency, amplitude, duration):
    freq = ','.join(format(float(v), '.8g') for v in frequency)
    amp = ','.join(format(float(v), '.8g') for v in amplitude)
    dwell = ','.join(format(float(duration), '.8g') for _ in range(len(frequency)))
    return (
        'SOUR:FREQ:MODE LIST',
        f'SOUR:LIST:FREQ {freq}',
        f'SOUR:LIST:POW {amp}',
        f'SOUR:LIST:DWEL {dwell}',
        '*OPC?',
    )


def send_scpi(address, commands, timeout=2.0):
    host, port = parse_address(address)
    try:
        sock = socket.create_connection((host, port), timeout=timeout)
    except OSError as exc:
        raise RuntimeError(f'Generator {host}:{port} unreachable ({exc.strerror or exc})') from None
    try:
        sock.settimeout(timeout)
        reply = ''
        for command in commands:
            sock.sendall((command + '\n').encode('ascii'))
            if command.endswith('?'):
                reply = _read_scpi(sock)
        if reply.strip() != '1':
            raise RuntimeError(f'Generator {host}:{port} rejected the list ({reply!r})')
    finally:
        sock.close()
    return host, port


def _read_scpi(sock):
    chunks = []
    while True:
        chunk = sock.recv(4096)
        if not chunk:
            break
        chunks.append(chunk)
        if b'\n' in chunk:
            break
    return b''.join(chunks).decode('ascii', errors='replace').strip()


def _snapshot(model):
    freq, _ip, _im, total = model.spectrum_from_state(model.n)
    return np.asarray(freq, float), np.asarray(total, float)


def _afp(model):
    _f, ip, im, _t = model.spectrum_from_state(model.n)
    subset = qneg_sweep_indices(np.asarray(ip) - np.asarray(im))
    if subset:
        model.afp_sweep(subset)
    return len(subset)


def _check_clock():
    c = Clock(1.0, 0.0)
    assert c.align(0.2) is None
    assert c.align(1.0) == 1
    c.enqueue(1.2, 'rf', 1)          # ready at 2.2 -> edge 3
    assert c.align(2.0) == 2 and c.pop() == []
    assert c.align(3.0) == 3 and c.pop()[0][2] == 1
    c.enqueue(0.0, 'nmr', 5)         # zero delay still waits for the next edge
    assert c.pop() == [] and c.align(4.0) == 4 and c.pop()[0][2] == 5
    c.hold(10.0)
    assert c.align(4.5) is None and abs(c.edge_time() - 14.0) < 1e-9
    rng = np.random.default_rng(0)
    quiet = average_sweeps([np.ones(3), np.full(3, 3.0)], 0.0, rng)
    assert np.allclose(quiet, [2, 2, 2])
    noisy = average_sweeps([np.zeros(4), np.zeros(4)], 1.0, np.random.default_rng(1))
    assert noisy.shape == (4,) and not np.allclose(noisy, 0.0)
    assert parse_address('10.0.0.8') == ('10.0.0.8', 5025)
    assert parse_address('10.0.0.8:5026') == ('10.0.0.8', 5026)
    try:
        parse_address('  ')
    except ValueError:
        pass
    else:
        raise AssertionError('empty address should fail')


def _gap(text, width):
    return text if len(text) >= width else text.rjust(width)


def _eta(value):
    if value is None:
        return _gap('--', 8)
    return f'{max(0.0, float(value)):7.2f}s'


def _pct(value):
    if value is None:
        return _gap('--', 9)
    return f'{100.0 * float(value):+8.2f}%'


def _ms(seconds):
    if seconds is None:
        return _gap('--', 8)
    ms = 1000.0 * float(seconds)
    if ms < 10.0:
        text = f'{ms:.1f} ms'
    elif seconds < 1.0:
        text = f'{ms:.0f} ms'
    else:
        text = f'{float(seconds):.2f} s'
    return _gap(text, 8)


def _status_text(snap):
    if snap.get('acq_n') is None:
        sweep = 'sweep ----/----'
    else:
        sweep = f"sweep {int(snap['acq_n']):04d}/{int(snap['acq_need']):04d}"
    pq = snap.get('pq')
    lines = (
        f"edge {int(snap['edge']):06d}   "
        f"RF {int(snap['rf_pending']):02d}  ETA {_eta(snap.get('rf_eta'))}   "
        f"NMR {int(snap['nmr_pending']):02d}  ETA {_eta(snap.get('nmr_eta'))}   "
        f"{sweep}",
        f"P {_pct(None if pq is None else pq[0])}   "
        f"Q {_pct(None if pq is None else pq[1])}   "
        f"true P {_pct(snap.get('true_p'))}   true Q {_pct(snap.get('true_q'))}",
        f"P/Q infer {_ms(snap.get('pq_dt'))}   "
        f"program infer {_ms(snap.get('pulse_dt'))}   "
        f"send {float(snap.get('rf_delay', 0.0)):5.2f} s",
    )
    return '\n'.join(lines)


class Cfg:
    def __init__(self):
        self.period = 0.5
        self.rf_delay = 0.4
        self.sweeps = 1
        self.sweep_delay = 0.065
        self.nmr_noise = 0.0
        self.sim_step = 1.0
        self.p0 = None
        self.ssrf = True
        self.afp = False
        self.dnp = False
        self.instrument = False
        self.csv_path = ''
        self.gen_addr = ''
        self.paused = False


class LoopEngine:
    """Clocked sim, inference, and SCPI. No widgets."""

    def __init__(self, material, lstm, actor):
        self.material = material
        self.cfg = Cfg()
        self.pq_net, self.pq_stats = load_lstm(lstm)
        self.actor, self.bounds, self.obs_dim = load_actor(actor)
        self.rng = np.random.default_rng()
        self.pq_t = deque(maxlen=TRACE)
        self.pq_p = deque(maxlen=TRACE)
        self.pq_q = deque(maxlen=TRACE)
        self.paused_at = time.monotonic()
        self.reset()

    def command(self, name, payload):
        if name == 'cfg':
            self.apply_cfg(payload or {})
        elif name == 'hold':
            self.hold()
        elif name == 'run':
            self.run()
        elif name == 'reset':
            self.reset()
        elif name == 'send':
            self.send()
        elif name == 'mode':
            self.set_mode(bool(payload))
        else:
            raise ValueError(f'unknown command {name}')

    def apply_cfg(self, cfg):
        cfg = dict(cfg)
        reset = bool(cfg.pop('reset', False))
        if 'period' in cfg:
            period = float(cfg['period'])
            if abs(period - float(self.cfg.period)) > 1e-12:
                now = self.paused_at if self.cfg.paused else time.monotonic()
                self.clock.set_period(period, now)
            self.cfg.period = period
        for key in ('rf_delay', 'sweep_delay', 'nmr_noise', 'sim_step'):
            if key in cfg:
                setattr(self.cfg, key, float(cfg[key]))
        if 'sweeps' in cfg:
            self.cfg.sweeps = int(cfg['sweeps'])
        for key in ('ssrf', 'afp', 'dnp', 'instrument'):
            if key in cfg:
                setattr(self.cfg, key, bool(cfg[key]))
        if 'csv_path' in cfg:
            self.cfg.csv_path = str(cfg['csv_path'])
        if 'gen_addr' in cfg:
            self.cfg.gen_addr = str(cfg['gen_addr'])
        if 'p0' in cfg:
            self.cfg.p0 = float(cfg['p0'])
        if reset:
            self.reset()

    def hold(self):
        if self.cfg.paused:
            return
        self.paused_at = time.monotonic()
        self.cfg.paused = True

    def run(self):
        if not self.cfg.paused:
            return
        self.clock.hold(time.monotonic() - self.paused_at)
        self.cfg.paused = False
        self.phys_at = time.monotonic()

    def set_mode(self, live):
        self.cfg.instrument = bool(live)
        self.acq = None
        self.readout = None
        self.nmr_shown = None
        self.sent = ''
        self.err = ''
        self.pq_t.clear()
        self.pq_p.clear()
        self.pq_q.clear()

    def _new_model(self):
        mat = MaterialConfig.from_dict(MaterialConfig.load(material_path(self.material)).to_dict())
        p0 = float(mat.parameters['p0'] if self.cfg.p0 is None else self.cfg.p0)
        self.cfg.p0 = p0
        mat.parameters.update(p0=p0, q0=None, rf_enabled=False, dnp_enabled=False, dt=STEP_DT)
        return mat.make_model(preserve_state=False)

    def reset(self):
        self.model = self._new_model()
        self.burn = None
        self.held = None
        self.rf_packet = None
        self.readout = None
        self.nmr_shown = None
        self.acq = None
        self.sent = ''
        self.program = None
        self.pq = None
        self.step = 0.0
        self.playback = 0.0
        self.pq_dt = None
        self.pulse_dt = None
        self.afp_note = 'AFP off'
        self.pq_input = 'lineshape, waiting for NMR'
        self.err = ''
        self._sweeps_drawn = False
        self.pq_t.clear()
        self.pq_p.clear()
        self.pq_q.clear()
        self.clock = Clock(float(self.cfg.period), time.monotonic())
        self.phys_at = time.monotonic()
        self._infer()

    def tick(self):
        now = self.paused_at if self.cfg.paused else time.monotonic()
        if not self.cfg.paused and self.cfg.instrument:
            try:
                self._refresh_instrument()
            except Exception as exc:
                self.err = str(exc)
            return
        if not self.cfg.paused:
            try:
                self._advance_physics(now)
            except Exception as exc:
                self.cfg.paused = True
                self.paused_at = time.monotonic()
                self.err = str(exc)
            if not self.cfg.paused and self.clock.align(now) is not None:
                try:
                    self._on_edge()
                except Exception as exc:
                    self.cfg.paused = True
                    self.paused_at = time.monotonic()
                    self.err = str(exc)
            elif self._sweeps_drawn:
                self._sweeps_drawn = False

    def _advance_physics(self, now):
        """Integrate from wall time. The loop clock only samples this state."""
        wall = min(max(0.0, now - self.phys_at), 0.5)  # ponytail: cap a stalled tick at 0.5s
        self.phys_at = now
        self._sim(wall * float(self.cfg.sim_step))

    def _on_edge(self):
        released = []
        for _edge, kind, payload in self.clock.pop():
            if kind == 'rf':
                released.append(payload)
            elif kind == 'nmr':
                self.readout = payload
        for payload in released:
            self._accept(payload)
        if released and not self.cfg.instrument:
            self._start_acq()
        self._infer()

    def _accept(self, packet):
        self.rf_packet = packet
        if self.burn is None:
            self._begin(packet)
        else:
            self.held = packet

    def _begin(self, packet):
        self.rf_packet = packet
        self.afp_note = 'AFP off'
        if self.cfg.afp:
            n = _afp(self.model)
            self.afp_note = f'AFP {n} bins' if n else 'AFP: no Q<0 bins'
        powers = np.asarray(packet['powers'], float)
        duration = float(packet['duration'])
        if self.cfg.ssrf and duration > 0.0 and np.any(powers > 0.0):
            self.burn = [powers, duration]
        else:
            self.burn = None

    def _sim(self, step):
        remain = float(step)
        while remain > 1e-4:
            if self.acq is None:
                self._integrate(remain)
                return
            gap = float(self.acq['next']) - float(self.model.t)
            if gap <= 1e-4:
                self._take_sweep()
                continue
            chunk = min(remain, gap)
            self._integrate(chunk)
            remain -= chunk
            if self.acq is not None and float(self.model.t) + 1e-9 >= float(self.acq['next']):
                self._take_sweep()

    def _start_acq(self):
        n = int(self.cfg.sweeps)
        dt = float(self.cfg.sweep_delay)
        if n < 1:
            raise ValueError('Sweeps must be at least 1')
        if dt <= 0.0:
            raise ValueError('Sweep delay must be positive')
        freq, _y = _snapshot(self.model)
        self.acq = {
            'n': 0, 'need': n, 'acc': None, 'dt': dt,
            'next': float(self.model.t) + dt,
            'freq': np.asarray(freq, float),
        }

    def _take_sweep(self):
        acq = self.acq
        _freq, y = _snapshot(self.model)
        y = average_sweeps([y], self.cfg.nmr_noise, self.rng)
        acq['acc'] = y if acq['acc'] is None else acq['acc'] + y
        acq['n'] += 1
        acq['next'] += float(acq['dt'])
        if acq['n'] >= acq['need']:
            self.nmr_shown = {
                'freq': acq['freq'], 'y': acq['acc'] / acq['n'], 't': float(self.model.t),
            }
            self.readout = dict(self.nmr_shown)
            self.acq = None
            self._sweeps_drawn = True

    def _integrate(self, step):
        step = float(step)
        if step <= 1e-4:
            return
        dnp = self.cfg.dnp
        if self.burn is not None and not self.cfg.ssrf:
            self.burn = None
        if self.burn is not None and self.burn[1] <= 1e-4:
            self.burn = None
            held, self.held = self.held, None
            if held is not None:
                self._begin(held)
        if self.burn is not None:
            chunk = min(step, self.burn[1])
            _play(self.model, self.burn[0], chunk, dnp)
            self.burn[1] -= chunk
            self.playback += chunk
            step -= chunk
            if self.burn[1] <= 1e-4:
                self.burn = None
                held, self.held = self.held, None
                if held is not None:
                    self._begin(held)
        if step > 0.0:
            _coast(self.model, step, dnp)

    def _infer(self):
        freq, total = _snapshot(self.model)
        if self.readout is None:
            observed = np.asarray(total, float)
            self.pq_input = 'lineshape, waiting for NMR'
        else:
            observed = np.asarray(self.readout['y'], float)
            self.pq_input = f"NMR average of {int(self.cfg.sweeps)} sweeps"
        self._apply_models(observed, total, freq, enqueue=True)

    def _apply_models(self, observed, pulse_spec, freq, enqueue):
        observed = np.asarray(observed, float)
        pulse_spec = np.asarray(pulse_spec, float)
        freq = np.asarray(freq, float)
        if pulse_spec.size != self.obs_dim:
            raise ValueError(f'spectrum {pulse_spec.size} bins, pulse model expects {self.obs_dim}')
        if observed.size != int(self.pq_stats['num_bins']):
            raise ValueError(
                f'spectrum {observed.size} bins, polarization model expects {self.pq_stats["num_bins"]}'
            )
        t0 = time.perf_counter()
        p, q, self.step = predict_lstm(self.pq_net, self.pq_stats, observed, self.playback)
        self.pq_dt = time.perf_counter() - t0
        self.pq = (p, q)
        self.pq_t.append(float(self.model.t))
        self.pq_p.append(p)
        self.pq_q.append(q)
        t1 = time.perf_counter()
        pred = predict_programs(
            self.actor, [{'spectrum': pulse_spec}], self.bounds, torch.device('cpu'))[0]
        self.pulse_dt = time.perf_counter() - t1
        if isinstance(pred, tuple):
            powers, duration = pred
        else:
            powers, duration = pred, 0.0
        powers = np.asarray(powers, float)
        if powers.size != freq.size:
            raise ValueError(f'pulse has {powers.size} bins, frequency axis has {freq.size}')
        self.program = {'freq': freq, 'powers': powers, 'duration': float(duration)}
        if enqueue:
            self.clock.enqueue(self.cfg.rf_delay, 'rf', {
                'powers': powers.copy(), 'duration': float(duration),
            })

    def _refresh_instrument(self):
        if not str(self.cfg.csv_path).strip():
            self.err = 'NMR CSV path is empty'
            return
        freq, _y = _snapshot(self.model)
        freq, y = read_nmr_csv(self.cfg.csv_path, self.obs_dim, freq)
        self.readout = {'freq': freq, 'y': y, 't': 0.0}
        self.nmr_shown = self.readout
        self.pq_input = 'NMR file'
        self.err = ''
        self._apply_models(y, y, freq, enqueue=False)

    def send(self):
        try:
            if self.program is None:
                raise ValueError('No pulse program yet')
            host, port = send_scpi(self.cfg.gen_addr, scpi_list(
                self.program['freq'], self.program['powers'], self.program['duration']))
        except Exception as exc:
            self.err = str(exc)
            self.sent = ''
            return
        self.err = ''
        self.sent = f'sent list to {host}:{port}'

    def snapshot(self):
        now = self.paused_at if self.cfg.paused else time.monotonic()
        nmr = self.nmr_shown
        prog = self.program
        true = self.model.polarizations()
        burn = 'idle' if self.burn is None else f'playing {self.burn[1]:.2f} s left'
        if self.held is not None:
            burn += ', newer program waiting'
        if not self.cfg.instrument:
            burn = f'{self.afp_note}  {burn}'
        return {
            'edge': int(self.clock.edge),
            'rf_pending': int(self.clock.pending('rf')),
            'rf_eta': self.clock.eta('rf', now),
            'nmr_pending': int(self.clock.pending('nmr')),
            'nmr_eta': self.clock.eta('nmr', now),
            'acq_n': None if self.acq is None else int(self.acq['n']),
            'acq_need': None if self.acq is None else int(self.acq['need']),
            'pq': None if self.pq is None else (float(self.pq[0]), float(self.pq[1])),
            'true_p': float(true['P']),
            'true_q': float(true['Q']),
            'pq_dt': self.pq_dt,
            'pulse_dt': self.pulse_dt,
            'rf_delay': float(self.cfg.rf_delay),
            'nmr_noise': float(self.cfg.nmr_noise),
            'nmr_freq': None if nmr is None else np.asarray(nmr['freq'], float).copy(),
            'nmr_y': None if nmr is None else np.asarray(nmr['y'], float).copy(),
            'nmr_t': None if nmr is None else float(nmr['t']),
            'prog_freq': None if prog is None else np.asarray(prog['freq'], float).copy(),
            'prog_y': None if prog is None else np.asarray(prog['powers'], float).copy(),
            'prog_duration': None if prog is None else float(prog['duration']),
            'pq_t': [float(v) for v in self.pq_t],
            'pq_p': [float(v) for v in self.pq_p],
            'pq_q': [float(v) for v in self.pq_q],
            'paused': bool(self.cfg.paused),
            'instrument': bool(self.cfg.instrument),
            'err': str(self.err),
            'sent': str(self.sent),
            'burn': burn,
            'p0': float(self.model.params.p0),
            'pq_input': self.pq_input,
        }


APP_QSS = """
QMainWindow, QWidget#root, QScrollArea, QSplitter {
    background: #14171C;
    color: #E6E9EF;
    font-size: 13px;
}
QGroupBox {
    background: #1C2028;
    color: #E6E9EF;
    border: 1px solid #2C323E;
    margin-top: 16px;
    padding: 8px;
    font-size: 13px;
}
QGroupBox::title {
    color: #949DB0;
    subcontrol-origin: margin;
    left: 8px;
    padding: 0 4px;
}
QLabel { background: transparent; color: #E6E9EF; font-size: 13px; }
QLabel#status {
    background: #1C2028;
    color: #E6E9EF;
    border: 1px solid #2C323E;
    padding: 8px 12px;
    font-family: "DejaVu Sans Mono", "Nimbus Mono PS", monospace;
    font-size: 13px;
}
QLabel#muted { color: #949DB0; font-family: "DejaVu Sans Mono", "Nimbus Mono PS", monospace; }
QLabel#warn { color: #E5A93C; font-family: "DejaVu Sans Mono", "Nimbus Mono PS", monospace; }
QPushButton, QSpinBox, QDoubleSpinBox, QLineEdit, QCheckBox {
    background: #1C2028;
    color: #E6E9EF;
    border: 1px solid #2C323E;
    padding: 4px 8px;
    font-size: 13px;
}
QLineEdit { font-family: "DejaVu Sans Mono", "Nimbus Mono PS", monospace; }
QPushButton:hover, QSpinBox:hover, QDoubleSpinBox:hover, QLineEdit:hover {
    border-color: #4C8DFF;
}
QPushButton:disabled, QSpinBox:disabled, QDoubleSpinBox:disabled, QCheckBox:disabled {
    color: #949DB0;
}
QSplitter::handle { background: #2C323E; }
QSplitter::handle:horizontal { width: 8px; }
QScrollArea { border: none; }
"""


def _bind():
    pyqt_err = 'not tried'
    try:
        from PyQt6 import QtCore, QtGui, QtWidgets
        return QtCore, QtGui, QtWidgets, QtCore.pyqtSignal
    except Exception as exc:
        pyqt_err = exc
    try:
        from PySide6 import QtCore, QtGui, QtWidgets
        return QtCore, QtGui, QtWidgets, QtCore.Signal
    except Exception as exc:
        raise RuntimeError(f'Qt 6 required.\nPyQt6: {pyqt_err}\nPySide6: {exc}') from None


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument('--check', action='store_true')
    ap.add_argument('--material', default=DEFAULT)
    ap.add_argument('--lstm', type=Path, default=LSTM_WEIGHTS)
    ap.add_argument('--actor', type=Path, default=ACTOR_WEIGHTS)
    args = ap.parse_args(argv)
    if args.check:
        _check_clock()
        print('clock ok')
    QtCore, QtGui, QtWidgets, Signal = _bind()
    # Matplotlib's Qt backend must be imported after the Qt 6 binding is selected.
    from matplotlib.backends.backend_qtagg import FigureCanvasQTAgg as FigureCanvas
    from matplotlib.figure import Figure

    class LoopWorker(QtCore.QObject):
        """Clock, inference, and SCPI. One posted signal; the latest snapshot wins."""

        ready = Signal()

        def __init__(self, engine, boot):
            super().__init__()
            self.engine = engine
            self._boot = boot
            self._lock = threading.Lock()
            self._cmds = []
            self._snap = None
            self._posted = False

        def submit(self, cmd):
            with self._lock:
                self._cmds.append(cmd)

        def take(self):
            with self._lock:
                snap = self._snap
                self._posted = False
            return snap

        def run(self):
            try:
                if self.engine is None:
                    self.engine = LoopEngine(*self._boot)
            except Exception as exc:
                with self._lock:
                    self._snap = {'fatal': str(exc)}
                    self._posted = True
                self.ready.emit()
                return
            self._timer = QtCore.QTimer(self)
            self._timer.setInterval(40)
            self._timer.timeout.connect(self._tick)
            self._timer.start()
            self._tick()

        def _tick(self):
            with self._lock:
                cmds = self._cmds
                self._cmds = []
            skip = False
            sends = 0
            try:
                for name, payload in cmds:
                    if name == 'send':
                        sends += 1
                        continue
                    self.engine.command(name, payload)
                    if name in ('reset', 'mode') or (
                        name == 'cfg' and isinstance(payload, dict) and payload.get('reset')
                    ):
                        skip = True
                if not skip:
                    self.engine.tick()
                for _ in range(sends):
                    self.engine.send()
            except Exception as exc:
                self.engine.cfg.paused = True
                self.engine.paused_at = time.monotonic()
                self.engine.err = str(exc)
            snap = self.engine.snapshot()
            with self._lock:
                self._snap = snap
                post = not self._posted
                self._posted = True
            if post:
                self.ready.emit()

    class LoopWindow(QtWidgets.QMainWindow):
        def __init__(self, engine, threaded, material=None, lstm=None, actor=None):
            super().__init__()
            self.setWindowTitle('ssRF loop')
            self.engine = engine
            self._boot = (material, lstm, actor)
            self.worker = None
            self.thread = None
            self._pending = None
            self._paused = False if engine is None else bool(engine.cfg.paused)
            self._p0_ready = False
            self._p0_touched = False
            self._setting_p0 = False
            self._fields = {
                'csv_path': '' if engine is None else engine.cfg.csv_path,
                'gen_addr': '' if engine is None else engine.cfg.gen_addr,
            }
            self._build(QtCore, QtGui, QtWidgets, FigureCanvas, Figure)
            if threaded:
                self._start_thread()
            else:
                self.apply(engine.snapshot())

        def _build(self, QtCore, QtGui, widgets, FigureCanvas, Figure):
            root = widgets.QWidget()
            root.setObjectName('root')
            self.setCentralWidget(root)
            outer = widgets.QVBoxLayout(root)
            outer.setContentsMargins(16, 16, 16, 16)
            outer.setSpacing(12)

            self.status = widgets.QLabel('—')
            self.status.setObjectName('status')
            self.status.setWordWrap(False)
            self.status.setTextInteractionFlags(
                QtCore.Qt.TextInteractionFlag.TextSelectableByMouse)
            font = QtGui.QFont('DejaVu Sans Mono')
            font.setStyleHint(QtGui.QFont.StyleHint.Monospace)
            font.setFixedPitch(True)
            self.status.setFont(font)
            self.note = widgets.QLabel('—')
            self.note.setObjectName('muted')
            self.note.setWordWrap(True)
            outer.addWidget(self.status)
            outer.addWidget(self.note)

            controls = widgets.QWidget()
            controls.setObjectName('root')
            col = widgets.QVBoxLayout(controls)
            col.setContentsMargins(0, 0, 0, 0)
            col.setSpacing(12)

            run_box, run_lay = self._group(widgets, 'Run / Hold / Reset')
            row = widgets.QHBoxLayout()
            row.setSpacing(8)
            self.hold_btn = widgets.QPushButton('Hold')
            self.reset_btn = widgets.QPushButton('Reset')
            self.hold_btn.clicked.connect(self._on_hold)
            self.reset_btn.clicked.connect(self._on_reset)
            row.addWidget(self.hold_btn)
            row.addWidget(self.reset_btn)
            row.addStretch(1)
            run_lay.addRow(row)
            self.p0 = self._spin(widgets, 0.0, -0.99, 0.99, 0.01, 3)
            run_lay.addRow('initial P', self.p0)
            col.addWidget(run_box)

            delay_box, delay_lay = self._group(widgets, 'Delays & Clock')
            cfg = Cfg() if self.engine is None else self.engine.cfg
            self.period = self._spin(widgets, cfg.period, 0.05, 30, 0.05, 2)
            self.rf_delay = self._spin(widgets, cfg.rf_delay, 0, 120, 0.1, 2)
            self.sweeps = widgets.QSpinBox()
            self.sweeps.setRange(1, 10000)
            self.sweeps.setValue(int(cfg.sweeps))
            self.sweep_delay = self._spin(widgets, cfg.sweep_delay, 0.001, 30, 0.005, 3)
            self.sim_step = self._spin(widgets, cfg.sim_step, 0.0, 30, 0.1, 2)
            delay_lay.addRow('clock s', self.period)
            delay_lay.addRow('send to generator s', self.rf_delay)
            delay_lay.addRow('sweeps', self.sweeps)
            delay_lay.addRow('sweep delay s', self.sweep_delay)
            delay_lay.addRow('sim s / s', self.sim_step)
            col.addWidget(delay_box)

            rf_box, rf_lay = self._group(widgets, 'ss-RF / AFP')
            self.ssrf = widgets.QCheckBox('ss-RF')
            self.ssrf.setChecked(bool(cfg.ssrf))
            self.afp = widgets.QCheckBox('AFP')
            self.afp.setChecked(bool(cfg.afp))
            self.dnp = widgets.QCheckBox('DNP')
            self.dnp.setChecked(bool(cfg.dnp))
            for box in (self.ssrf, self.afp, self.dnp):
                rf_lay.addRow(box)
            col.addWidget(rf_box)

            nmr_box, nmr_lay = self._group(widgets, 'NMR source')
            self.mode = widgets.QCheckBox('Instrument loop')
            self.mode.setChecked(bool(cfg.instrument))
            self.nmr_noise = self._spin(widgets, cfg.nmr_noise, 0.0, 1.0, 0.0001, 4)
            self.path_note = widgets.QLabel(self._fields['csv_path'] or '—')
            self.path_note.setObjectName('muted')
            self.path_note.setWordWrap(True)
            self.addr_note = widgets.QLabel(self._fields['gen_addr'] or '—')
            self.addr_note.setObjectName('muted')
            self.addr_note.setWordWrap(True)
            edit_csv = widgets.QPushButton('Edit NMR file...')
            edit_addr = widgets.QPushButton('Edit generator...')
            self.send_btn = widgets.QPushButton('Send program')
            edit_csv.clicked.connect(lambda: self._edit_field(
                'csv_path', 'NMR file', 'path to spectrum csv', self.path_note))
            edit_addr.clicked.connect(lambda: self._edit_field(
                'gen_addr', 'RF generator', 'host or host:5025', self.addr_note))
            self.send_btn.clicked.connect(lambda: self._submit(('send', None)))
            nmr_lay.addRow(self.mode)
            nmr_lay.addRow('NMR noise σ', self.nmr_noise)
            nmr_lay.addRow(edit_csv)
            nmr_lay.addRow(self.path_note)
            nmr_lay.addRow(edit_addr)
            nmr_lay.addRow(self.addr_note)
            nmr_lay.addRow(self.send_btn)
            col.addWidget(nmr_box)
            col.addStretch(1)

            self._sim_controls = (
                self.period, self.rf_delay, self.sweeps, self.sweep_delay, self.sim_step,
                self.ssrf, self.afp, self.dnp, self.nmr_noise,
            )
            self._live_controls = (edit_csv, edit_addr, self.send_btn)

            scroll = widgets.QScrollArea()
            scroll.setWidgetResizable(True)
            scroll.setFrameShape(widgets.QFrame.Shape.NoFrame)
            scroll.setWidget(controls)

            plots = widgets.QWidget()
            plots.setObjectName('root')
            grid = widgets.QGridLayout(plots)
            grid.setContentsMargins(0, 0, 0, 0)
            grid.setSpacing(12)
            self.ax_s, nmr_canvas = self._plot(FigureCanvas, Figure, 'NMR readout', 'R', 'intensity')
            self.ax_u, pulse_canvas = self._plot(FigureCanvas, Figure, 'Pulse program', 'R', 'U')
            self.ax_q, pq_canvas = self._plot(FigureCanvas, Figure, 'P and Q', 'simulation time (s)', 'percent')
            self.spec_line, = self.ax_s.plot([], [], color='#4C8DFF', lw=1.2)
            self.prog_line, = self.ax_u.plot([], [], color='#E5A93C', lw=1.2, drawstyle='steps-mid')
            self.p_line, = self.ax_q.plot([], [], color='#4C8DFF', lw=1.6, label='model P')
            self.q_line, = self.ax_q.plot([], [], color='#E5A93C', lw=1.6, label='model Q')
            legend = self.ax_q.legend(frameon=True, loc='best', fontsize=11)
            legend.get_frame().set_facecolor('#1C2028')
            legend.get_frame().set_edgecolor('#2C323E')
            for text in legend.get_texts():
                text.set_color('#E6E9EF')
            grid.addWidget(nmr_canvas, 0, 0)
            grid.addWidget(pulse_canvas, 0, 1)
            grid.addWidget(pq_canvas, 1, 0, 1, 2)
            grid.setRowStretch(1, 1)
            grid.setColumnStretch(0, 1)
            grid.setColumnStretch(1, 1)

            split = widgets.QSplitter(QtCore.Qt.Orientation.Horizontal)
            split.addWidget(scroll)
            split.addWidget(plots)
            split.setStretchFactor(0, 0)
            split.setStretchFactor(1, 1)
            outer.addWidget(split, 1)

            if self.engine is not None:
                self._setting_p0 = True
                self.p0.setValue(float(self.engine.model.params.p0))
                self._setting_p0 = False
                self._p0_ready = True
            self.p0.valueChanged.connect(self._on_p0)
            for widget in (
                self.period, self.rf_delay, self.sweep_delay, self.sim_step, self.nmr_noise,
            ):
                widget.valueChanged.connect(self._push)
            self.sweeps.valueChanged.connect(self._push)
            for widget in (self.ssrf, self.afp, self.dnp):
                widget.toggled.connect(self._push)
            self.mode.toggled.connect(self._on_mode)
            self._sync_enabled()
            self.resize(1180, 900)

        def _group(self, widgets, title):
            box = widgets.QGroupBox(title)
            lay = widgets.QFormLayout(box)
            lay.setSpacing(8)
            lay.setContentsMargins(12, 16, 12, 12)
            return box, lay

        def _spin(self, widgets, value, lo, hi, step, decimals):
            box = widgets.QDoubleSpinBox()
            box.setRange(lo, hi)
            box.setDecimals(decimals)
            box.setSingleStep(step)
            box.setValue(value)
            return box

        def _plot(self, FigureCanvas, Figure, title, xlabel, ylabel):
            fig = Figure(layout='constrained')
            fig.patch.set_facecolor('#14171C')
            ax = fig.add_subplot(111)
            ax.set_facecolor('#1C2028')
            ax.set_title(title, color='#E6E9EF', fontsize=13)
            ax.set_xlabel(xlabel, color='#949DB0', fontsize=12)
            ax.set_ylabel(ylabel, color='#949DB0', fontsize=12)
            ax.tick_params(colors='#949DB0', labelsize=11)
            ax.grid(True, color='#2C323E', lw=0.6)
            for spine in ax.spines.values():
                spine.set_color('#2C323E')
            canvas = FigureCanvas(fig)
            expand = QtWidgets.QSizePolicy.Policy.Expanding
            canvas.setSizePolicy(expand, expand)
            return ax, canvas

        def _start_thread(self):
            self.thread = QtCore.QThread(self)
            self.worker = LoopWorker(self.engine, self._boot)
            self.worker.moveToThread(self.thread)
            self.thread.started.connect(self.worker.run)
            self.worker.ready.connect(self._on_ready, QtCore.Qt.ConnectionType.QueuedConnection)
            self.worker.submit(('cfg', self._collect()))
            self.flush = QtCore.QTimer(self)
            self.flush.setInterval(50)
            self.flush.timeout.connect(self._flush)
            self.flush.start()
            self.thread.start()

        def _collect(self):
            cfg = {
                'period': float(self.period.value()),
                'rf_delay': float(self.rf_delay.value()),
                'sweeps': int(self.sweeps.value()),
                'sweep_delay': float(self.sweep_delay.value()),
                'sim_step': float(self.sim_step.value()),
                'nmr_noise': float(self.nmr_noise.value()),
                'ssrf': self.ssrf.isChecked(),
                'afp': self.afp.isChecked(),
                'dnp': self.dnp.isChecked(),
                'instrument': self.mode.isChecked(),
                'csv_path': self._fields['csv_path'],
                'gen_addr': self._fields['gen_addr'],
            }
            if self._p0_ready:
                cfg['p0'] = float(self.p0.value())
            return cfg

        def _submit(self, cmd):
            if self.worker is not None:
                self.worker.submit(cmd)
            else:
                self.engine.command(*cmd)
                self.apply(self.engine.snapshot())

        def _push(self, *_args):
            self._submit(('cfg', self._collect()))

        def _on_p0(self, value):
            if self._setting_p0:
                return
            self._p0_touched = True
            self._p0_ready = True
            cfg = self._collect()
            cfg['p0'] = float(value)
            cfg['reset'] = True
            self._submit(('cfg', cfg))

        def _on_reset(self):
            cfg = self._collect()
            cfg['reset'] = True
            self._submit(('cfg', cfg))

        def _on_hold(self):
            self._paused = not self._paused
            self._submit(('run' if not self._paused else 'hold', None))
            self.hold_btn.setText('Run' if self._paused else 'Hold')
            self._sync_enabled()

        def _on_mode(self, live):
            self._submit(('mode', bool(live)))
            self._sync_enabled()

        def _edit_field(self, key, title, label, note):
            text, ok = QtWidgets.QInputDialog.getText(
                self, title, label, QtWidgets.QLineEdit.EchoMode.Normal, self._fields[key])
            if not ok:
                return
            self._fields[key] = text.strip()
            note.setText(self._fields[key] or '—')
            note.setToolTip(self._fields[key])
            self._submit(('cfg', self._collect()))

        def _on_ready(self):
            snap = self.worker.take()
            if snap is not None:
                self._pending = snap

        def _flush(self):
            if self._pending is None:
                return
            snap = self._pending
            self._pending = None
            self.apply(snap)

        def _sync_enabled(self):
            live = self.mode.isChecked()
            running = not self._paused
            for widget in self._sim_controls:
                widget.setEnabled(not live)
            for widget in self._live_controls:
                widget.setEnabled(live)
            self.p0.setEnabled(not running)
            self.mode.setEnabled(not running)

        def _note(self, snap):
            if snap['err']:
                return snap['err'], True
            if snap['instrument']:
                return snap['sent'] or 'list mode, not sent', False
            return snap['burn'], False

        def apply(self, snap):
            if snap.get('fatal'):
                self.note.setText(snap['fatal'])
                self.note.setObjectName('warn')
                self.note.style().unpolish(self.note)
                self.note.style().polish(self.note)
                return
            self._paused = bool(snap['paused'])
            self.hold_btn.setText('Run' if self._paused else 'Hold')
            if not self._p0_ready and not self._p0_touched:
                self._setting_p0 = True
                self.p0.setValue(float(snap['p0']))
                self._setting_p0 = False
                self._p0_ready = True
            if bool(snap['instrument']) != self.mode.isChecked():
                self.mode.blockSignals(True)
                self.mode.setChecked(bool(snap['instrument']))
                self.mode.blockSignals(False)
            self.status.setText(_status_text(snap))
            text, warn = self._note(snap)
            self.note.setText(text)
            name = 'warn' if warn else 'muted'
            if self.note.objectName() != name:
                self.note.setObjectName(name)
                self.note.style().unpolish(self.note)
                self.note.style().polish(self.note)
            self._draw(snap)
            self._sync_enabled()

        def _draw(self, snap):
            if snap['nmr_y'] is None:
                self.spec_line.set_data([], [])
                self.ax_s.set_title('NMR readout', color='#E6E9EF', fontsize=13)
            else:
                self.spec_line.set_data(snap['nmr_freq'], snap['nmr_y'])
                self.ax_s.set_title(
                    f"NMR average  σ {snap['nmr_noise']:.4g}    t = {snap['nmr_t']:.2f} s",
                    color='#E6E9EF', fontsize=13,
                )
                self.ax_s.relim()
                self.ax_s.autoscale_view()
            if snap['prog_y'] is not None:
                self.prog_line.set_data(snap['prog_freq'], snap['prog_y'])
                self.ax_u.set_title(
                    f"program infer {_ms(snap['pulse_dt']).strip()}    T = {snap['prog_duration']:.2f} s",
                    color='#E6E9EF', fontsize=13,
                )
                self.ax_u.relim()
                self.ax_u.autoscale_view()
            self.ax_q.set_title(
                f"P and Q  ·  {snap['pq_input']}  ·  P/Q infer {_ms(snap['pq_dt']).strip()}",
                color='#E6E9EF', fontsize=13,
            )
            if snap['pq_t']:
                t = snap['pq_t']
                yp = [100.0 * v for v in snap['pq_p']]
                yq = [100.0 * v for v in snap['pq_q']]
                self.p_line.set_data(t, yp)
                self.q_line.set_data(t, yq)
                self.ax_q.set_xlim(t[0], t[0] + max(t[-1] - t[0], 1.0))
                lo, hi = min(yp + yq), max(yp + yq)
                pad = max(1.0, 0.12 * (hi - lo if hi > lo else 1.0))
                self.ax_q.set_ylim(lo - pad, hi + pad)
            else:
                self.p_line.set_data([], [])
                self.q_line.set_data([], [])
            self.ax_s.figure.canvas.draw_idle()
            self.ax_u.figure.canvas.draw_idle()
            self.ax_q.figure.canvas.draw_idle()

        def closeEvent(self, event):
            if self.thread is not None and self.thread.isRunning():
                self.thread.quit()
                self.thread.wait(1500)
            super().closeEvent(event)

    app = QtWidgets.QApplication.instance() or QtWidgets.QApplication([] if args.check else sys.argv)
    app.setStyleSheet(APP_QSS)
    if args.check:
        blank = dict(
            edge=1, rf_pending=1, rf_eta=None, nmr_pending=0, nmr_eta=None,
            acq_n=None, acq_need=None, pq=None, true_p=0.1, true_q=-0.2,
            pq_dt=None, pulse_dt=None, rf_delay=0.4,
        )
        full = dict(
            blank, rf_eta=0.4, nmr_eta=12.0, acq_n=3, acq_need=8, pq=(0.12, -0.034),
            pq_dt=0.0005, pulse_dt=0.012, rf_delay=1.25, true_p=-0.5, true_q=0.25,
        )
        assert [len(line) for line in _status_text(blank).splitlines()] == [
            len(line) for line in _status_text(full).splitlines()
        ]
        eng = LoopEngine(args.material, args.lstm, args.actor)
        eng.cfg.rf_delay = 0.0
        eng.cfg.sweep_delay = 10.0
        eng.cfg.sweeps = 1
        eng.cfg.sim_step = 0.06
        eng.cfg.ssrf = True
        eng.reset()
        win = LoopWindow(eng, False)
        assert app.styleSheet() == APP_QSS
        assert win.styleSheet() == '' and win.status.styleSheet() == ''
        titles = {box.title() for box in win.findChildren(QtWidgets.QGroupBox)}
        assert {'Run / Hold / Reset', 'Delays & Clock', 'ss-RF / AFP', 'NMR source'} <= titles
        assert win.findChildren(QtWidgets.QSplitter)
        assert eng.pq is not None and math.isfinite(eng.pq[0]) and math.isfinite(eng.pq[1])
        assert 'true P' in win.status.text() and 'true Q' in win.status.text()
        assert eng.clock.pending('rf') == 1
        eng.clock.edge = 1
        t_before = float(eng.model.t)
        eng._on_edge()
        assert float(eng.model.t) == t_before
        assert eng.clock.pending('nmr') == 0 and eng.acq is not None and eng.acq['n'] == 0
        eng.clock.edge = 2
        eng._on_edge()
        assert float(eng.model.t) == t_before
        assert abs(float(eng.model.params.dt) - STEP_DT) < 1e-15
        assert eng.step == 0.0
        eng._sim(0.06)
        assert abs(float(eng.model.t) - t_before - 0.06) < 1e-9
        assert abs(eng.playback - 0.06) < 1e-9
        eng._infer()
        assert abs(eng.step - 0.06 / STEP_DT) < 1e-6
        assert eng.readout is None and eng.acq['n'] == 0
        assert len(eng.pq_t) >= 3
        assert eng.pq_dt >= 0.0 and eng.pulse_dt >= 0.0
        win.apply(eng.snapshot())
        text = win.status.text()
        assert 'P/Q infer' in text and 'program infer' in text and 'send' in text and 'ms' in text
        assert 'edge' in text and 'RF' in text and 'NMR' in text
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
        clean = _snapshot(eng.model)[1].copy()
        eng._start_acq()
        eng._sim(0.02)
        win.apply(eng.snapshot())
        shown = np.asarray(win.ax_s.lines[0].get_ydata(), float)
        assert eng.readout is not None and shown.shape == clean.shape
        assert not np.allclose(shown, clean)
        assert 'NMR average' in win.ax_s.get_title() and '0.05' in win.ax_s.get_title()
        with tempfile.TemporaryDirectory() as tmp:
            csv_path = Path(tmp) / 'nmr.csv'
            np.savetxt(csv_path, np.linspace(0.01, 0.02, eng.obs_dim), delimiter=',')
            _freq, col = read_nmr_csv(csv_path, eng.obs_dim, np.arange(eng.obs_dim))
            assert col.shape == (eng.obs_dim,)
            eng.cfg.csv_path = str(csv_path)
            eng.set_mode(True)
            eng._refresh_instrument()
            assert eng.pq_input == 'NMR file' and eng.clock.pending('rf') >= 0
            eng.cfg.gen_addr = ''
            eng.send()
            assert 'empty' in eng.err.lower()
            win.apply(eng.snapshot())
            assert 'empty' in win.note.text().lower()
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
        assert win.period.isEnabled() and not win.send_btn.isEnabled()
        win.hold_btn.click()
        assert win.p0.isEnabled()
        win.close()
        print('loop ok')
        return 0
    win = LoopWindow(None, True, args.material, args.lstm, args.actor)
    win.show()
    return app.exec()


if __name__ == '__main__':
    sys.exit(main())
