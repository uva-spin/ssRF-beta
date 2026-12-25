import sys
import time
from collections import deque

import numpy as np
import torch

from ssrf_realtime.material_config import MaterialConfig
from ssrf_realtime.presets import material_path

from ssrf_loop.clock import Clock
from ssrf_loop.config import Cfg
from ssrf_loop.constants import LIVE_TRACE, STEP_DT, TRACE
from ssrf_loop.generator import normalize_gen_mode, send_program, stop_generator_output
from ssrf_loop.nmr import NmrListener, last_trig, parse_nmr_payload
from ssrf_loop.polarization import load_polarization_model, predict_polarization
from ssrf_loop.rf_profile import load_rf_profile, predict_rf_profile, zero_weak_rf_bins
from ssrf_loop.sim import average_sweeps, coast, play, run_afp, snapshot


class LoopEngine:
    """Clocked sim, inference, and SCPI. No widgets."""

    def __init__(self, material, polarization_ckpt, rf_profile_ckpt):
        self.material = material
        self.cfg = Cfg()
        self.polarization_net, self.polarization_stats = load_polarization_model(polarization_ckpt)
        self.rf_profile, self.rf_bounds, self.obs_dim = load_rf_profile(rf_profile_ckpt)
        self.rng = np.random.default_rng()
        self.nmr = NmrListener()
        self.pq_t = deque(maxlen=TRACE)
        self.pq_p = deque(maxlen=TRACE)
        self.pq_q = deque(maxlen=TRACE)
        self.live_trace_t = deque(maxlen=LIVE_TRACE)
        self.live_trace_ip = deque(maxlen=LIVE_TRACE)
        self.live_trace_im = deque(maxlen=LIVE_TRACE)
        self.live_freq = None
        self.live_y = None
        self.monitor_R = 0.0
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
        elif name == 'monitor_r':
            self.set_monitor_r(float(payload))
        elif name == 'live_trace_reset':
            self._clear_live_trace()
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
        for key in (
            'rf_delay', 'rf_delay_std', 'sweep_delay', 'sweep_delay_std',
            'nmr_overhead', 'nmr_noise', 'sim_step',
        ):
            if key in cfg:
                setattr(self.cfg, key, float(cfg[key]))
        if 'sweeps' in cfg:
            self.cfg.sweeps = int(cfg['sweeps'])
        for key in ('ssrf', 'afp', 'dnp'):
            if key in cfg:
                setattr(self.cfg, key, bool(cfg[key]))
        if 'instrument' in cfg:
            live = bool(cfg['instrument'])
            if live != bool(self.cfg.instrument):
                self.set_mode(live)
        if 'nmr_port' in cfg:
            port = int(cfg['nmr_port'])
            if port != int(self.cfg.nmr_port):
                self.cfg.nmr_port = port
                if self.cfg.instrument:
                    self.nmr.start(port)
            else:
                self.cfg.nmr_port = port
        if 'gen_addr' in cfg:
            self.cfg.gen_addr = str(cfg['gen_addr'])
        if 'gen_send_mode' in cfg:
            mode = normalize_gen_mode(cfg['gen_send_mode'])
            if mode != self.cfg.gen_send_mode:
                stop_generator_output(self.cfg.gen_send_mode)
            self.cfg.gen_send_mode = mode
        for key in ('gen_rf_seconds', 'gen_bin_us', 'gen_step_us'):
            if key in cfg:
                setattr(self.cfg, key, float(cfg[key]))
        if 'gen_auto' in cfg:
            self.cfg.gen_auto = str(cfg['gen_auto'])
        if 'model_input' in cfg:
            model_input = 'sim' if str(cfg['model_input']) == 'sim' else 'real'
            if model_input != self.cfg.model_input:
                self.cfg.model_input = model_input
                self.phys_at = time.monotonic()  # the simulated sample goes on from now, no jump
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
        self._clear_live_trace()
        self.live_freq = None
        self.live_y = None
        self.phys_at = time.monotonic()
        if self.cfg.instrument:
            self.nmr.start(int(self.cfg.nmr_port))
        else:
            self.nmr.stop()
            stop_generator_output(self.cfg.gen_send_mode)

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
        self.nmr_real = None  # the last LabVIEW spectrum (instrument loop)
        self.nmr_real_n = 0
        self._sweeps_drawn = False
        self.pq_t.clear()
        self.pq_p.clear()
        self.pq_q.clear()
        self._clear_live_trace()
        self.live_freq = None
        self.live_y = None
        self.monitor_R = float(self.model.params.rf_burn_R)
        self.clock = Clock(float(self.cfg.period), time.monotonic())
        self.phys_at = time.monotonic()
        self.nmr.clear()
        self._infer()
        self._record_live()

    def _clear_live_trace(self):
        self.live_trace_t.clear()
        self.live_trace_ip.clear()
        self.live_trace_im.clear()

    def set_monitor_r(self, r):
        self.monitor_R = float(r)
        self.model.params.rf_burn_R = self.monitor_R

    def _record_live(self):
        """Sample true lineshape state on every physics step (not clock cycles)."""
        if self.cfg.instrument and self.cfg.model_input != 'sim':
            return
        freq, y = snapshot(self.model)
        self.live_freq = np.asarray(freq, float)
        self.live_y = np.asarray(y, float)
        vals = self.model.local_intensities(self.monitor_R, use_reference=False)
        self.live_trace_t.append(float(self.model.t))
        self.live_trace_ip.append(float(vals['Iplus']))
        self.live_trace_im.append(float(vals['Iminus']))

    def tick(self):
        now = self.paused_at if self.cfg.paused else time.monotonic()
        if not self.cfg.paused and self.cfg.instrument:
            try:
                if self.cfg.model_input == 'sim':  # the simulated sample keeps running: the model reads it
                    self._advance_physics(now)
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
                    self._on_cycle()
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
        self._record_live()

    def _on_cycle(self):
        released = []
        for _cycles, kind, payload in self.clock.pop():
            if kind == 'rf':
                released.append(payload)
            elif kind == 'nmr':
                self.readout = payload
        for payload in released:
            self._accept(payload)
        if released and not self.cfg.instrument:
            self._start_acq()
        before = self.program
        self._infer()
        self._auto_send(before)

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
            n = run_afp(self.model)
            self.afp_note = f'AFP {n} bins' if n else 'AFP: no Q<0 bins'
        powers = zero_weak_rf_bins(packet['powers'], self.rf_bounds[0])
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

    def _gauss_delay(self, mean, std):
        """One non-negative draw from N(mean, std). std <= 0 returns the mean."""
        mean = float(mean)
        std = float(std)
        draw = mean if std <= 0.0 else float(self.rng.normal(mean, std))
        return 0.0 if draw < 0.0 else draw

    def _start_acq(self):
        n = int(self.cfg.sweeps)
        if n < 1:
            raise ValueError('Sweeps must be at least 1')
        if float(self.cfg.sweep_delay) <= 0.0:
            raise ValueError('Sweep delay must be positive')
        freq, _y = snapshot(self.model)
        self.acq = {
            'n': 0, 'need': n, 'acc': None, 'settle': False,
            'next': float(self.model.t) + self._gauss_delay(
                self.cfg.sweep_delay, self.cfg.sweep_delay_std),
            'freq': np.asarray(freq, float),
        }

    def _finish_acq(self):
        acq = self.acq
        self.nmr_shown = {
            'freq': acq['freq'], 'y': acq['acc'] / acq['n'], 't': float(self.model.t),
        }
        self.readout = dict(self.nmr_shown)
        self.acq = None
        self._sweeps_drawn = True

    def _take_sweep(self):
        acq = self.acq
        if acq.get('settle'):
            self._finish_acq()
            return
        _freq, y = snapshot(self.model)
        y = average_sweeps([y], self.cfg.nmr_noise, self.rng)
        acq['acc'] = y if acq['acc'] is None else acq['acc'] + y
        acq['n'] += 1
        if acq['n'] >= acq['need']:
            overhead = float(self.cfg.nmr_overhead)
            if overhead > 0.0:
                acq['settle'] = True
                acq['next'] = float(self.model.t) + overhead
                return
            self._finish_acq()
            return
        acq['next'] = float(self.model.t) + self._gauss_delay(
            self.cfg.sweep_delay, self.cfg.sweep_delay_std)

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
            play(self.model, self.burn[0], chunk, dnp)
            self.burn[1] -= chunk
            self.playback += chunk
            step -= chunk
            if self.burn[1] <= 1e-4:
                self.burn = None
                held, self.held = self.held, None
                if held is not None:
                    self._begin(held)
        if step > 0.0:
            coast(self.model, step, dnp)

    def _infer(self):
        freq, total = snapshot(self.model)
        if self.readout is None:
            observed = np.asarray(total, float)
            self.pq_input = 'lineshape, waiting for NMR'
        else:
            observed = np.asarray(self.readout['y'], float)
            self.pq_input = f"NMR average of {int(self.cfg.sweeps)} sweeps"
        self._apply_models(observed, total, freq, enqueue=True)

    def _apply_models(self, observed, pulse_spec, freq, enqueue, *, raise_on_error=True):
        observed = np.asarray(observed, float)
        pulse_spec = np.asarray(pulse_spec, float)
        freq = np.asarray(freq, float)
        errors = []

        pol_bins = int(self.polarization_stats['num_bins'])
        try:
            if observed.size != pol_bins:
                raise ValueError(f'spectrum has {observed.size} bins, expects {pol_bins}')
            t0 = time.perf_counter()
            p, q, self.step = predict_polarization(
                self.polarization_net, self.polarization_stats, observed, self.playback)
            self.pq_dt = time.perf_counter() - t0
            self.pq = (p, q)
            self.pq_t.append(float(self.model.t))
            self.pq_p.append(p)
            self.pq_q.append(q)
        except Exception as exc:
            msg = f'Polarization model: {exc}'
            print(f'[Model] {msg}', file=sys.stderr, flush=True)
            errors.append(msg)

        try:
            if pulse_spec.size != self.obs_dim:
                raise ValueError(f'spectrum has {pulse_spec.size} bins, expects {self.obs_dim}')
            t1 = time.perf_counter()
            powers, duration = predict_rf_profile(
                self.rf_profile, self.rf_bounds, pulse_spec, torch.device('cpu'))
            self.pulse_dt = time.perf_counter() - t1
            if powers.size != freq.size:
                raise ValueError(f'pulse has {powers.size} bins, frequency axis has {freq.size}')
            self.program = {'freq': freq, 'powers': powers, 'duration': float(duration)}
            if enqueue:
                self.clock.enqueue(
                    self._gauss_delay(self.cfg.rf_delay, self.cfg.rf_delay_std), 'rf', {
                        'powers': powers.copy(), 'duration': float(duration),
                    })
        except Exception as exc:
            msg = f'RF profile model: {exc}'
            print(f'[Model] {msg}', file=sys.stderr, flush=True)
            errors.append(msg)

        if errors:
            combined = '; '.join(errors)
            if raise_on_error:
                raise ValueError(combined)
            return combined
        return ''

    def _refresh_instrument(self):
        """Infer only when LabVIEW has sent a new spectrum. Otherwise keep waiting."""
        self.nmr.start(int(self.cfg.nmr_port))
        listen_err = self.nmr.error()
        payload = self.nmr.take()
        if payload is None:
            if listen_err:
                self.err = listen_err
            elif self.err.startswith('NMR listen'):
                self.err = ''
            if self.readout is None and not self.err:
                port = self.nmr.bound_port() or int(self.cfg.nmr_port)
                self.pq_input = f'waiting for NMR :{port}'
            return
        freq, _y = snapshot(self.model)
        try:
            freq, y = parse_nmr_payload(payload, None, freq)
        except ValueError as exc:
            self.err = str(exc)
            if self.cfg.model_input == 'sim':  # the spectrum still set the pace
                self.nmr_real_n += 1
                self._simulated_loop(self.err)
            return
        self.nmr_real = {'freq': freq, 'y': y, 't': float(self.model.t)}
        self.nmr_real_n += 1
        if self.cfg.model_input == 'sim':
            self._simulated_loop('')
            return
        self.readout = {'freq': freq, 'y': y, 't': float(self.model.t)}
        self.nmr_shown = self.readout
        self.pq_input = 'NMR socket'
        before = self.program
        self.err = self._apply_models(y, y, freq, enqueue=False, raise_on_error=False)
        if 'bins, expects' in (self.err or '') and last_trig:  # say where the count came from
            self.err += (f" (TRIG line: {last_trig['points']} points by {last_trig['how']}, header "
                         f"{last_trig['header']} numbers; see logs/last_nmr_packet.txt)")
        self._auto_send(before)

    def _simulated_loop(self, real_err):
        """One NMR exp loop paced by a LabVIEW spectrum, with the simulated sample as the model's input: infer from
        its spectrum, play the program on it (it answers the RF the generator drives), and auto send."""
        freq, total = snapshot(self.model)
        freq = np.asarray(freq, float)
        y = average_sweeps([np.asarray(total, float)], self.cfg.nmr_noise, self.rng)
        self.readout = {'freq': freq, 'y': y, 't': float(self.model.t)}
        self.nmr_shown = self.readout
        self.pq_input = f'simulated sample, paced by LabVIEW spectrum #{self.nmr_real_n}'
        before = self.program
        err = self._apply_models(y, total, freq, enqueue=False, raise_on_error=False)
        self.err = '; '.join(e for e in (real_err and f'LabVIEW spectrum not read: {real_err}', err) if e)
        if self.program is not before and self.program is not None:
            self._accept({'powers': np.asarray(self.program['powers'], float).copy(),
                          'duration': float(self.program['duration'])})
        self._auto_send(before)

    def _auto_send(self, before):
        """auto send: the program just inferred (a new NMR spectrum, or a simulation clock cycle), sent as the
        Send button sends it."""
        if self.program is before or self.cfg.gen_auto != 'every':
            return
        err = self.err
        self.send()
        self.err = '; '.join(e for e in (err, self.err) if e)

    def send(self):
        try:
            if self.program is None:
                raise ValueError('No pulse program yet')
            if not str(self.cfg.gen_addr).strip():
                raise ValueError('Generator address is empty')
            self.sent = send_program(
                self.cfg.gen_send_mode,
                self.cfg.gen_addr,
                self.program,
                u_max=float(self.rf_bounds[0]),
                seconds=float(self.cfg.gen_rf_seconds),
                bin_us=float(self.cfg.gen_bin_us),
                step_us=float(self.cfg.gen_step_us),
            )
        except Exception as exc:
            self.err = str(exc)
            self.sent = ''
            return
        self.err = ''

    def snapshot(self):
        now = self.paused_at if self.cfg.paused else time.monotonic()
        nmr = self.nmr_shown
        prog = self.program
        true = self.model.polarizations()
        burn = 'idle' if self.burn is None else f'playing {self.burn[1]:.2f} s left'
        if self.held is not None:
            burn += ', newer program waiting'
        if not self.cfg.instrument or self.cfg.model_input == 'sim':
            burn = f'{self.afp_note}  {burn}'
        return {
            'cycles': int(self.clock.cycles),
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
            'live_freq': None if self.live_freq is None else np.asarray(self.live_freq, float).copy(),
            'live_y': None if self.live_y is None else np.asarray(self.live_y, float).copy(),
            'live_trace_t': [float(v) for v in self.live_trace_t],
            'live_trace_ip': [float(v) for v in self.live_trace_ip],
            'live_trace_im': [float(v) for v in self.live_trace_im],
            'monitor_r': float(self.monitor_R),
            'paused': bool(self.cfg.paused),
            'instrument': bool(self.cfg.instrument),
            'nmr_listen': self._nmr_listen(),
            'err': str(self.err),
            'sent': str(self.sent),
            'burn': burn,
            'p0': float(self.model.params.p0),
            'pq_input': self.pq_input,
            'gen_send_mode': str(self.cfg.gen_send_mode),
            'gen_auto': str(self.cfg.gen_auto),
            'model_input': str(self.cfg.model_input),
            'nmr_real_n': int(self.nmr_real_n),
        }

    def _nmr_listen(self):
        if not self.cfg.instrument:
            return ''
        err = self.nmr.error()
        if err:
            return err
        port = self.nmr.bound_port() or int(self.cfg.nmr_port)
        return f'listening :{port}'