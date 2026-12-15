"""MXG + NI analog outputs for external FM/AM (from run_power_profile.py)."""
from __future__ import annotations

import time


class MxgError(RuntimeError):
    pass


class MxgDriver:
    def __init__(self, setup):
        self.setup = setup
        self._inst = None
        self._task = None
        self._writer = None

    def __enter__(self):
        try:
            import pyvisa
        except ImportError as exc:
            raise MxgError('pyvisa required for AM/FM generator mode') from exc
        addr = self.setup.mxg_address
        if not str(addr).strip():
            raise MxgError('mxg_address is empty')
        rm = pyvisa.ResourceManager()
        try:
            self._inst = rm.open_resource(addr)
            self._inst.timeout = 10_000
        except Exception as exc:
            raise MxgError(f'cannot open MXG {addr!r} ({exc})') from exc
        return self

    def __exit__(self, *_args):
        self.stop()
        if self._inst is not None:
            try:
                self._inst.close()
            except Exception:
                pass
            self._inst = None

    def configure_mxg(self, cw_dbm, cal, fm_on=True, am_on=True):
        inst = self._require_inst()
        center = float(self.setup.center_mhz) * 1e6
        inst.write('*RST')
        inst.write(f'SOUR:FREQ:CW {center:.0f}')
        inst.write(f'SOUR:POW {cw_dbm:.2f}')
        inst.write(f'SOUR:FM:STAT {"ON" if fm_on else "OFF"}')
        inst.write(f'SOUR:AM:STAT {"ON" if am_on else "OFF"}')
        inst.write(f'SOUR:FM:DEV {self.setup.span_khz * 1e3 * float(cal.fm_gain):.0f}')
        inst.write(f'SOUR:AM:DEPTH {float(self.setup.am_depth_db):.2f}')
        inst.write('OUTP:STAT ON')

    def hold(self, fm_v, am_v):
        inst = self._require_inst()
        self._write_analog(float(fm_v), float(am_v))
        inst.write('OUTP:STAT ON')

    def start(self, fm_wave, am_wave):
        import numpy as np
        fm_wave = np.asarray(fm_wave, np.float32).reshape(-1)
        am_wave = np.asarray(am_wave, np.float32).reshape(-1)
        if fm_wave.size != am_wave.size:
            raise MxgError('FM and AM waveforms must have the same length')
        rate = float(self.setup.rate_hz)
        try:
            import nidaqmx
            from nidaqmx.constants import AcquisitionType
        except ImportError as exc:
            raise MxgError('nidaqmx required for AM/FM generator mode') from exc
        self.stop()
        task = nidaqmx.Task()
        task.ao_channels.add_ao_voltage_chan(self.setup.ni_ao_fm, min_val=-10.0, max_val=10.0)
        task.ao_channels.add_ao_voltage_chan(self.setup.ni_ao_am, min_val=-10.0, max_val=10.0)
        task.timing.cfg_samp_clk_tim(rate=rate, sample_mode=AcquisitionType.FINITE,
                                     samps_per_chan=int(fm_wave.size))
        data = np.vstack([fm_wave, am_wave])
        task.write(data, auto_start=True)
        self._task = task

    def stop(self):
        if self._task is not None:
            try:
                self._task.stop()
                self._task.close()
            except Exception:
                pass
            self._task = None
        inst = self._inst
        if inst is not None:
            try:
                inst.write('OUTP:STAT OFF')
            except Exception:
                pass

    def _write_analog(self, fm_v, am_v):
        try:
            import nidaqmx
        except ImportError as exc:
            raise MxgError('nidaqmx required for AM/FM generator mode') from exc
        with nidaqmx.Task() as task:
            task.ao_channels.add_ao_voltage_chan(self.setup.ni_ao_fm)
            task.ao_channels.add_ao_voltage_chan(self.setup.ni_ao_am)
            task.write([fm_v, am_v], auto_start=True)
            time.sleep(0.01)

    def _require_inst(self):
        if self._inst is None:
            raise MxgError('MXG not connected')
        return self._inst