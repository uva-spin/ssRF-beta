"""Start / stop MXG AM+FM profile playback (logic from run_power_profile.py)."""
from __future__ import annotations

import threading
import time

from ssrf_loop.mxg_hardware.mxg_driver import MxgDriver, MxgError
from ssrf_loop.mxg_hardware.mxg_profile import BinTiming, build_waveforms, profile_to_drive, program_arrays_to_profile
from ssrf_loop.mxg_hardware.rf_calibration import load_calibration


class MxgPlaybackError(RuntimeError):
    pass


_lock = threading.Lock()
_stop = threading.Event()
_thread: threading.Thread | None = None
_last_error = ''


def stop_playback():
    global _thread
    _stop.set()
    thread = _thread
    if thread is not None and thread.is_alive():
        thread.join(5.0)
    _stop.clear()
    with _lock:
        _thread = None


def play_power_profile(
    freq,
    powers,
    u_max,
    seconds,
    *,
    bin_us=51.0,
    step_us=15.0,
    mxg_address=None,
    async_run=True,
):
    """Drive inferred program on MXG via NI FM/AM. Returns a short status label."""
    setup, cal = load_calibration()
    if mxg_address:
        setup.mxg_address = str(mxg_address)
    timing = BinTiming(bin_us=float(bin_us), step_us=float(step_us))
    rows = program_arrays_to_profile(freq, powers, u_max, setup)
    drive = profile_to_drive(rows, timing, setup, cal)
    fm_wave, am_wave = build_waveforms(drive, cal, setup)

    label = (
        f'AM/FM {len(drive.bins)} bins, {float(seconds):g} s @ '
        f'{setup.center_mhz:g} MHz (±{setup.span_khz:g} kHz)')

    def _run():
        global _last_error
        try:
            with MxgDriver(setup) as mxg:
                mxg.configure_mxg(drive.cw_dbm, cal, fm_on=True, am_on=True)
                start_write_time = time.monotonic()
                mxg.start(fm_wave, am_wave)
                end_write_time = time.monotonic()
                print(f"Write time: {end_write_time - start_write_time:.3f} seconds")
                end = time.monotonic() + float(seconds)
                while time.monotonic() < end and not _stop.is_set():
                    time.sleep(0.05)
        except MxgError as exc:
            _last_error = str(exc)
        finally:
            global _thread
            with _lock:
                _thread = None

    stop_playback()
    if async_run:
        thread = threading.Thread(target=_run, name='mxg-playback', daemon=True)
        with _lock:
            global _thread
            _thread = thread
        _last_error = ''
        thread.start()
        return label
    _run()
    if _last_error:
        raise MxgPlaybackError(_last_error)
    return label