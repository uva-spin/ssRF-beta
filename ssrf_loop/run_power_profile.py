#!/usr/bin/env python3
"""Put a power profile on the MXG's RF output: the NI card sets every bin's frequency (FM) and level (AM).

Settings and calibration come from mxg_hardware/rf_calibration_defaults.json.
"""
import argparse
import sys
import time
from pathlib import Path

_ROOT = Path(__file__).resolve().parent.parent
if str(_ROOT) not in sys.path:
    sys.path.insert(0, str(_ROOT))

from ssrf_loop.mxg_hardware.mxg_driver import MxgDriver, MxgError
from ssrf_loop.mxg_hardware.mxg_profile import (
    BinTiming, DriveError, build_waveforms, print_drive_table, profile_to_drive, read_profile)
from ssrf_loop.mxg_hardware.rf_calibration import load_calibration


def parse_args():
    p = argparse.ArgumentParser(description="Put a power profile on the MXG's RF output (card-driven FM + AM).")
    p.add_argument('profile', nargs='?', help='CSV freq_mhz,power_mw (or power_dbm), optional time_weight')
    p.add_argument('--plan', action='store_true', help='print the bin table only, no hardware')
    p.add_argument('--seconds', type=float, default=30.0, help='how long RF stays on (default 30)')
    t = p.add_argument_group('bin timing')
    t.add_argument('--bin-us', type=float, default=None, help='dwell per bin')
    t.add_argument('--pass-us', type=float, default=None, help='time for one full pass; overrides --bin-us')
    t.add_argument('--step-us', type=float, default=15.0, help='generator step time per bin (default 15)')
    t.add_argument('--reverse', action='store_true')
    t.add_argument('--keep-average', action='store_true')
    m = p.add_argument_group('manual checks')
    m.add_argument('--hold', nargs=2, type=float, metavar=('FM_V', 'AM_V'))
    m.add_argument('--level', type=float, default=-10.0, help='CW level for --hold, dBm')
    m.add_argument('--fm-off', action='store_true')
    m.add_argument('--am-off', action='store_true')
    o = p.add_argument_group('overrides')
    o.add_argument('--offset', type=float, help='FM offset at 0 V, kHz')
    o.add_argument('--center', type=float, help='centre frequency, MHz')
    o.add_argument('--span', type=float, help='FM span, kHz')
    o.add_argument('--address', help='MXG VISA address')
    return p.parse_args()


def apply_overrides(a, setup, cal):
    if a.offset is not None:
        cal.fm_offset_khz = float(a.offset)
        cal.fm_offset_from = '--offset'
    if a.center is not None:
        setup.center_mhz = float(a.center)
    if a.span is not None:
        setup.span_khz = float(a.span)
    if a.address is not None:
        setup.mxg_address = str(a.address)


def main():
    a = parse_args()
    setup, cal = load_calibration()
    apply_overrides(a, setup, cal)

    if a.hold:
        fm_v, am_v = a.hold
        if abs(fm_v) > setup.fm_volts_at_edge or abs(am_v) > setup.am_volts_max:
            raise SystemExit(
                f'--hold volts: FM within +/-{setup.fm_volts_at_edge:g} V, '
                f'AM within +/-{setup.am_volts_max:g} V')
        if a.level > setup.max_dbm:
            raise SystemExit(f'--level is above the {setup.max_dbm:g} dBm limit')
        cw_dbm = a.level
        label = f'hold FM {fm_v:+g} V AM {am_v:+g} V'
    else:
        if not a.profile:
            raise SystemExit('give a profile CSV, or --hold FM_V AM_V')
        timing = BinTiming(
            bin_us=a.bin_us, pass_us=a.pass_us, step_us=a.step_us,
            reverse=a.reverse, keep_average=a.keep_average,
        )
        try:
            drive = profile_to_drive(read_profile(a.profile), timing, setup, cal)
        except DriveError as e:
            raise SystemExit(str(e))
        for note in drive.notes:
            print('note:', note)
        print_drive_table(drive)
        print(f'FM offset {cal.fm_offset_khz:+.2f} kHz ({cal.fm_offset_from})')
        if a.plan:
            return
        fm_wave, am_wave = build_waveforms(drive, cal, setup)
        cw_dbm, label = drive.cw_dbm, a.profile

    try:
        with MxgDriver(setup) as mxg:
            mxg.configure_mxg(cw_dbm, cal, fm_on=not a.fm_off, am_on=not a.am_off)
            try:
                if a.hold:
                    mxg.hold(*a.hold)
                else:
                    mxg.start(fm_wave, am_wave)
                print(f'{label}: RF on for {a.seconds:g} s (Ctrl+C stops early)')
                time.sleep(a.seconds)
            except KeyboardInterrupt:
                print('stopped early')
            finally:
                mxg.stop()
                print('RF off')
    except MxgError as e:
        raise SystemExit(str(e))


if __name__ == '__main__':
    main()