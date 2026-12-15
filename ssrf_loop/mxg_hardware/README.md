# mxg_hardware

Hardware path for putting a **power profile** on an Agilent/Keysight MXG using **external FM and AM** (NI analog outputs), matching the workflow in `../run_power_profile.py`.

This is separate from **SCPI list mode** in `../generator.py`, which programs the generator over Ethernet with a frequency/power/dwell list.

## Signal path

- **NI `ao0`** → MXG rear **FM** input (sweeps frequency across bins)
- **NI `ao1`** → MXG rear **AM** input (exponential AM for per-bin level)
- **MXG** RF out at a safe CW level; FM deviation and AM depth set in software

Calibration defaults sit in `rf_calibration_defaults.json` (centre MHz, span kHz, sample rate, max dBm, volt limits, optional `fm_offset_json`).

## Modules

| File | Role |
|------|------|
| `rf_calibration.py` | `Setup` + `Calibration` dataclasses, `load_calibration()` |
| `mxg_profile.py` | CSV or inferred arrays → `DrivePlan` → FM/AM sample waveforms |
| `mxg_driver.py` | `MxgDriver`: pyvisa MXG setup, nidaqmx waveform or hold |
| `playback.py` | `play_power_profile()` / `stop_playback()` for the GUI worker |

## Standalone CLI

From repo root:

```bash
python3 ssrf_loop/run_power_profile.py ssrf_loop/profile_example.csv --plan
python3 ssrf_loop/run_power_profile.py ssrf_loop/profile_example.csv --bin-us 51 --seconds 30
```

`--plan` prints the bin table only (no hardware). `--hold FM_V AM_V` holds fixed FM/AM volts for bench checks.

Overrides: `--offset`, `--center`, `--span`, `--address` (MXG VISA resource).

## GUI integration

In `run_loop.py`, enable **Instrument loop** → **Generator** tab → **AM/FM modulation (MXG + NI)**. **Send inferred program** maps the current Actor output (R-axis frequencies → MHz via calibration span, relative powers → dBm) through `profile_to_drive` / `build_waveforms` and starts playback in a background thread for **RF on time** seconds.

Before send, `generator.send_program()` applies the same **power cut** as list mode (`RF_BIN_POWER_CUT_REL` in `../constants.py`): bins at or below 1% of `u_max` are omitted so the FM/AM waveform only steps through bins that carry meaningful power.

Generator address field should be the **MXG VISA resource** (for example `TCPIP0::10.0.0.8::inst0::INSTR`), not `host:5025`.

## Dependencies

- **pyvisa** — MXG SCPI
- **nidaqmx** — NI analog waveform output

Absent drivers raise a clear error at send time; use list mode if you only have raw SCPI Ethernet.

## FM offset

Production runs assume FM offset is checked periodically (see comments in `run_power_profile.py`). Store measured offset in JSON and reference it from `rf_calibration_defaults.json` under `fm_offset_json` when you wire that up.