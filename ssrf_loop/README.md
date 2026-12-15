# ssrf_loop

Clocked closed-loop for ss-RF: material simulation (or LabVIEW NMR input), polarization inference, RF profile inference, and optional generator output.

## Run

From the repo root:

```bash
python3 run_loop.py
python3 run_loop.py --check
```

Weights live in `models/` (`lstm.pth` for P/Q, `rf.pt` for the power profile). Override paths with `--polarization` / `--rf-profile`.

## Modes

| Mode | What runs |
|------|-----------|
| **Simulation** (default) | Lineshape model, clocked RF/NMR delays, simulated sweeps |
| **Instrument loop** | TCP NMR listener (port 5100 by default); user sends inferred program to generator |

Enable **Instrument loop** in the GUI. Use the **NMR** tab for the LabVIEW socket; use the **Generator** tab to choose output mode and send the current inferred program.

## Layout

| Module | Role |
|--------|------|
| `engine.py` | `LoopEngine`: clock, sim, inference, send |
| `polarization.py` | Bi-LSTM: spectrum + playback step → P, Q |
| `rf_profile.py` | Actor: spectrum → per-bin powers + duration |
| `generator.py` | SCPI **list mode** or **AM/FM** via `mxg_hardware/` |
| `nmr.py` | TCP server for one spectrum per line from LabVIEW |
| `clock.py` | Discrete loop clock and RF/NMR delay queues |
| `sim.py` | Material playback (ss-RF burn, coast, AFP hook) |
| `gui/` | Qt window and worker thread |
| `mxg_hardware/` | MXG + NI card AM/FM path ([README](mxg_hardware/README.md)) |
| `run_power_profile.py` | Standalone CLI for CSV → MXG AM/FM (no GUI) |

## LabVIEW NMR

With instrument loop on, connect to `host:NMR_PORT` and send one spectrum per line (comma/tab/space separated intensities, length = model bins, newline terminated). The loop infers on each new line and waits for the next.

## Generator output

On the **Generator** tab (instrument mode only):

1. **SCPI list mode** — `host:5025` (or VISA-style address): uploads `SOUR:LIST:FREQ/POW/DWEL` from the inferred program.
2. **AM/FM modulation (MXG + NI)** — VISA address for the MXG; NI `ao0`/`ao1` drive FM/AM per `run_power_profile.py`. Requires `pyvisa` and `nidaqmx`. Timing: RF on time, bin dwell µs, step µs. Edit `mxg_hardware/rf_calibration_defaults.json` for centre frequency, span, and limits.

## Tests

`python3 run_loop.py --check` runs clock unit checks and a headless GUI/integration pass (including a localhost NMR socket smoke test).