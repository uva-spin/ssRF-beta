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

A second window (**live signal**) shows the true material lineshape and monitor-bin intensities on every physics integration step. That path is independent of the clocked RF/NMR loop (which only snapshots inference and noisy NMR on cycle boundaries).

## Layout

| Module | Role |
|--------|------|
| `engine.py` | `LoopEngine`: clock, sim, inference, send |
| `polarization.py` | Bi-LSTM: spectrum → P, Q (optional step channel if checkpoint includes it) |
| `rf_profile.py` | Actor: spectrum → per-bin powers + duration; RF power cut on apply |
| `generator.py` | SCPI **list mode** or **AM/FM** via `mxg_hardware/` |
| `nmr.py` | TCP server for one spectrum per line from LabVIEW |
| `clock.py` | Discrete loop clock and RF/NMR delay queues |
| `sim.py` | Material playback (ss-RF burn, coast, AFP hook) |
| `gui/` | Qt control window, live signal window, and worker thread |
| `mxg_hardware/` | MXG + NI card AM/FM path ([README](mxg_hardware/README.md)) |
| `run_power_profile.py` | Standalone CLI for CSV → MXG AM/FM (no GUI) |

## LabVIEW NMR

With instrument loop on, connect to `host:NMR_PORT` and send one spectrum per line (comma/tab/space separated intensities, length = model bins, newline terminated). The loop infers on each new line and waits for the next.

## RF power cut (apply time)

Most inferred bins are near zero. Before RF is **applied** (sim ss-RF burn or generator send), bins with power ≤ `RF_BIN_POWER_CUT_REL × u_max` are dropped (`constants.py`, default **1%** of the Actor’s `u_max`).

- **GUI plot** — full Actor output (all bins).
- **Simulation** — sub-threshold bins are zeroed, then `synchronized_program` skips non-positive bins as usual.
- **Generator** — sub-threshold bins are **removed** from the list or AM/FM waveform so SCPI list length and card playback time shrink with the active bins only.

Helpers: `zero_weak_rf_bins`, `trim_rf_program` in `rf_profile.py`. Tune `RF_BIN_POWER_CUT_REL` in `constants.py`.

## Generator output

On the **Generator** tab (instrument mode only):

1. **SCPI list mode** — default `10.0.0.8:5025` (or edit address / VISA-style string): uploads `SOUR:LIST:FREQ/POW/DWEL` from the inferred program after the power cut.
2. **AM/FM modulation (MXG + NI)** — VISA address for the MXG; NI `ao0`/`ao1` drive FM/AM per `run_power_profile.py`. Requires `pyvisa` and `nidaqmx`. Timing: RF on time, bin dwell µs, step µs. Edit `mxg_hardware/rf_calibration_defaults.json` for centre frequency, span, and limits.

## Tests

`python3 run_loop.py --check` runs clock unit checks and a headless GUI/integration pass (including a localhost NMR socket smoke test).