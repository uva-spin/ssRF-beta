from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent

# Polarization inference (Bi-LSTM P/Q, spectra-only v19), not the RF profile Actor.
LSTM_WEIGHTS = ROOT / 'ssrf_loop/models/lstm.pth'

# RF power profile (spectrum -> per-bin program), not polarization.
RF_PROFILE_WEIGHTS = ROOT / 'ssrf_loop/models/rf.pt'

STEP_DT = 0.015  # playback_dt on the run_v2 frames this LSTM was trained on
TRACE = 2000
# Continuous-time monitor trace (physics wall clock), not clock-cycle P/Q history.
LIVE_TRACE = 4500
NMR_PORT = 5200  # LabVIEW -> ssRF (5100 is fastrf's generator server)

# Constant sim time added once after the last NMR sweep (not per sweep, not random).
NMR_OVERHEAD_S = 0.075

# Generator tab default (TCP list: host:port; MXG: VISA resource for MXG + NI).
DEFAULT_GEN_ADDR = '127.0.0.1:5100'  # fastrf on the same PC (was '10.0.0.8:5025')

# Bins with power <= rel_cut * u_max are omitted on RF apply (list / AM-FM) and zeroed in sim.
RF_BIN_POWER_CUT_REL = 0.1  # testing: send every bin with U > 0 (was 0.01)
