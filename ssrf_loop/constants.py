from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
LSTM_WEIGHTS = ROOT.parent / 'Spin-1-Manipulation/ml/results/lstm/lstm_v15/lstm_best.pth'
ACTOR_WEIGHTS = ROOT / 'results/rf_profile_rl_batch_32_v3/actor.pt'
STEP_DT = 0.015  # playback_dt on the run_v2 frames this LSTM was trained on
TRACE = 2000
NMR_PORT = 5100