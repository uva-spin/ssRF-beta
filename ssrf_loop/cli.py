import argparse
import sys
from pathlib import Path

_ROOT = Path(__file__).resolve().parent.parent
if str(_ROOT) not in sys.path:
    sys.path.insert(0, str(_ROOT))

from ssrf_realtime.presets import DEFAULT

from ssrf_loop.check import run_gui_check
from ssrf_loop.clock import check_clock
from ssrf_loop.rf_profile import check_rf_profile_utils
from ssrf_loop.constants import LSTM_WEIGHTS, RF_PROFILE_WEIGHTS
from ssrf_loop.gui.qss import APP_QSS
from ssrf_loop.gui.qt_bind import bind_qt
from ssrf_loop.gui.window import LoopWindow

_DOC = """Clocked lineshape loop: sim, P/Q model, pulse model, RF delay, NMR delay.

    python3 run_loop.py
    python3 run_loop.py --check

The lineshape is the existing material model. The RF generator and the NMR
readout are delay boxes: no electronics are simulated. Both delays are rounded
up to the clock. ss-RF plays the program that clears the RF delay. AFP, when
checked, runs once on that same release.

Instrument mode listens on TCP port 5100. LabVIEW connects and sends one
spectrum per line (comma, tab, or space separated intensities, same length
as the model). The listen thread blocks until the next line. Inference runs
only when a new spectrum arrives, then the thread waits again.

The window only paints worker snapshots. Inference, the NMR listen socket,
and the generator socket run on the worker, not on the GUI thread.
"""


def main(argv=None):
    ap = argparse.ArgumentParser(description=_DOC, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument('--check', action='store_true')
    ap.add_argument('--material', default=DEFAULT)
    ap.add_argument(
        '--polarization', '--lstm', type=Path, default=LSTM_WEIGHTS,
        dest='polarization', help='Polarization LSTM checkpoint (spectrum [+ step] -> P, Q)',
    )
    ap.add_argument(
        '--rf-profile', '--actor', type=Path, default=RF_PROFILE_WEIGHTS,
        dest='rf_profile', help='RF profile Actor checkpoint (spectrum -> power program)',
    )
    args = ap.parse_args(argv)
    if args.check:
        check_clock()
        check_rf_profile_utils()
        print('clock ok')
    _QtCore, _QtGui, QtWidgets, _Signal = bind_qt()

    app = QtWidgets.QApplication.instance() or QtWidgets.QApplication([] if args.check else sys.argv)
    app.setStyleSheet(APP_QSS)
    if args.check:
        run_gui_check(args, QtWidgets)
        assert app.styleSheet() == APP_QSS
        print('loop ok')
        return 0
    win = LoopWindow(
        None, True, args.material, args.polarization, args.rf_profile)
    win.show()
    return app.exec()