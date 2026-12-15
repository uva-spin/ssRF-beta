import threading
import time

from ssrf_loop.engine import LoopEngine
from ssrf_loop.gui.qt_bind import bind_qt

QtCore, _QtGui, _QtWidgets, Signal = bind_qt()


class LoopWorker(QtCore.QObject):
    """Clock, inference, and SCPI. One posted signal; the latest snapshot wins."""

    ready = Signal()

    def __init__(self, engine, boot):
        super().__init__()
        self.engine = engine
        self._boot = boot
        self._lock = threading.Lock()
        self._cmds = []
        self._snap = None
        self._posted = False

    def submit(self, cmd):
        with self._lock:
            self._cmds.append(cmd)

    def take(self):
        with self._lock:
            snap = self._snap
            self._posted = False
        return snap

    def run(self):
        try:
            if self.engine is None:
                self.engine = LoopEngine(*self._boot)
        except Exception as exc:
            with self._lock:
                self._snap = {'fatal': str(exc)}
                self._posted = True
            self.ready.emit()
            return
        self._timer = QtCore.QTimer(self)
        self._timer.setInterval(40)
        self._timer.timeout.connect(self._tick)
        self._timer.start()
        self._tick()

    def _tick(self):
        with self._lock:
            cmds = self._cmds
            self._cmds = []
        skip = False
        sends = 0
        try:
            for name, payload in cmds:
                if name == 'send':
                    sends += 1
                    continue
                self.engine.command(name, payload)
                if name in ('reset', 'mode') or (
                    name == 'cfg' and isinstance(payload, dict) and payload.get('reset')
                ):
                    skip = True
            if not skip:
                self.engine.tick()
            for _ in range(sends):
                self.engine.send()
        except Exception as exc:
            self.engine.cfg.paused = True
            self.engine.paused_at = time.monotonic()
            self.engine.err = str(exc)
        snap = self.engine.snapshot()
        with self._lock:
            self._snap = snap
            post = not self._posted
            self._posted = True
        if post:
            self.ready.emit()