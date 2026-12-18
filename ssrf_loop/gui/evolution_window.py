"""Live lineshape evolution outside the clocked RF/NMR loop."""
from __future__ import annotations

import numpy as np

from ssrf_loop.gui.qt_bind import bind_qt

QtCore, QtGui, QtWidgets, _Signal = bind_qt()


class SignalEvolutionWindow(QtWidgets.QMainWindow):
    """True simulation-state spectrum and monitor traces, updated on physics steps."""

    def __init__(self, submit_cmd):
        super().__init__()
        self.setWindowTitle('ssRF loop — live signal')
        self._submit = submit_cmd
        self._setting_monitor = False
        from matplotlib.backends.backend_qtagg import FigureCanvasQTAgg as FigureCanvas
        from matplotlib.figure import Figure
        self._build(FigureCanvas, Figure)
        self.resize(720, 640)

    def _build(self, FigureCanvas, Figure):
        root = QtWidgets.QWidget()
        root.setObjectName('root')
        self.setCentralWidget(root)
        outer = QtWidgets.QVBoxLayout(root)
        outer.setContentsMargins(16, 16, 16, 16)
        outer.setSpacing(10)

        bar = QtWidgets.QHBoxLayout()
        bar.setSpacing(8)
        bar.addWidget(QtWidgets.QLabel('Monitor R'))
        self.monitor_r = QtWidgets.QDoubleSpinBox()
        self.monitor_r.setDecimals(4)
        self.monitor_r.setRange(-50.0, 50.0)
        self.monitor_r.setSingleStep(0.01)
        self.monitor_r.valueChanged.connect(self._on_monitor_r)
        bar.addWidget(self.monitor_r)
        restart = QtWidgets.QPushButton('Clear trace')
        restart.setToolTip('Clear monitor time series (physics keeps running)')
        restart.clicked.connect(lambda: self._submit(('live_trace_reset', None)))
        bar.addWidget(restart)
        bar.addStretch(1)
        self.hint = QtWidgets.QLabel('')
        self.hint.setObjectName('muted')
        self.hint.setWordWrap(True)
        bar.addWidget(self.hint, 1)
        outer.addLayout(bar)

        fig = Figure(layout='constrained')
        fig.patch.set_facecolor('#14171C')
        gs = fig.add_gridspec(2, 1, height_ratios=(1.1, 1.0))
        self.ax_spec = fig.add_subplot(gs[0, 0])
        self.ax_trace = fig.add_subplot(gs[1, 0], sharex=None)
        for ax, title, xlabel, ylabel in (
            (self.ax_spec, 'Lineshape (model state)', 'R', 'intensity'),
            (self.ax_trace, 'Monitor intensities', 'simulation time (s)', 'intensity'),
        ):
            ax.set_facecolor('#1C2028')
            ax.set_title(title, color='#E6E9EF', fontsize=13)
            ax.set_xlabel(xlabel, color='#949DB0', fontsize=12)
            ax.set_ylabel(ylabel, color='#949DB0', fontsize=12)
            ax.tick_params(colors='#949DB0', labelsize=11)
            ax.grid(True, color='#2C323E', lw=0.6)
            for spine in ax.spines.values():
                spine.set_color('#2C323E')
        self.spec_line, = self.ax_spec.plot([], [], color='#7EC8A8', lw=1.25)
        self.monitor_line = self.ax_spec.axvline(0.0, color='#E5A93C', ls='--', lw=0.9, alpha=0.85)
        self.mirror_line = self.ax_spec.axvline(0.0, color='#E5A93C', ls=':', lw=0.8, alpha=0.6)
        self.ip_line, = self.ax_trace.plot([], [], color='#4C8DFF', lw=1.5, label='I+ at R')
        self.im_line, = self.ax_trace.plot([], [], color='#E5A93C', lw=1.5, label='I− at R')
        legend = self.ax_trace.legend(frameon=True, loc='best', fontsize=10)
        legend.get_frame().set_facecolor('#1C2028')
        legend.get_frame().set_edgecolor('#2C323E')
        for text in legend.get_texts():
            text.set_color('#E6E9EF')
        canvas = FigureCanvas(fig)
        expand = QtWidgets.QSizePolicy.Policy.Expanding
        canvas.setSizePolicy(expand, expand)
        outer.addWidget(canvas, 1)
        self._canvas = canvas

    def _on_monitor_r(self, value):
        if self._setting_monitor:
            return
        self._submit(('monitor_r', float(value)))

    def apply(self, snap):
        if snap.get('fatal'):
            self.hint.setText(str(snap['fatal']))
            return
        live = bool(snap.get('instrument'))
        self.hint.setText(
            'Instrument mode: no continuous physics — clock window shows NMR snapshots.'
            if live else
            'Updates on every physics integration step, independent of the loop clock.'
        )
        r = float(snap.get('monitor_r', 0.0))
        if abs(self.monitor_r.value() - r) > 1e-9:
            self._setting_monitor = True
            self.monitor_r.setValue(r)
            self._setting_monitor = False
        self.monitor_line.set_xdata([r, r])
        self.mirror_line.set_xdata([-r, -r])

        freq = snap.get('live_freq')
        y = snap.get('live_y')
        if freq is None or y is None or live:
            self.spec_line.set_data([], [])
        else:
            self.spec_line.set_data(freq, y)
            self.ax_spec.relim()
            self.ax_spec.autoscale_view()

        t = snap.get('live_trace_t') or []
        ip = snap.get('live_trace_ip') or []
        im = snap.get('live_trace_im') or []
        if not t or live:
            self.ip_line.set_data([], [])
            self.im_line.set_data([], [])
        else:
            self.ip_line.set_data(t, ip)
            self.im_line.set_data(t, im)
            t0, t1 = t[0], t[-1]
            self.ax_trace.set_xlim(t0, t0 + max(t1 - t0, 0.5))
            finite = [v for v in ip + im if np.isfinite(v)]
            if finite:
                lo, hi = min(finite), max(finite)
                pad = max(1e-8, 0.12 * max(hi - lo, 1e-12))
                self.ax_trace.set_ylim(lo - pad, hi + pad)
        sim_t = t[-1] if t else snap.get('nmr_t')
        title_t = f't = {sim_t:.3f} s' if sim_t is not None else '—'
        self.ax_spec.set_title(
            f'Lineshape (model state)  ·  {title_t}  ·  R = {r:+.4f}',
            color='#E6E9EF', fontsize=13,
        )
        self._canvas.draw_idle()