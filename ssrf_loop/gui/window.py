from ssrf_loop.config import Cfg
from ssrf_loop.gui.qt_bind import bind_qt
from ssrf_loop.gui.worker import LoopWorker
from ssrf_loop.status import ms_text, status_text

QtCore, QtGui, QtWidgets, _Signal = bind_qt()


class LoopWindow(QtWidgets.QMainWindow):
    def __init__(
        self, engine, threaded, material=None, polarization_ckpt=None, rf_profile_ckpt=None,
        lstm=None, actor=None,
    ):
        super().__init__()
        self.setWindowTitle('ssRF loop')
        self.engine = engine
        if polarization_ckpt is None:
            polarization_ckpt = lstm
        if rf_profile_ckpt is None:
            rf_profile_ckpt = actor
        self._boot = (material, polarization_ckpt, rf_profile_ckpt)
        self.worker = None
        self.thread = None
        self._pending = None
        self._paused = False if engine is None else bool(engine.cfg.paused)
        self._p0_ready = False
        self._p0_touched = False
        self._setting_p0 = False
        self._fields = {
            'gen_addr': '' if engine is None else engine.cfg.gen_addr,
        }
        from matplotlib.backends.backend_qtagg import FigureCanvasQTAgg as FigureCanvas
        from matplotlib.figure import Figure
        self._build(QtCore, QtGui, QtWidgets, FigureCanvas, Figure)
        if threaded:
            self._start_thread()
        else:
            self.apply(engine.snapshot())

    def _build(self, QtCore, QtGui, widgets, FigureCanvas, Figure):
        root = widgets.QWidget()
        root.setObjectName('root')
        self.setCentralWidget(root)
        outer = widgets.QVBoxLayout(root)
        outer.setContentsMargins(16, 16, 16, 16)
        outer.setSpacing(12)

        self.status = widgets.QLabel('—')
        self.status.setObjectName('status')
        self.status.setWordWrap(False)
        self.status.setTextInteractionFlags(
            QtCore.Qt.TextInteractionFlag.TextSelectableByMouse)
        font = QtGui.QFont('DejaVu Sans Mono')
        font.setStyleHint(QtGui.QFont.StyleHint.Monospace)
        font.setFixedPitch(True)
        self.status.setFont(font)
        self.note = widgets.QLabel('—')
        self.note.setObjectName('muted')
        self.note.setWordWrap(True)
        outer.addWidget(self.status)
        outer.addWidget(self.note)

        controls = widgets.QWidget()
        controls.setObjectName('root')
        col = widgets.QVBoxLayout(controls)
        col.setContentsMargins(0, 0, 0, 0)
        col.setSpacing(12)

        run_box, run_lay = self._group(widgets, 'Run / Hold / Reset')
        row = widgets.QHBoxLayout()
        row.setSpacing(8)
        self.hold_btn = widgets.QPushButton('Hold')
        self.reset_btn = widgets.QPushButton('Reset')
        self.hold_btn.clicked.connect(self._on_hold)
        self.reset_btn.clicked.connect(self._on_reset)
        row.addWidget(self.hold_btn)
        row.addWidget(self.reset_btn)
        row.addStretch(1)
        run_lay.addRow(row)
        self.p0 = self._spin(widgets, 0.0, -0.99, 0.99, 0.01, 3)
        run_lay.addRow('initial P', self.p0)
        col.addWidget(run_box)

        delay_box, delay_lay = self._group(widgets, 'Delays & Clock')
        cfg = Cfg() if self.engine is None else self.engine.cfg
        self.period = self._spin(widgets, cfg.period, 0.05, 30, 0.05, 2)
        self.rf_delay = self._spin(widgets, cfg.rf_delay, 0, 120, 0.1, 2)
        self.sweeps = widgets.QSpinBox()
        self.sweeps.setRange(1, 10000)
        self.sweeps.setValue(int(cfg.sweeps))
        self.sweep_delay = self._spin(widgets, cfg.sweep_delay, 0.001, 30, 0.005, 3)
        self.sim_step = self._spin(widgets, cfg.sim_step, 0.0, 30, 0.1, 2)
        delay_lay.addRow('clock s', self.period)
        delay_lay.addRow('send to generator s', self.rf_delay)
        delay_lay.addRow('sweeps', self.sweeps)
        delay_lay.addRow('sweep delay s', self.sweep_delay)
        delay_lay.addRow('sim s / s', self.sim_step)
        col.addWidget(delay_box)

        rf_box, rf_lay = self._group(widgets, 'ss-RF / AFP')
        self.ssrf = widgets.QCheckBox('ss-RF')
        self.ssrf.setChecked(bool(cfg.ssrf))
        self.afp = widgets.QCheckBox('AFP')
        self.afp.setChecked(bool(cfg.afp))
        self.dnp = widgets.QCheckBox('DNP')
        self.dnp.setChecked(bool(cfg.dnp))
        for box in (self.ssrf, self.afp, self.dnp):
            rf_lay.addRow(box)
        col.addWidget(rf_box)

        nmr_box, nmr_lay = self._group(widgets, 'NMR source')
        self.mode = widgets.QCheckBox('Instrument loop')
        self.mode.setChecked(bool(cfg.instrument))
        self.nmr_noise = self._spin(widgets, cfg.nmr_noise, 0.0, 1.0, 0.0001, 4)
        self.nmr_port = widgets.QSpinBox()
        self.nmr_port.setRange(1, 65535)
        self.nmr_port.setValue(int(cfg.nmr_port))
        self.nmr_port.setToolTip(
            'LabVIEW connects to this TCP port and sends one spectrum per line')
        self.addr_note = widgets.QLabel(self._fields['gen_addr'] or '—')
        self.addr_note.setObjectName('muted')
        self.addr_note.setWordWrap(True)
        edit_addr = widgets.QPushButton('Edit generator...')
        self.send_btn = widgets.QPushButton('Send program')
        edit_addr.clicked.connect(lambda: self._edit_field(
            'gen_addr', 'RF generator', 'host or host:5025', self.addr_note))
        self.send_btn.clicked.connect(lambda: self._submit(('send', None)))
        nmr_lay.addRow(self.mode)
        nmr_lay.addRow('NMR noise σ', self.nmr_noise)
        nmr_lay.addRow('NMR port', self.nmr_port)
        nmr_lay.addRow(edit_addr)
        nmr_lay.addRow(self.addr_note)
        nmr_lay.addRow(self.send_btn)
        col.addWidget(nmr_box)
        col.addStretch(1)

        self._sim_controls = (
            self.period, self.rf_delay, self.sweeps, self.sweep_delay, self.sim_step,
            self.ssrf, self.afp, self.dnp, self.nmr_noise,
        )
        self._live_controls = (self.nmr_port, edit_addr, self.send_btn)

        scroll = widgets.QScrollArea()
        scroll.setWidgetResizable(True)
        scroll.setFrameShape(widgets.QFrame.Shape.NoFrame)
        scroll.setWidget(controls)

        plots = widgets.QWidget()
        plots.setObjectName('root')
        grid = widgets.QGridLayout(plots)
        grid.setContentsMargins(0, 0, 0, 0)
        grid.setSpacing(12)
        self.ax_s, nmr_canvas = self._plot(FigureCanvas, Figure, 'NMR readout', 'R', 'intensity')
        self.ax_u, pulse_canvas = self._plot(FigureCanvas, Figure, 'Pulse program', 'R', 'U')
        self.ax_q, pq_canvas = self._plot(FigureCanvas, Figure, 'P and Q', 'simulation time (s)', 'percent')
        self.spec_line, = self.ax_s.plot([], [], color='#4C8DFF', lw=1.2)
        self.prog_line, = self.ax_u.plot([], [], color='#E5A93C', lw=1.2, drawstyle='steps-mid')
        self.p_line, = self.ax_q.plot([], [], color='#4C8DFF', lw=1.6, label='model P')
        self.q_line, = self.ax_q.plot([], [], color='#E5A93C', lw=1.6, label='model Q')
        legend = self.ax_q.legend(frameon=True, loc='best', fontsize=11)
        legend.get_frame().set_facecolor('#1C2028')
        legend.get_frame().set_edgecolor('#2C323E')
        for text in legend.get_texts():
            text.set_color('#E6E9EF')
        grid.addWidget(nmr_canvas, 0, 0)
        grid.addWidget(pulse_canvas, 0, 1)
        grid.addWidget(pq_canvas, 1, 0, 1, 2)
        grid.setRowStretch(1, 1)
        grid.setColumnStretch(0, 1)
        grid.setColumnStretch(1, 1)

        split = widgets.QSplitter(QtCore.Qt.Orientation.Horizontal)
        split.addWidget(scroll)
        split.addWidget(plots)
        split.setStretchFactor(0, 0)
        split.setStretchFactor(1, 1)
        outer.addWidget(split, 1)

        if self.engine is not None:
            self._setting_p0 = True
            self.p0.setValue(float(self.engine.model.params.p0))
            self._setting_p0 = False
            self._p0_ready = True
        self.p0.valueChanged.connect(self._on_p0)
        for widget in (
            self.period, self.rf_delay, self.sweep_delay, self.sim_step, self.nmr_noise,
        ):
            widget.valueChanged.connect(self._push)
        self.sweeps.valueChanged.connect(self._push)
        self.nmr_port.valueChanged.connect(self._push)
        for widget in (self.ssrf, self.afp, self.dnp):
            widget.toggled.connect(self._push)
        self.mode.toggled.connect(self._on_mode)
        self._sync_enabled()
        self.resize(1180, 900)

    def _group(self, widgets, title):
        box = widgets.QGroupBox(title)
        lay = widgets.QFormLayout(box)
        lay.setSpacing(8)
        lay.setContentsMargins(12, 16, 12, 12)
        return box, lay

    def _spin(self, widgets, value, lo, hi, step, decimals):
        box = widgets.QDoubleSpinBox()
        box.setRange(lo, hi)
        box.setDecimals(decimals)
        box.setSingleStep(step)
        box.setValue(value)
        return box

    def _plot(self, FigureCanvas, Figure, title, xlabel, ylabel):
        fig = Figure(layout='constrained')
        fig.patch.set_facecolor('#14171C')
        ax = fig.add_subplot(111)
        ax.set_facecolor('#1C2028')
        ax.set_title(title, color='#E6E9EF', fontsize=13)
        ax.set_xlabel(xlabel, color='#949DB0', fontsize=12)
        ax.set_ylabel(ylabel, color='#949DB0', fontsize=12)
        ax.tick_params(colors='#949DB0', labelsize=11)
        ax.grid(True, color='#2C323E', lw=0.6)
        for spine in ax.spines.values():
            spine.set_color('#2C323E')
        canvas = FigureCanvas(fig)
        expand = QtWidgets.QSizePolicy.Policy.Expanding
        canvas.setSizePolicy(expand, expand)
        return ax, canvas

    def _start_thread(self):
        self.thread = QtCore.QThread(self)
        self.worker = LoopWorker(self.engine, self._boot)
        self.worker.moveToThread(self.thread)
        self.thread.started.connect(self.worker.run)
        self.worker.ready.connect(self._on_ready, QtCore.Qt.ConnectionType.QueuedConnection)
        self.worker.submit(('cfg', self._collect()))
        self.flush = QtCore.QTimer(self)
        self.flush.setInterval(50)
        self.flush.timeout.connect(self._flush)
        self.flush.start()
        self.thread.start()

    def _collect(self):
        cfg = {
            'period': float(self.period.value()),
            'rf_delay': float(self.rf_delay.value()),
            'sweeps': int(self.sweeps.value()),
            'sweep_delay': float(self.sweep_delay.value()),
            'sim_step': float(self.sim_step.value()),
            'nmr_noise': float(self.nmr_noise.value()),
            'ssrf': self.ssrf.isChecked(),
            'afp': self.afp.isChecked(),
            'dnp': self.dnp.isChecked(),
            'instrument': self.mode.isChecked(),
            'nmr_port': int(self.nmr_port.value()),
            'gen_addr': self._fields['gen_addr'],
        }
        if self._p0_ready:
            cfg['p0'] = float(self.p0.value())
        return cfg

    def _submit(self, cmd):
        if self.worker is not None:
            self.worker.submit(cmd)
        else:
            self.engine.command(*cmd)
            self.apply(self.engine.snapshot())

    def _push(self, *_args):
        self._submit(('cfg', self._collect()))

    def _on_p0(self, value):
        if self._setting_p0:
            return
        self._p0_touched = True
        self._p0_ready = True
        cfg = self._collect()
        cfg['p0'] = float(value)
        cfg['reset'] = True
        self._submit(('cfg', cfg))

    def _on_reset(self):
        cfg = self._collect()
        cfg['reset'] = True
        self._submit(('cfg', cfg))

    def _on_hold(self):
        self._paused = not self._paused
        self._submit(('run' if not self._paused else 'hold', None))
        self.hold_btn.setText('Run' if self._paused else 'Hold')
        self._sync_enabled()

    def _on_mode(self, live):
        self._submit(('mode', bool(live)))
        self._sync_enabled()

    def _edit_field(self, key, title, label, note):
        text, ok = QtWidgets.QInputDialog.getText(
            self, title, label, QtWidgets.QLineEdit.EchoMode.Normal, self._fields[key])
        if not ok:
            return
        self._fields[key] = text.strip()
        note.setText(self._fields[key] or '—')
        note.setToolTip(self._fields[key])
        self._submit(('cfg', self._collect()))

    def _on_ready(self):
        snap = self.worker.take()
        if snap is not None:
            self._pending = snap

    def _flush(self):
        if self._pending is None:
            return
        snap = self._pending
        self._pending = None
        self.apply(snap)

    def _sync_enabled(self):
        live = self.mode.isChecked()
        running = not self._paused
        for widget in self._sim_controls:
            widget.setEnabled(not live)
        for widget in self._live_controls:
            widget.setEnabled(live)
        self.p0.setEnabled(not running)
        self.mode.setEnabled(not running)

    def _note(self, snap):
        if snap['err']:
            return snap['err'], True
        if snap['instrument']:
            listen = snap.get('nmr_listen') or 'NMR socket'
            tail = snap['sent'] or 'list mode, not sent'
            return f'{listen}   {tail}', False
        return snap['burn'], False

    def apply(self, snap):
        if snap.get('fatal'):
            self.note.setText(snap['fatal'])
            self.note.setObjectName('warn')
            self.note.style().unpolish(self.note)
            self.note.style().polish(self.note)
            return
        self._paused = bool(snap['paused'])
        self.hold_btn.setText('Run' if self._paused else 'Hold')
        if not self._p0_ready and not self._p0_touched:
            self._setting_p0 = True
            self.p0.setValue(float(snap['p0']))
            self._setting_p0 = False
            self._p0_ready = True
        if bool(snap['instrument']) != self.mode.isChecked():
            self.mode.blockSignals(True)
            self.mode.setChecked(bool(snap['instrument']))
            self.mode.blockSignals(False)
        self.status.setText(status_text(snap))
        text, warn = self._note(snap)
        self.note.setText(text)
        name = 'warn' if warn else 'muted'
        if self.note.objectName() != name:
            self.note.setObjectName(name)
            self.note.style().unpolish(self.note)
            self.note.style().polish(self.note)
        self._draw(snap)
        self._sync_enabled()

    def _draw(self, snap):
        if snap['nmr_y'] is None:
            self.spec_line.set_data([], [])
            self.ax_s.set_title('NMR readout', color='#E6E9EF', fontsize=13)
        else:
            self.spec_line.set_data(snap['nmr_freq'], snap['nmr_y'])
            self.ax_s.set_title(
                f"NMR average  σ {snap['nmr_noise']:.4g}    t = {snap['nmr_t']:.2f} s",
                color='#E6E9EF', fontsize=13,
            )
            self.ax_s.relim()
            self.ax_s.autoscale_view()
        if snap['prog_y'] is not None:
            self.prog_line.set_data(snap['prog_freq'], snap['prog_y'])
            self.ax_u.set_title(
                f"program infer {ms_text(snap['pulse_dt']).strip()}    T = {snap['prog_duration']:.2f} s",
                color='#E6E9EF', fontsize=13,
            )
            self.ax_u.relim()
            self.ax_u.autoscale_view()
        self.ax_q.set_title(
            f"P and Q  ·  {snap['pq_input']}  ·  P/Q infer {ms_text(snap['pq_dt']).strip()}",
            color='#E6E9EF', fontsize=13,
        )
        if snap['pq_t']:
            t = snap['pq_t']
            yp = [100.0 * v for v in snap['pq_p']]
            yq = [100.0 * v for v in snap['pq_q']]
            self.p_line.set_data(t, yp)
            self.q_line.set_data(t, yq)
            self.ax_q.set_xlim(t[0], t[0] + max(t[-1] - t[0], 1.0))
            lo, hi = min(yp + yq), max(yp + yq)
            pad = max(1.0, 0.12 * (hi - lo if hi > lo else 1.0))
            self.ax_q.set_ylim(lo - pad, hi + pad)
        else:
            self.p_line.set_data([], [])
            self.q_line.set_data([], [])
        self.ax_s.figure.canvas.draw_idle()
        self.ax_u.figure.canvas.draw_idle()
        self.ax_q.figure.canvas.draw_idle()

    def closeEvent(self, event):
        engine = self.engine if self.worker is None else self.worker.engine
        if engine is not None:
            engine.nmr.stop()
        if self.thread is not None and self.thread.isRunning():
            self.thread.quit()
            self.thread.wait(1500)
        super().closeEvent(event)
