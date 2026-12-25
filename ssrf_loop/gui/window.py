from ssrf_loop.config import Cfg
from ssrf_loop.constants import DEFAULT_GEN_ADDR
from ssrf_loop.generator import GEN_MODE_MXG, GEN_MODE_TCP, GEN_MODE_UNH, normalize_gen_mode
from ssrf_loop.gui.qt_bind import bind_qt
from ssrf_loop.gui.evolution_window import SignalEvolutionWindow
from ssrf_loop.gui.worker import LoopWorker
from ssrf_loop.status import detail_text, ms_text, status_text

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
        if engine is None:
            gen_addr = DEFAULT_GEN_ADDR
        else:
            gen_addr = str(engine.cfg.gen_addr).strip() or DEFAULT_GEN_ADDR
            if not str(engine.cfg.gen_addr).strip():
                engine.cfg.gen_addr = gen_addr
        self._fields = {'gen_addr': gen_addr}
        from matplotlib.backends.backend_qtagg import FigureCanvasQTAgg as FigureCanvas
        from matplotlib.figure import Figure
        self._build(QtCore, QtGui, QtWidgets, FigureCanvas, Figure)
        self.evolution = SignalEvolutionWindow(self._submit)
        self.evolution.show()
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

        mono = QtGui.QFont('DejaVu Sans Mono')
        mono.setStyleHint(QtGui.QFont.StyleHint.Monospace)
        mono.setFixedPitch(True)
        select = QtCore.Qt.TextInteractionFlag.TextSelectableByMouse
        status_panel = widgets.QFrame()
        status_panel.setObjectName('status_panel')
        status_lay = widgets.QVBoxLayout(status_panel)
        status_lay.setContentsMargins(0, 0, 0, 0)
        status_lay.setSpacing(0)
        self.error_line = widgets.QLabel('')
        self.error_line.setObjectName('error')
        self.error_line.setWordWrap(True)
        self.error_line.setTextInteractionFlags(select)
        self.error_line.setFont(mono)
        self.error_line.hide()
        self.status = widgets.QLabel('—')
        self.status.setObjectName('status')
        self.status.setWordWrap(False)
        self.status.setTextInteractionFlags(select)
        self.status.setFont(mono)
        self.status_detail = widgets.QLabel('')
        self.status_detail.setObjectName('status_detail')
        self.status_detail.setWordWrap(True)
        self.status_detail.setTextInteractionFlags(select)
        self.status_detail.setFont(mono)
        status_lay.addWidget(self.error_line)
        status_lay.addWidget(self.status)
        status_lay.addWidget(self.status_detail)
        outer.addWidget(status_panel)

        controls = widgets.QWidget()
        controls.setObjectName('root')
        col = widgets.QVBoxLayout(controls)
        col.setContentsMargins(0, 0, 0, 0)
        col.setSpacing(12)
        cfg = Cfg() if self.engine is None else self.engine.cfg

        run_box, run_lay = self._group(widgets, 'Run / Hold / Reset')
        row = widgets.QHBoxLayout()
        row.setSpacing(8)
        self.hold_btn = widgets.QPushButton('Hold')
        self.reset_btn = widgets.QPushButton('Reset')
        self.hold_btn.clicked.connect(self._on_hold)
        self.reset_btn.clicked.connect(self._on_reset)
        row.addWidget(self.hold_btn)
        row.addWidget(self.reset_btn)
        row.addSpacing(12)
        self.mode = widgets.QCheckBox('Instrument loop')
        self.mode.setChecked(bool(cfg.instrument))
        self.mode.setToolTip(
            'Live NMR socket + RF generator (simulation delays and sweeps are ignored)')
        row.addWidget(self.mode)
        row.addStretch(1)
        run_lay.addRow(row)
        proto_row = widgets.QHBoxLayout()
        proto_row.setSpacing(8)
        proto_lbl = widgets.QLabel('RF protocol')
        proto_lbl.setToolTip('How inferred programs are sent to the RF generator')
        self.gen_send_mode = widgets.QComboBox()
        self.gen_send_mode.addItem('TCP — SCPI list mode', GEN_MODE_TCP)
        self.gen_send_mode.addItem('MXG — AM/FM via NI DAC', GEN_MODE_MXG)
        self.gen_send_mode.addItem('UNH — placeholder (coming soon)', GEN_MODE_UNH)
        idx = self.gen_send_mode.findData(normalize_gen_mode(cfg.gen_send_mode))
        self.gen_send_mode.setCurrentIndex(idx if idx >= 0 else 0)
        proto_row.addWidget(proto_lbl)
        proto_row.addWidget(self.gen_send_mode, 1)
        run_lay.addRow(proto_row)
        self.p0 = self._spin(widgets, 0.0, -0.99, 0.99, 0.01, 3)
        run_lay.addRow('initial P', self.p0)
        col.addWidget(run_box)

        delay_box, delay_lay = self._group(widgets, 'Delays & Clock')
        self.period = self._spin(widgets, cfg.period, 0.05, 30, 0.05, 2)
        self.rf_delay = self._spin(widgets, cfg.rf_delay, 0, 120, 0.1, 2)
        self.rf_delay_std = self._spin(widgets, cfg.rf_delay_std, 0, 30, 0.01, 3)
        self.rf_delay_std.setToolTip(
            'Each program draws the send delay from N(mean, σ). Negative draws become 0.')
        self.sweeps = widgets.QSpinBox()
        self.sweeps.setRange(1, 10000)
        self.sweeps.setValue(int(cfg.sweeps))
        self.sweep_delay = self._spin(widgets, cfg.sweep_delay, 0.001, 30, 0.005, 3)
        self.sweep_delay_std = self._spin(widgets, cfg.sweep_delay_std, 0, 30, 0.001, 3)
        self.sweep_delay_std.setToolTip(
            'Each sweep draws its delay from N(mean, σ). Negative draws become 0.')
        self.nmr_overhead = self._spin(widgets, cfg.nmr_overhead, 0, 30, 0.005, 3)
        self.nmr_overhead.setToolTip(
            'Constant delay after the last sweep, once per acquisition. Not random.')
        self.sim_step = self._spin(widgets, cfg.sim_step, 0.0, 30, 0.1, 2)
        self.nmr_noise = self._spin(widgets, cfg.nmr_noise, 0.0, 1.0, 0.0001, 4)
        self.nmr_noise.setToolTip('Gaussian noise added to simulated NMR sweeps only')
        delay_lay.addRow('clock s', self.period)
        delay_lay.addRow('send to generator s', self.rf_delay)
        delay_lay.addRow('send σ s', self.rf_delay_std)
        delay_lay.addRow('sweeps', self.sweeps)
        delay_lay.addRow('sweep delay s', self.sweep_delay)
        delay_lay.addRow('sweep σ s', self.sweep_delay_std)
        delay_lay.addRow('after sweeps s', self.nmr_overhead)
        delay_lay.addRow('NMR noise σ', self.nmr_noise)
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

        nmr_box, nmr_lay = self._group(widgets, 'Instrument (experimental)')
        self.nmr_port = widgets.QSpinBox()
        self.nmr_port.setRange(1, 65535)
        self.nmr_port.setValue(int(cfg.nmr_port))
        self.nmr_port.setToolTip(
            'LabVIEW connects to this TCP port and sends one spectrum per line')
        inst_tabs = widgets.QTabWidget()
        inst_tabs.setObjectName('instrument_tabs')
        nmr_tab = widgets.QWidget()
        nmr_tab.setObjectName('root')
        nmr_tab_lay = widgets.QFormLayout(nmr_tab)
        nmr_tab_lay.setContentsMargins(8, 8, 8, 8)
        nmr_tab_lay.addRow('TCP port', self.nmr_port)
        self.model_input = widgets.QComboBox()
        self.model_input.addItem('real NMR (LabVIEW spectrum)', 'real')
        self.model_input.addItem('simulated sample (LabVIEW sets the pace)', 'sim')
        idx = self.model_input.findData(str(getattr(cfg, 'model_input', 'real')))
        self.model_input.setCurrentIndex(idx if idx >= 0 else 0)
        self.model_input.setToolTip(
            'What the models read in the instrument loop. simulated sample: each LabVIEW spectrum starts one NMR exp '
            'loop, but the models infer from the simulated sample, which also gets the RF profile. For bench tests '
            '(RF into the scope or a load): the RF does not follow the real target')
        nmr_tab_lay.addRow('model input', self.model_input)
        inst_tabs.addTab(nmr_tab, 'NMR')
        gen_tab = widgets.QWidget()
        gen_tab.setObjectName('root')
        gen_tab_lay = widgets.QFormLayout(gen_tab)
        gen_tab_lay.setContentsMargins(8, 8, 8, 8)
        self.gen_rf_seconds = self._spin(widgets, cfg.gen_rf_seconds, 0.1, 3600.0, 1.0, 1)
        self.gen_bin_us = self._spin(widgets, cfg.gen_bin_us, 1.0, 10000.0, 1.0, 1)
        self.gen_step_us = self._spin(widgets, cfg.gen_step_us, 0.0, 1000.0, 1.0, 1)
        edit_addr = widgets.QPushButton('Edit generator address...')
        self.addr_note = widgets.QLabel(self._fields['gen_addr'])
        self.addr_note.setObjectName('muted')
        self.addr_note.setWordWrap(True)
        self.addr_note.setToolTip(self._fields['gen_addr'])
        self.send_btn = widgets.QPushButton('Send inferred program')
        self.gen_auto = widgets.QComboBox()
        self.gen_auto.addItem('manual (Send button)', 'hold')
        self.gen_auto.addItem('NMR exp loop', 'every')
        idx = self.gen_auto.findData(str(getattr(cfg, 'gen_auto', 'hold')))
        self.gen_auto.setCurrentIndex(idx if idx >= 0 else 0)
        self.gen_auto.setToolTip(
            'When the inferred RF profile goes to the generator. NMR exp loop: one spectrum from LabVIEW '
            '(instrument) or one simulated cycle (simulation), the model\'s inference, and the RF profile it gives. '
            'The Send button sends the profile on screen now')
        edit_addr.clicked.connect(lambda: self._edit_field(
            'gen_addr', 'RF generator', 'host:5025 or MXG VISA resource', self.addr_note))
        self.send_btn.clicked.connect(lambda: self._submit(('send', None)))
        gen_tab_lay.addRow(edit_addr)
        gen_tab_lay.addRow(self.addr_note)
        gen_tab_lay.addRow('RF on time s', self.gen_rf_seconds)
        gen_tab_lay.addRow('bin dwell us', self.gen_bin_us)
        gen_tab_lay.addRow('step us', self.gen_step_us)
        gen_tab_lay.addRow('send to generator', self.gen_auto)
        gen_tab_lay.addRow(self.send_btn)
        inst_tabs.addTab(gen_tab, 'Generator')
        nmr_lay.addRow(inst_tabs)
        col.addWidget(nmr_box)
        col.addStretch(1)

        self._sim_controls = (
            self.period, self.rf_delay, self.rf_delay_std, self.sweeps, self.sweep_delay,
            self.sweep_delay_std, self.nmr_overhead, self.sim_step,
            self.ssrf, self.afp, self.dnp, self.nmr_noise,
        )
        self._live_controls = (self.nmr_port,)  # the generator side works in simulation too
        self._mxg_controls = (self.gen_rf_seconds, self.gen_bin_us, self.gen_step_us)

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
            self.period, self.rf_delay, self.rf_delay_std, self.sweep_delay,
            self.sweep_delay_std, self.nmr_overhead, self.sim_step, self.nmr_noise,
        ):
            widget.valueChanged.connect(self._push)
        self.sweeps.valueChanged.connect(self._push)
        self.nmr_port.valueChanged.connect(self._push)
        for widget in (self.ssrf, self.afp, self.dnp):
            widget.toggled.connect(self._push)
        self.mode.toggled.connect(self._on_mode)
        self.gen_send_mode.currentIndexChanged.connect(self._on_gen_mode)
        self.gen_send_mode.currentIndexChanged.connect(self._push)
        self.gen_auto.currentIndexChanged.connect(self._push)
        self.model_input.currentIndexChanged.connect(self._push)
        for widget in (self.gen_rf_seconds, self.gen_bin_us, self.gen_step_us):
            widget.valueChanged.connect(self._push)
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
            'rf_delay_std': float(self.rf_delay_std.value()),
            'sweeps': int(self.sweeps.value()),
            'sweep_delay': float(self.sweep_delay.value()),
            'sweep_delay_std': float(self.sweep_delay_std.value()),
            'nmr_overhead': float(self.nmr_overhead.value()),
            'sim_step': float(self.sim_step.value()),
            'nmr_noise': float(self.nmr_noise.value()),
            'ssrf': self.ssrf.isChecked(),
            'afp': self.afp.isChecked(),
            'dnp': self.dnp.isChecked(),
            'instrument': self.mode.isChecked(),
            'nmr_port': int(self.nmr_port.value()),
            'gen_addr': self._fields['gen_addr'],
            'gen_send_mode': self.gen_send_mode.currentData(),
            'gen_rf_seconds': float(self.gen_rf_seconds.value()),
            'gen_bin_us': float(self.gen_bin_us.value()),
            'gen_step_us': float(self.gen_step_us.value()),
            'gen_auto': self.gen_auto.currentData(),
            'model_input': self.model_input.currentData(),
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

    def _on_gen_mode(self, _index=None):
        self._sync_protocol_controls()

    def _sync_protocol_controls(self):
        proto = normalize_gen_mode(self.gen_send_mode.currentData())
        mxg = proto == GEN_MODE_MXG
        unh = proto == GEN_MODE_UNH
        for widget in self._mxg_controls:
            widget.setEnabled(mxg)
        self.send_btn.setEnabled(not unh)
        self.gen_auto.setEnabled(not unh)
        self.send_btn.setToolTip(
            'UNH protocol is not implemented yet' if unh else 'Send the latest inferred program'
        )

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
        self._sync_protocol_controls()
        self.p0.setEnabled(not running)

    def _set_error_banner(self, message):
        text = str(message).strip()
        if text:
            self.error_line.setText(f'Error: {text}')
            self.error_line.show()
        else:
            self.error_line.clear()
            self.error_line.hide()

    def apply(self, snap):
        if snap.get('fatal'):
            self._set_error_banner(snap['fatal'])
            self.status.setText('—')
            self.status_detail.clear()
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
        mode = normalize_gen_mode(snap.get('gen_send_mode', GEN_MODE_TCP))
        if normalize_gen_mode(self.gen_send_mode.currentData()) != mode:
            self.gen_send_mode.blockSignals(True)
            idx = self.gen_send_mode.findData(mode)
            if idx >= 0:
                self.gen_send_mode.setCurrentIndex(idx)
            self.gen_send_mode.blockSignals(False)
        auto = str(snap.get('gen_auto', 'hold'))
        if self.gen_auto.currentData() != auto:  # keep the box in step with the engine
            self.gen_auto.blockSignals(True)
            idx = self.gen_auto.findData(auto)
            if idx >= 0:
                self.gen_auto.setCurrentIndex(idx)
            self.gen_auto.blockSignals(False)
        model_input = str(snap.get('model_input', 'real'))
        if self.model_input.currentData() != model_input:
            self.model_input.blockSignals(True)
            idx = self.model_input.findData(model_input)
            if idx >= 0:
                self.model_input.setCurrentIndex(idx)
            self.model_input.blockSignals(False)
        err = str(snap.get('err') or '').strip()
        self._set_error_banner(err)
        self.status.setText(status_text(snap))
        detail = detail_text(snap)
        self.status_detail.setText(detail)
        self.status_detail.setVisible(bool(detail))
        self._draw(snap)
        self.evolution.apply(snap)
        self._sync_enabled()

    def _draw(self, snap):
        if snap['nmr_y'] is None:
            self.spec_line.set_data([], [])
            self.ax_s.set_title('NMR readout', color='#E6E9EF', fontsize=13)
        else:
            self.spec_line.set_data(snap['nmr_freq'], snap['nmr_y'])
            hybrid = snap.get('instrument') and snap.get('model_input') == 'sim'
            self.ax_s.set_title(
                (f"simulated NMR (model input)  ·  LabVIEW #{int(snap.get('nmr_real_n') or 0)}    "
                 f"t = {snap['nmr_t']:.2f} s") if hybrid else
                f"NMR average  σ {snap['nmr_noise']:.4g}    t = {snap['nmr_t']:.2f} s",
                color='#F2B84B' if hybrid else '#E6E9EF', fontsize=13,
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
        if hasattr(self, 'evolution') and self.evolution is not None:
            self.evolution.close()
        engine = self.engine if self.worker is None else self.worker.engine
        if engine is not None:
            engine.nmr.stop()
        if self.thread is not None and self.thread.isRunning():
            self.thread.quit()
            self.thread.wait(1500)
        super().closeEvent(event)
