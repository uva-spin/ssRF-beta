APP_QSS = """
QMainWindow, QWidget#root, QScrollArea, QSplitter {
    background: #14171C;
    color: #E6E9EF;
    font-size: 13px;
}
QGroupBox {
    background: #1C2028;
    color: #E6E9EF;
    border: 1px solid #2C323E;
    margin-top: 16px;
    padding: 8px;
    font-size: 13px;
}
QGroupBox::title {
    color: #949DB0;
    subcontrol-origin: margin;
    left: 8px;
    padding: 0 4px;
}
QLabel { background: transparent; color: #E6E9EF; font-size: 13px; }
QFrame#status_panel {
    background: #1C2028;
    border: 1px solid #2C323E;
    border-radius: 4px;
}
QFrame#status_panel QLabel {
    font-family: "DejaVu Sans Mono", "Nimbus Mono PS", monospace;
    font-size: 13px;
    background: transparent;
    border: none;
    padding: 0;
}
QLabel#status {
    color: #E6E9EF;
    padding: 8px 12px 4px 12px;
}
QLabel#status_detail {
    color: #949DB0;
    padding: 0 12px 8px 12px;
}
QLabel#error {
    color: #F87171;
    background: #2a1518;
    border: 1px solid #7f1d1d;
    border-radius: 3px;
    padding: 8px 12px;
    margin: 8px 8px 0 8px;
    font-weight: bold;
}
QLabel#muted { color: #949DB0; font-family: "DejaVu Sans Mono", "Nimbus Mono PS", monospace; }
QLabel#warn { color: #E5A93C; font-family: "DejaVu Sans Mono", "Nimbus Mono PS", monospace; }
QPushButton, QSpinBox, QDoubleSpinBox, QLineEdit, QCheckBox {
    background: #1C2028;
    color: #E6E9EF;
    border: 1px solid #2C323E;
    padding: 4px 8px;
    font-size: 13px;
}
QLineEdit { font-family: "DejaVu Sans Mono", "Nimbus Mono PS", monospace; }
QPushButton:hover, QSpinBox:hover, QDoubleSpinBox:hover, QLineEdit:hover {
    border-color: #4C8DFF;
}
QPushButton:disabled, QSpinBox:disabled, QDoubleSpinBox:disabled, QCheckBox:disabled {
    color: #949DB0;
}
QSplitter::handle { background: #2C323E; }
QSplitter::handle:horizontal { width: 8px; }
QScrollArea { border: none; }
QTabWidget::pane {
    background: #1C2028;
    border: 1px solid #2C323E;
    top: -1px;
}
QTabBar::tab {
    background: #14171C;
    color: #949DB0;
    border: 1px solid #2C323E;
    border-bottom: none;
    padding: 6px 16px;
    margin-right: 2px;
    min-width: 72px;
}
QTabBar::tab:selected {
    background: #1C2028;
    color: #E6E9EF;
    border-color: #2C323E;
    border-bottom: 2px solid #4C8DFF;
}
QTabBar::tab:hover:!selected {
    color: #E6E9EF;
    border-color: #4C8DFF;
}
QTabWidget QWidget {
    background: #1C2028;
    color: #E6E9EF;
}
QComboBox {
    background: #1C2028;
    color: #E6E9EF;
    border: 1px solid #2C323E;
    padding: 4px 8px;
    min-height: 1.2em;
}
QComboBox:hover {
    border-color: #4C8DFF;
}
QComboBox::drop-down {
    border: none;
    width: 20px;
}
QComboBox QAbstractItemView {
    background: #1C2028;
    color: #E6E9EF;
    border: 1px solid #2C323E;
    selection-background-color: #4C8DFF;
    selection-color: #14171C;
}
"""