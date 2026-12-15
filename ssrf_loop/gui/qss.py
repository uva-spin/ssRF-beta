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
QLabel#status {
    background: #1C2028;
    color: #E6E9EF;
    border: 1px solid #2C323E;
    padding: 8px 12px;
    font-family: "DejaVu Sans Mono", "Nimbus Mono PS", monospace;
    font-size: 13px;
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
"""