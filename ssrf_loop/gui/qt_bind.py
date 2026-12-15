def bind_qt():
    pyqt_err = 'not tried'
    try:
        from PyQt6 import QtCore, QtGui, QtWidgets
        return QtCore, QtGui, QtWidgets, QtCore.pyqtSignal
    except Exception as exc:
        pyqt_err = exc
    try:
        from PySide6 import QtCore, QtGui, QtWidgets
        return QtCore, QtGui, QtWidgets, QtCore.Signal
    except Exception as exc:
        raise RuntimeError(f'Qt 6 required.\nPyQt6: {pyqt_err}\nPySide6: {exc}') from None