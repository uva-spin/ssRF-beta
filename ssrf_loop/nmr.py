import io
import queue
import socket
import sys
import threading
import time

import numpy as np

from ssrf_loop.constants import NMR_PORT

TRIG_HEADER_LEN = 26


def _log_nmr_error(message, payload=None):
    if payload is None:
        print(f'[NMR] {message}', file=sys.stderr, flush=True)
        return
    preview = repr(payload[:200])
    if len(payload) > 200:
        preview += f'... ({len(payload)} total)'
    print(f'[NMR] {message} | payload={preview}', file=sys.stderr, flush=True)


def _resolve_freq(y_size, fallback_freq, *, strict):
    freq = np.asarray(fallback_freq, float)
    if int(freq.size) == int(y_size):
        return freq
    if strict:
        raise ValueError('NMR frequency and intensity lengths differ')
    if freq.size >= 2:
        return np.linspace(float(freq[0]), float(freq[-1]), int(y_size))
    return np.arange(int(y_size), dtype=float)


def parse_trig_payload(payload, n_bins=None, fallback_freq=None, *, start_idx=TRIG_HEADER_LEN):
    """Extract a spectrum from a LabVIEW ``TRIG,...`` line without interpolation.

    When ``n_bins`` is given, slices ``fields[start_idx : start_idx + n_bins]``
    and requires an exact match. When ``n_bins is None``, reads all fields from
    ``start_idx`` onward.
    """
    if isinstance(payload, (bytes, bytearray)):
        text = bytes(payload).decode('ascii', errors='replace')
    else:
        text = str(payload)
    text = text.replace('\r', '').strip()
    start_idx = int(start_idx)
    if n_bins is not None:
        n_bins = int(n_bins)
        if n_bins <= 0:
            msg = f'Invalid n_bins: {n_bins}'
            _log_nmr_error(msg, text)
            raise ValueError(msg)
    parts = [p.strip() for p in text.split(',')]
    if not parts or parts[0].upper() != 'TRIG':
        msg = 'NMR payload is not a TRIG packet'
        _log_nmr_error(msg, text)
        raise ValueError(msg)
    n_avail = len(parts) - start_idx
    if n_avail <= 0:
        msg = 'NMR payload has no numbers'
        _log_nmr_error(msg, text)
        raise ValueError(msg)
    if n_bins is not None and n_avail != n_bins:
        msg = f'NMR payload has {n_avail} points, model expects {n_bins}'
        _log_nmr_error(msg, text)
        raise ValueError(msg)
    count = n_avail if n_bins is None else n_bins
    spec_parts = parts[start_idx : start_idx + count]
    try:
        y = np.asarray([float(v) for v in spec_parts], dtype=float)
    except ValueError:
        msg = 'NMR payload has no numbers'
        _log_nmr_error(msg, text)
        raise ValueError(msg) from None
    if y.size == 0 or not np.isfinite(y).all():
        msg = 'NMR payload has no numbers'
        _log_nmr_error(msg, text)
        raise ValueError(msg)
    try:
        freq = _resolve_freq(y.size, [] if fallback_freq is None else fallback_freq, strict=n_bins is not None)
    except ValueError as exc:
        _log_nmr_error(str(exc), text)
        raise
    return freq, y


def parse_nmr_payload(payload, n_bins=None, fallback_freq=None):
    """One spectrum. LabVIEW ``TRIG,...`` packet, one intensity column, or frequency,intensity."""
    if isinstance(payload, (bytes, bytearray)):
        text = bytes(payload).decode('ascii', errors='replace')
    else:
        text = str(payload)
    text = text.replace('\r', '').strip()
    if not text:
        msg = 'NMR payload is empty'
        _log_nmr_error(msg, payload)
        raise ValueError(msg)
    if text.upper().startswith('TRIG,'):
        return parse_trig_payload(text, n_bins, fallback_freq)
    try:
        raw = np.loadtxt(io.StringIO(text), delimiter=',', comments='#')
    except ValueError:
        try:
            raw = np.loadtxt(io.StringIO(text), comments='#')
        except ValueError:
            msg = 'NMR payload has no numbers'
            _log_nmr_error(msg, text)
            raise ValueError(msg) from None
    raw = np.atleast_1d(np.asarray(raw, float))
    if raw.size == 0 or not np.isfinite(raw).all():
        msg = 'NMR payload has no numbers'
        _log_nmr_error(msg, text)
        raise ValueError(msg)
    if raw.ndim == 1:
        y = raw
        try:
            freq = _resolve_freq(y.size, [] if fallback_freq is None else fallback_freq, strict=n_bins is not None)
        except ValueError as exc:
            _log_nmr_error(str(exc), text)
            raise
    else:
        y = raw[:, 1] if raw.shape[1] >= 2 else raw[:, 0]
        if raw.shape[1] >= 2:
            freq = raw[:, 0]
        else:
            try:
                freq = _resolve_freq(y.size, [] if fallback_freq is None else fallback_freq, strict=n_bins is not None)
            except ValueError as exc:
                _log_nmr_error(str(exc), text)
                raise
    if n_bins is not None and int(y.size) != int(n_bins):
        msg = f'NMR payload has {y.size} points, model expects {n_bins}'
        _log_nmr_error(msg, text)
        raise ValueError(msg)
    if int(freq.size) != int(y.size):
        msg = 'NMR frequency and intensity lengths differ'
        _log_nmr_error(msg, text)
        raise ValueError(msg)
    return freq, y


class NmrListener:
    """TCP server. Blocks in accept/recv until LabVIEW sends a line, then queues it.

    One client at a time. A dropped client is waited on again. Unread lines stay
    queued; the GUI thread only polls.
    """

    def __init__(self):
        self._lock = threading.Lock()
        self._stop = threading.Event()
        self._thread = None
        self._port = None
        self._bound = None
        self._srv = None
        self._conn = None
        self._q = queue.Queue()
        self._err = ''
        self._retry_at = 0.0

    def start(self, port):
        port = int(port)
        thread = self._thread
        if thread is not None and thread.is_alive() and self._port == port:
            return
        # ponytail: 1s backoff. A busy port would otherwise rebind on every GUI tick.
        if ((thread is None or not thread.is_alive()) and self._port == port
                and time.monotonic() < self._retry_at):
            return
        if not self.stop():
            return
        self._q = queue.Queue()
        stop = threading.Event()
        self._stop = stop
        self._port = port
        with self._lock:
            self._bound = None
            self._err = ''
        thread = threading.Thread(target=self._serve, args=(port, stop), name='nmr-listen', daemon=True)
        self._thread = thread
        thread.start()

    def stop(self):
        self._retry_at = 0.0
        self._stop.set()
        with self._lock:
            conn, srv = self._conn, self._srv
        for sock in (conn, srv):
            if sock is None:
                continue
            try:
                sock.close()
            except OSError:
                pass
        thread = self._thread
        if thread is not None and thread.is_alive() and threading.current_thread() is not thread:
            thread.join(1.5)
        if thread is not None and thread.is_alive():
            return False
        self._thread = None
        return True

    def clear(self):
        while True:
            try:
                self._q.get_nowait()
            except queue.Empty:
                return

    def take(self):
        try:
            return self._q.get_nowait()
        except queue.Empty:
            return None

    def error(self):
        with self._lock:
            return self._err

    def bound_port(self):
        with self._lock:
            return self._bound

    def _serve(self, port, stop):
        srv = socket.socket(socket.AF_INET, socket.SOCK_STREAM)
        try:
            srv.setsockopt(socket.SOL_SOCKET, socket.SO_REUSEADDR, 1)
            with self._lock:
                self._srv = srv
            if stop.is_set():
                return
            srv.bind(('0.0.0.0', port))
            srv.listen(1)
            srv.settimeout(0.5)
            with self._lock:
                self._bound = int(srv.getsockname()[1])
                self._err = ''
            while not stop.is_set():
                try:
                    conn, _addr = srv.accept()
                except socket.timeout:
                    continue
                except OSError:
                    break
                with self._lock:
                    self._conn = conn
                try:
                    self._read_conn(conn, stop)
                finally:
                    with self._lock:
                        if self._conn is conn:
                            self._conn = None
                    try:
                        conn.close()
                    except OSError:
                        pass
        except OSError as exc:
            if not stop.is_set():
                self._retry_at = time.monotonic() + 1.0
                msg = f'NMR listen :{port} failed ({exc.strerror or exc})'
                _log_nmr_error(msg)
                with self._lock:
                    self._err = msg
        finally:
            with self._lock:
                if self._srv is srv:
                    self._srv = None
            try:
                srv.close()
            except OSError:
                pass

    def _read_conn(self, conn, stop):
        conn.settimeout(0.5)
        buf = b''
        while not stop.is_set():
            try:
                chunk = conn.recv(1 << 20)
            except socket.timeout:
                continue
            except OSError:
                break
            if not chunk:
                self._push(buf)
                return
            buf += chunk
            while b'\n' in buf:
                line, buf = buf.split(b'\n', 1)
                self._push(line)
        self._push(buf)

    def _push(self, blob):
        text = blob.decode('ascii', errors='replace') if isinstance(blob, (bytes, bytearray)) else str(blob)
        text = text.replace('\r', '').strip()
        if text and not text.startswith(';'):
            self._q.put(text)


__all__ = ['NMR_PORT', 'NmrListener', 'TRIG_HEADER_LEN', 'parse_nmr_payload', 'parse_trig_payload']