import io
import queue
import socket
import threading
import time

import numpy as np

from ssrf_loop.constants import NMR_PORT


def parse_nmr_payload(payload, n_bins, fallback_freq):
    """One spectrum. One intensity column, or frequency,intensity. Length must match the model."""
    if isinstance(payload, (bytes, bytearray)):
        text = bytes(payload).decode('ascii', errors='replace')
    else:
        text = str(payload)
    text = text.replace('\r', '').strip()
    if not text:
        raise ValueError('NMR payload is empty')
    try:
        raw = np.loadtxt(io.StringIO(text), delimiter=',', comments='#')
    except ValueError:
        try:
            raw = np.loadtxt(io.StringIO(text), comments='#')
        except ValueError:
            raise ValueError('NMR payload has no numbers') from None
    raw = np.atleast_1d(np.asarray(raw, float))
    if raw.size == 0 or not np.isfinite(raw).all():
        raise ValueError('NMR payload has no numbers')
    if raw.ndim == 1:
        y = raw
        freq = np.asarray(fallback_freq, float)
    else:
        y = raw[:, 1] if raw.shape[1] >= 2 else raw[:, 0]
        freq = raw[:, 0] if raw.shape[1] >= 2 else np.asarray(fallback_freq, float)
    if int(y.size) != int(n_bins):
        raise ValueError(f'NMR payload has {y.size} points, model expects {n_bins}')
    if int(freq.size) != int(y.size):
        raise ValueError('NMR frequency and intensity lengths differ')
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
            self._retry_at = time.monotonic() + 1.0
            with self._lock:
                self._err = f'NMR listen :{port} failed ({exc.strerror or exc})'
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
        if text:
            self._q.put(text)


__all__ = ['NMR_PORT', 'NmrListener', 'parse_nmr_payload']