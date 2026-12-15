import math

import numpy as np

from ssrf_loop.generator import parse_address
from ssrf_loop.sim import average_sweeps


class Clock:
    """Edges at t0 + k*period. A delay releases on the next edge at or after it.

    Missed edges are skipped: one sim step per wake, not a catch-up burst.
    ponytail: drop missed edges. Replay them only if a skipped sim step matters.
    """

    def __init__(self, period, now):
        self.period = float(period)
        self.t0 = float(now)
        self.edge = 0
        self.q = []

    def edge_time(self):
        return self.t0 + self.edge * self.period

    def align(self, now):
        k = int((now - self.t0) / self.period)
        if k <= self.edge:
            return None
        self.edge = k
        return k

    def hold(self, seconds):
        self.t0 += float(seconds)

    def set_period(self, period, now):
        self.period = float(period)
        self.t0 = float(now) - self.edge * self.period

    def enqueue(self, delay, kind, payload):
        ready = self.edge_time() + float(delay)
        k = math.ceil((ready - self.t0) / self.period - 1e-9)
        self.q.append((max(int(k), self.edge + 1), kind, payload))

    def pop(self):
        due = [item for item in self.q if item[0] <= self.edge]
        self.q = [item for item in self.q if item[0] > self.edge]
        due.sort(key=lambda item: item[0])
        return due

    def pending(self, kind):
        return sum(1 for _e, k, _p in self.q if k == kind)

    def eta(self, kind, now):
        edges = [e for e, k, _p in self.q if k == kind]
        if not edges:
            return None
        return self.t0 + min(edges) * self.period - now


def check_clock():
    c = Clock(1.0, 0.0)
    assert c.align(0.2) is None
    assert c.align(1.0) == 1
    c.enqueue(1.2, 'rf', 1)          # ready at 2.2 -> edge 3
    assert c.align(2.0) == 2 and c.pop() == []
    assert c.align(3.0) == 3 and c.pop()[0][2] == 1
    c.enqueue(0.0, 'nmr', 5)         # zero delay still waits for the next edge
    assert c.pop() == [] and c.align(4.0) == 4 and c.pop()[0][2] == 5
    c.hold(10.0)
    assert c.align(4.5) is None and abs(c.edge_time() - 14.0) < 1e-9
    rng = np.random.default_rng(0)
    quiet = average_sweeps([np.ones(3), np.full(3, 3.0)], 0.0, rng)
    assert np.allclose(quiet, [2, 2, 2])
    noisy = average_sweeps([np.zeros(4), np.zeros(4)], 1.0, np.random.default_rng(1))
    assert noisy.shape == (4,) and not np.allclose(noisy, 0.0)
    assert parse_address('10.0.0.8') == ('10.0.0.8', 5025)
    assert parse_address('10.0.0.8:5026') == ('10.0.0.8', 5026)
    try:
        parse_address('  ')
    except ValueError:
        pass
    else:
        raise AssertionError('empty address should fail')