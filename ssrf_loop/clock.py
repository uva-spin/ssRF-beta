import math

import numpy as np

from ssrf_loop.generator import parse_address
from ssrf_loop.sim import average_sweeps


class Clock:
    """Cycle ticks at t0 + k*period. A delay releases on the next cycle at or after it.

    Missed cycles are skipped: one sim step per wake, not a catch-up burst.
    ponytail: drop missed cycles. Replay them only if a skipped sim step matters.
    """

    def __init__(self, period, now):
        self.period = float(period)
        self.t0 = float(now)
        self.cycles = 0
        self.q = []

    def cycle_time(self):
        return self.t0 + self.cycles * self.period

    def align(self, now):
        k = int((now - self.t0) / self.period)
        if k <= self.cycles:
            return None
        self.cycles = k
        return k

    def hold(self, seconds):
        self.t0 += float(seconds)

    def set_period(self, period, now):
        self.period = float(period)
        self.t0 = float(now) - self.cycles * self.period

    def enqueue(self, delay, kind, payload):
        ready = self.cycle_time() + float(delay)
        k = math.ceil((ready - self.t0) / self.period - 1e-9)
        self.q.append((max(int(k), self.cycles + 1), kind, payload))

    def pop(self):
        due = [item for item in self.q if item[0] <= self.cycles]
        self.q = [item for item in self.q if item[0] > self.cycles]
        due.sort(key=lambda item: item[0])
        return due

    def pending(self, kind):
        return sum(1 for _at, k, _p in self.q if k == kind)

    def eta(self, kind, now):
        at = [cycle for cycle, k, _p in self.q if k == kind]
        if not at:
            return None
        return self.t0 + min(at) * self.period - now


def check_clock():
    c = Clock(1.0, 0.0)
    assert c.align(0.2) is None
    assert c.align(1.0) == 1
    c.enqueue(1.2, 'rf', 1)          # ready at 2.2 -> cycle 3
    assert c.align(2.0) == 2 and c.pop() == []
    assert c.align(3.0) == 3 and c.pop()[0][2] == 1
    c.enqueue(0.0, 'nmr', 5)         # zero delay still waits for the next cycle
    assert c.pop() == [] and c.align(4.0) == 4 and c.pop()[0][2] == 5
    c.hold(10.0)
    assert c.align(4.5) is None and abs(c.cycle_time() - 14.0) < 1e-9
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