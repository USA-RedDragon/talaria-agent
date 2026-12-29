"""One content-free measurement shared by the serial workers of a stored transcript read."""
from collections import Counter
from contextlib import contextmanager
from contextvars import ContextVar
from time import thread_time_ns

current = ContextVar('transcript_metrics', default=None)


def shift_count(reason, count=1):
    if (read := current.get()) is not None:
        read['shift_' + reason] += count


class Read(Counter):
    outcome = 'miss_route'
    stage = None

    def page(self, hit, reason):
        if self.outcome == 'miss_policy' and (hit or reason == 'refit'):
            return
        self.outcome = 'hit' if hit else 'miss_' + {'cursor': 'window_shifted', 'refit': 'policy'}.get(reason, reason)


@contextmanager
def measure(name):
    read = current.get()
    if read is None:
        yield
        return
    parent = read.stage
    read.stage = name
    start = thread_time_ns()
    try:
        yield
    finally:
        elapsed = thread_time_ns() - start
        read.stage = parent
        read[name + '_cpu_ns'] += elapsed
        if parent:
            read[parent + '_cpu_ns'] -= elapsed
