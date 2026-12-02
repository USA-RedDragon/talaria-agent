"""How long the gateway takes to answer each WebSocket RPC, by method.

Every request's wall time (from the frame's dispatch to its answer) is recorded. A request slower than ``SLOW_S``
logs one INFO line with its method and time; every ``SUMMARY_EVERY_S`` one INFO line gives count, p50, p95 and max
per method for the window. Only method names and durations are logged, never parameters or results.
"""

from __future__ import annotations

import contextlib
import logging
import math
import threading
import time
from typing import Iterator

logger = logging.getLogger(__name__)

SLOW_S = 1.0
SUMMARY_EVERY_S = 300.0
_MAX_PER_WINDOW = 20000  # per method; a window past it keeps its first samples

_lock = threading.Lock()
_window_start: float | None = None
_samples: dict[str, list[float]] = {}


def reset() -> None:
    global _window_start
    with _lock:
        _window_start = None
        _samples.clear()


def _pct(values: list[float], p: float) -> float:
    """Nearest-rank percentile of sorted ``values``."""
    return values[max(0, math.ceil(len(values) * p) - 1)]


def _summary(samples: dict[str, list[float]]) -> str:
    parts = []
    for method, values in sorted(samples.items(), key=lambda item: -len(item[1])):
        values = sorted(values)
        parts.append(f"{method} n={len(values)} p50={_pct(values, .5) * 1000:.0f}ms "
                     f"p95={_pct(values, .95) * 1000:.0f}ms max={values[-1] * 1000:.0f}ms")
    return "; ".join(parts)


def record(method: str, seconds: float) -> None:
    """Record one answered request; flushes the window's summary once it is ``SUMMARY_EVERY_S`` old."""
    global _window_start
    now = time.monotonic()
    flushed = None
    with _lock:
        if _window_start is None:
            _window_start = now
        elif now - _window_start >= SUMMARY_EVERY_S:
            flushed, elapsed = dict(_samples), now - _window_start
            _samples.clear()
            _window_start = now
        bucket = _samples.setdefault(method, [])
        if len(bucket) < _MAX_PER_WINDOW:
            bucket.append(seconds)
    if flushed:
        logger.info("rpc latency (last %.0fs): %s", elapsed, _summary(flushed))
    if seconds >= SLOW_S:
        logger.info("slow rpc method=%s ms=%d", method, int(seconds * 1000))


@contextlib.contextmanager
def observe(method: object) -> Iterator[None]:
    """Time one request and count it in flight for the stall watchdog's reports."""
    name = method if isinstance(method, str) and method else "?"
    from gateway import stall_watchdog
    started = time.monotonic()
    try:
        with stall_watchdog.track_request(name):
            yield
    finally:
        record(name, time.monotonic() - started)
