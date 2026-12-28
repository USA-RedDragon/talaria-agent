"""Event-loop lag monitor: how late the gateway loop wakes from a 100 ms sleep.

The gateway has no scrape surface, so the counters go to ``$HERMES_HOME/logs/loop-lag.txt`` (Prometheus text
format, overwritten each minute) and one line per minute to ``loop-lag-history.txt``. A minute with a stall over
``LONG_S`` also gets one log line. When such a stall ends, ``cpu_sampler`` writes a ``cpu-burst`` dump (at most one
per ``BURST_GAP_S``) with the threads that burned CPU meanwhile and the loop thread's stacks the sampler saw while
the loop was late (``watch``). The loop pays one ``call_later`` per ``INTERVAL_S``; everything else runs on the sampler thread.
"""
from __future__ import annotations

import asyncio
import logging
import os
import sys
import threading
import time
from collections import Counter, deque
from datetime import UTC, datetime
from pathlib import Path
from typing import Optional

from agent.phase_cpu import loop_checkpoint

logger = logging.getLogger(__name__)

INTERVAL_S = 0.1
WINDOW_S = 60.0
STALL_S = 0.25
LONG_S = 1.0
HISTORY_LINES = 2000
_STACKS_KEPT = 64
_MIN_SEEN_S = 0.05


class LoopLagMonitor:
    def __init__(self, interval: float = INTERVAL_S, window_s: float = WINDOW_S) -> None:
        self.interval = interval
        self.window_s = window_s
        self.thread_ident: Optional[int] = None
        self.loop: Optional[asyncio.AbstractEventLoop] = None
        self.handle: Optional[asyncio.Handle] = None
        self.running = False
        self.due = 0.0
        self.lates: list[float] = []
        self.window_end = 0.0
        self.total_ticks = 0
        self.total_over_stall = 0
        self.total_over_long = 0
        self.total_max = 0.0
        self.closed: deque = deque(maxlen=16)
        self.stall_stacks: deque = deque(maxlen=_STACKS_KEPT)
        self.last_stack_at = 0.0

    def record(self, late: float, now: float) -> None:
        if not self.window_end:
            self.window_end = now + self.window_s
        self.lates.append(late)
        self.total_ticks += 1
        if late > STALL_S:
            self.total_over_stall += 1
            if late > LONG_S:
                self.total_over_long += 1
            self.total_max = max(self.total_max, late)
        if now >= self.window_end:
            self.close_window(now)

    def close_window(self, now: float) -> None:
        lates = sorted(self.lates)
        self.lates = []
        self.window_end = now + self.window_s
        if lates:
            self.closed.append((time.time(), len(lates), lates[-1], lates[min(len(lates) - 1, int(len(lates) * 0.99))],
                                sum(1 for x in lates if x > STALL_S), sum(1 for x in lates if x > LONG_S)))

    def begin(self, loop: asyncio.AbstractEventLoop) -> None:
        self.loop = loop
        self.thread_ident = threading.get_ident()
        self.running = True
        loop_checkpoint(loop)
        self._arm()

    def stop(self) -> None:
        self.running = False
        self.due = 0.0
        if self.handle is not None:
            self.handle.cancel()

    def _arm(self) -> None:
        self.due = time.monotonic() + self.interval
        self.handle = self.loop.call_later(self.interval, self._tick)

    def _tick(self) -> None:
        now = time.monotonic()
        due = self.due
        late = now - due
        late = max(late, 0.0)
        self.record(late, now)
        loop_checkpoint(self.loop)
        if late > LONG_S:
            from gateway import cpu_sampler
            cpu_sampler.note_loop_stall(late, due - self.interval, now)
        self._arm()

    def watch(self, now: float) -> None:
        """Sampler thread: while the loop is overdue, keep the loop thread's stack (at most once per ``_MIN_SEEN_S``)."""
        due = self.due
        if not due or now - due <= STALL_S or self.thread_ident is None or now - self.last_stack_at < _MIN_SEEN_S:
            return
        frame = sys._current_frames().get(self.thread_ident)
        if frame is None:
            return
        from gateway import cpu_sampler
        self.last_stack_at = now
        self.stall_stacks.append((now, cpu_sampler._stack(frame)))

    def stacks_between(self, since: float, until: float) -> Counter:
        out: Counter = Counter()
        for at, stack in list(self.stall_stacks):
            if since < at <= until + 1.0 and stack:
                out[stack] += 1
        return out

    def snapshot(self) -> dict[str, float]:
        return {"ticks": self.total_ticks, "stalls_over_250ms": self.total_over_stall,
                "stalls_over_1s": self.total_over_long, "max_seconds": self.total_max}

    def prometheus(self) -> str:
        return (f"gateway_loop_lag_ticks_total {self.total_ticks}\n"
                f"gateway_loop_lag_stalls_over_250ms_total {self.total_over_stall}\n"
                f"gateway_loop_lag_stalls_over_1s_total {self.total_over_long}\n"
                f"gateway_loop_lag_max_seconds {self.total_max:.3f}\n")

    def flush(self, logs_dir: Path) -> None:
        """Sampler thread: publish windows that closed since the last call."""
        wrote = False
        while self.closed:
            at, count, peak, p99, over_stall, over_long = self.closed.popleft()
            stamp = datetime.fromtimestamp(at, UTC).isoformat()
            line = (f"{stamp} ticks={count} max={peak:.3f}s p99={p99:.3f}s over_250ms={over_stall} over_1s={over_long}")
            _append_history(logs_dir / "loop-lag-history.txt", line)
            if over_long:
                logger.warning("event loop stalled: %s", line)
            wrote = True
        if wrote:
            _write_atomic(logs_dir / "loop-lag.txt", self.prometheus())


def _write_atomic(path: Path, text: str) -> None:
    try:
        path.parent.mkdir(parents=True, exist_ok=True)
        tmp = path.with_name(path.name + ".tmp")
        tmp.write_text(text, encoding="utf-8")
        os.replace(tmp, path)
    except OSError:
        logger.debug("loop lag file not written", exc_info=True)


def _append_history(path: Path, line: str) -> None:
    try:
        old = path.read_text(encoding="utf-8").splitlines()[-(HISTORY_LINES - 1):] if path.exists() else []
        _write_atomic(path, "\n".join([*old, line]) + "\n")
    except OSError:
        logger.debug("loop lag history not written", exc_info=True)


monitor: Optional[LoopLagMonitor] = None


def start(loop: asyncio.AbstractEventLoop) -> Optional[LoopLagMonitor]:
    """Start the monitor on *loop* (call from the loop's thread). None when one already runs."""
    global monitor
    if monitor is not None and monitor.running:
        return None
    monitor = LoopLagMonitor()
    monitor.begin(loop)
    return monitor


def sampler_wake(logs_dir: Path) -> None:
    """Called by the sampler thread on each wake."""
    mon = monitor
    if mon is not None:
        mon.watch(time.monotonic())
        mon.flush(logs_dir)
