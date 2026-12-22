"""``logging.cpu_sampler`` (default on): which code the gateway's threads spend their CPU in, from inside the process.

A daemon thread wakes every ``SAMPLE_S``, reads each thread's CPU time (``/proc/self/task/<tid>/schedstat``) and charges the
CPU a thread used since the last wake to the stack it is in at that moment (file:line and function, innermost
first; no locals, arguments or text). Over minutes the charges add up to where the CPU goes, by thread group and
stack. Every ``REPORT_S`` the top stacks of the last window go to ``$HERMES_HOME/logs/cpu-profile.txt``
(overwritten) and one summary line per window to ``cpu-profile-history.txt`` (kept to its last 2000 lines).
Only threads whose clock moved are walked, so a quiet gateway pays almost nothing.

The last ``RECENT_S`` of charges are kept with their times. A request slower than ``rpc_latency.SLOW_S`` asks for
the CPU every thread used while it ran (``note_slow_request``): the sampler thread, not the loop, logs one line
with the busiest thread groups and writes their top stacks to ``logs/stalls/cpu-burst-<time>.txt`` (one file per
``BURST_GAP_S`` at most). That names what held the GIL against a slow request's worker.

Never ``time.pthread_getcpuclockid(thread.ident)``: a thread can exit between ``threading.enumerate()`` and the
call, and glibc then reads a released ``pthread_t`` (its stack may be unmapped), which segfaulted the gateway.
A tid that is gone just makes the ``/proc`` read fail.
"""
from __future__ import annotations

import logging
import os
import re
import sys
import threading
import time
from collections import Counter, deque
from datetime import UTC, datetime
from pathlib import Path
from typing import Optional

from hermes_logging import log_to_stdout

logger = logging.getLogger(__name__)

SAMPLE_S = 0.5
REPORT_S = 300.0
MAX_FRAMES = 12
TOP_STACKS = 40
HISTORY_LINES = 2000
RECENT_S = 60.0
RECENT_SAMPLES = 20000
_STACKS_KEPT = 20000  # distinct stacks the ring shares (one tuple per stack, not one per charge)
BURST_GAP_S = 30.0
BURST_FILES = 50
_NUM = re.compile(r"[-_]\d+(?:_\d+)?(?=$| )")


def thread_group(name: str) -> str:
    """A thread's name without the numbers that tell members of one pool apart."""
    return _NUM.sub("", name or "?").strip()


_TASKS = "/proc/self/task"


def _thread_clock(native_id: Optional[int]) -> Optional[float]:
    """CPU seconds the kernel thread ``native_id`` has run, or None when it is gone (or there is no /proc)."""
    if not native_id:
        return None
    try:
        with open(f"{_TASKS}/{int(native_id)}/schedstat", "rb") as fh:
            return int(fh.read().split(None, 1)[0]) / 1e9
    except (OSError, ValueError, IndexError):
        return None


def _stack(frame, limit: int = MAX_FRAMES) -> tuple[str, ...]:
    out = []
    while frame is not None and len(out) < limit:
        code = frame.f_code
        name = code.co_filename
        cut = name.find("/opt/hermes/")
        if cut >= 0:
            name = name[cut + len("/opt/hermes/"):]
        elif "site-packages/" in name:
            name = name.split("site-packages/", 1)[1]
        out.append(f"{code.co_name} ({name}:{frame.f_lineno})")
        frame = frame.f_back
    return tuple(out)


class CpuSampler:
    def __init__(self) -> None:
        self._last: dict[int, float] = {}
        self.charges: Counter = Counter()
        self.groups: Counter = Counter()
        self.started = time.monotonic()
        self._me = threading.get_ident()
        self.overhead = 0.0
        # (monotonic time, group, stack, seconds) of the last RECENT_S, for a slow request's burst.
        self.recent: deque = deque(maxlen=RECENT_SAMPLES)
        self._stacks: dict[tuple[str, ...], tuple[str, ...]] = {}

    def sample(self) -> None:
        t0 = time.thread_time()
        threads = threading.enumerate()
        names = {t.ident: t.name for t in threads}
        moved: dict[int, float] = {}
        seen = set()
        for thread in threads:
            ident = thread.ident
            if ident is None or ident == self._me:
                continue
            clock = _thread_clock(thread.native_id)
            if clock is None:
                continue
            seen.add(ident)
            before = self._last.get(ident)
            self._last[ident] = clock
            if before is not None and clock > before:
                moved[ident] = clock - before
        for ident in [i for i in self._last if i not in seen]:
            del self._last[ident]
        if moved:
            frames = sys._current_frames()
            now = time.monotonic()
            for ident, used in moved.items():
                group = thread_group(names.get(ident, "?"))
                self.groups[group] += used
                frame = frames.get(ident)
                stack = _stack(frame) if frame is not None else ()
                if len(self._stacks) > _STACKS_KEPT:
                    self._stacks.clear()
                stack = self._stacks.setdefault(stack, stack)
                if stack:
                    self.charges[(group, stack)] += used
                self.recent.append((now, group, stack, used))
            while self.recent and self.recent[0][0] < now - RECENT_S:
                self.recent.popleft()
        self.overhead += time.thread_time() - t0

    def burst(self, since: float, until: float) -> tuple[Counter, Counter]:
        """``(CPU seconds by thread group, by (group, stack))`` charged between the monotonic times *since* and
        *until*. A charge covers the interval before its sample, so the first one after *until* is counted too."""
        groups: Counter = Counter()
        stacks: Counter = Counter()
        for at, group, stack, used in list(self.recent):
            if since < at <= until + SAMPLE_S:
                groups[group] += used
                if stack:
                    stacks[(group, stack)] += used
        return groups, stacks

    def write_burst(self, directory: Path, method: str, seconds: float, since: float, until: float) -> str:
        """Write a slow request's burst (``burst``) to *directory*; return its one-line summary."""
        groups, stacks = self.burst(since, until)
        total = sum(groups.values())
        summary = (f"cpu during slow rpc {method} ({seconds:.1f}s): total={total:.2f}s "
                   + " ".join(f"{g}={u:.2f}s" for g, u in groups.most_common(8)))
        if log_to_stdout():
            return summary
        lines = [f"=== {summary} at {datetime.now(UTC).isoformat()} pid={os.getpid()} ===", ""]
        for (group, stack), used in stacks.most_common(TOP_STACKS):
            lines.append(f"{used:7.3f}s  [{group}]")
            lines.extend(f"      {line}" for line in stack)
        directory.mkdir(parents=True, exist_ok=True)
        stamp = datetime.now(UTC).strftime("%Y%m%dT%H%M%S%fZ")[:-4] + "Z"
        (directory / f"cpu-burst-{stamp}.txt").write_text("\n".join(lines) + "\n", encoding="utf-8")
        for old in sorted(directory.glob("cpu-burst-*.txt"))[:-BURST_FILES]:
            old.unlink(missing_ok=True)
        return summary

    def top(self, n: int):
        return self.charges.most_common(n)

    def reset(self) -> None:
        self.charges.clear()
        self.groups.clear()
        self.overhead = 0.0
        self.started = time.monotonic()

    def write_report(self, path: Path, window_s: Optional[float] = None) -> str:
        window = window_s if window_s is not None else max(1e-6, time.monotonic() - self.started)
        total = sum(self.groups.values())
        summary = (f"{datetime.now(UTC).isoformat()} total={total / window:.3f} "
                   + " ".join(f"{g}={u / window:.3f}" for g, u in self.groups.most_common(8)))
        if log_to_stdout():
            return summary
        lines = [f"=== cpu profile {datetime.now(UTC).isoformat()} pid={os.getpid()} window={window:.0f}s "
                 f"total={total / window:.3f} core sampler={self.overhead / window:.4f} core ===", ""]
        for group, used in self.groups.most_common(20):
            lines.append(f"{used / window * 100:6.2f}% of a core  {group}")
        lines.append("")
        for (group, stack), used in self.top(TOP_STACKS):
            lines.append(f"{used / window * 100:6.2f}% of a core  [{group}]")
            lines.extend(f"      {line}" for line in stack)
        text = "\n".join(lines) + "\n"
        path.parent.mkdir(parents=True, exist_ok=True)
        tmp = path.with_name(path.name + ".tmp")
        tmp.write_text(text, encoding="utf-8")
        os.replace(tmp, path)
        return summary


_thread: Optional[threading.Thread] = None
_bursts: deque = deque(maxlen=16)  # (method, seconds, since, until) the sampler thread writes on its next wake


def note_slow_request(method: str, seconds: float) -> None:
    """A request that just answered took *seconds*: have the sampler thread report the CPU each thread used
    meanwhile (nothing when the sampler does not run). Cheap: the work happens on the sampler thread."""
    if _thread is not None and _thread.is_alive():
        now = time.monotonic()
        _bursts.append((method, seconds, now - seconds, now))


def _append_history(path: Path, line: str) -> None:
    try:
        old = path.read_text(encoding="utf-8").splitlines()[-(HISTORY_LINES - 1):] if path.exists() else []
        tmp = path.with_name(path.name + ".tmp")
        tmp.write_text("\n".join([*old, line]) + "\n", encoding="utf-8")
        os.replace(tmp, path)
    except OSError:
        logger.debug("cpu profile history not written", exc_info=True)


def start(logs_dir: Path, *, sample_s: float = SAMPLE_S, report_s: float = REPORT_S) -> bool:
    """Start the sampler thread once per process. False when it already runs or cannot start."""
    global _thread
    if _thread is not None and _thread.is_alive():
        return False
    if _thread_clock(threading.get_native_id()) is None:
        return False
    logs_dir = Path(logs_dir)

    def run() -> None:
        sampler = CpuSampler()
        next_report = time.monotonic() + report_s
        last_burst = 0.0
        while True:
            time.sleep(sample_s)
            try:
                sampler.sample()
                while _bursts and _bursts[0][3] + sample_s <= time.monotonic():
                    method, seconds, since, until = _bursts.popleft()
                    if until - last_burst >= BURST_GAP_S:
                        last_burst = until
                        logger.info("%s", sampler.write_burst(logs_dir / "stalls", method, seconds, since, until))
                if time.monotonic() >= next_report:
                    line = sampler.write_report(logs_dir / "cpu-profile.txt")
                    if log_to_stdout():
                        logger.info("CPU profile: %s", line)
                    else:
                        _append_history(logs_dir / "cpu-profile-history.txt", line)
                    sampler.reset()
                    next_report = time.monotonic() + report_s
            except Exception:
                logger.debug("cpu sampler pass failed", exc_info=True)

    _thread = threading.Thread(target=run, name="cpu-sampler", daemon=True)
    _thread.start()
    return True
