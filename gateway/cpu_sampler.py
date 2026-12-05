"""``logging.cpu_sampler`` (default on): which code the gateway's threads spend their CPU in, from inside the process.

A daemon thread wakes every ``SAMPLE_S``, reads each thread's CPU time (``/proc/self/task/<tid>/schedstat``) and charges the
CPU a thread used since the last wake to the stack it is in at that moment (file:line and function, innermost
first; no locals, arguments or text). Over minutes the charges add up to where the CPU goes, by thread group and
stack. Every ``REPORT_S`` the top stacks of the last window go to ``$HERMES_HOME/logs/cpu-profile.txt``
(overwritten) and one summary line per window to ``cpu-profile-history.txt`` (kept to its last 2000 lines).
Only threads whose clock moved are walked, so a quiet gateway pays almost nothing.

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
from collections import Counter
from datetime import UTC, datetime
from pathlib import Path
from typing import Optional

logger = logging.getLogger(__name__)

SAMPLE_S = 0.5
REPORT_S = 300.0
MAX_FRAMES = 12
TOP_STACKS = 40
HISTORY_LINES = 2000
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
            for ident, used in moved.items():
                group = thread_group(names.get(ident, "?"))
                self.groups[group] += used
                frame = frames.get(ident)
                if frame is not None:
                    self.charges[(group, _stack(frame))] += used
        self.overhead += time.thread_time() - t0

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
        return (f"{datetime.now(UTC).isoformat()} total={total / window:.3f} "
                + " ".join(f"{g}={u / window:.3f}" for g, u in self.groups.most_common(8)))


_thread: Optional[threading.Thread] = None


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
        while True:
            time.sleep(sample_s)
            try:
                sampler.sample()
                if time.monotonic() >= next_report:
                    line = sampler.write_report(logs_dir / "cpu-profile.txt")
                    _append_history(logs_dir / "cpu-profile-history.txt", line)
                    sampler.reset()
                    next_report = time.monotonic() + report_s
            except Exception:
                logger.debug("cpu sampler pass failed", exc_info=True)

    _thread = threading.Thread(target=run, name="cpu-sampler", daemon=True)
    _thread.start()
    return True
