"""``logging.cpu_sampler`` (default on): which code the gateway's threads spend their CPU in, from inside the process.

A daemon thread wakes every ``SAMPLE_S``, reads each thread's CPU time (Linux native TID clock, schedstat fallback) and charges the
CPU a thread used since the last wake to the stack it is in at that moment (file:line and function, innermost
first; no locals, arguments or text). Over minutes the charges add up to where the CPU goes, by thread group and
stack. Every ``REPORT_S`` the top stacks of the last window go to ``$HERMES_HOME/logs/cpu-profile.txt``
(overwritten) and one summary line per window to ``cpu-profile-history.txt`` (kept to its last 2000 lines).
Only threads whose clock moved are walked, so a quiet gateway pays almost nothing.

The last ``RECENT_S`` of charges are kept with their times. A request slower than ``rpc_latency.SLOW_S`` asks for
the CPU every thread used while it ran (``note_slow_request``): the sampler thread, not the loop, logs one line
with the busiest thread groups and writes their top stacks to ``logs/stalls/cpu-burst-<time>.txt`` (one file per
``BURST_GAP_S`` at most). That names what held the GIL against a slow request's worker.

A stack sampled at a wake misses work that finished in between, so the loop's default executor charges each job an
RPC handed it with the job's thread CPU (``rpc_latency.ChargingExecutor``, method names only). The top methods go on
the history line and in every burst, which also names each held SQLite writer mutex's thread and how long it is held.

Never ``time.pthread_getcpuclockid(thread.ident)``: a thread can exit between ``threading.enumerate()`` and the
call, and glibc then reads a released ``pthread_t`` (its stack may be unmapped), which segfaulted the gateway.
A tid that is gone makes the kernel clock lookup fail.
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

from agent.phase_cpu import native_cpu_ns, phase_function, sample_unscoped_workers
from gateway import loop_lag, rpc_latency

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
TOP_RPC_BURST = 20
TOP_LOOP_STACKS = 10
_METHOD_UNSAFE = re.compile(r"[^\w.\-\[\]]")
_NUM = re.compile(r"[-_]\d+(?:_\d+)?(?=$| )")


def thread_group(name: str) -> str:
    """A thread's name without the numbers that tell members of one pool apart."""
    return _NUM.sub("", name or "?").strip()


_TASKS = "/proc/self/task"


def _thread_clock(native_id: Optional[int]) -> Optional[float]:
    if (cpu := native_cpu_ns(native_id)) is not None:
        return cpu / 1e9
    return _schedstat_clock(native_id)


def _schedstat_clock(native_id: Optional[int]) -> Optional[float]:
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
        self._primed = False
        self._at = time.monotonic()
        self.charges: Counter = Counter()
        self.groups: Counter = Counter()
        self.started = time.monotonic()
        self._me = threading.get_ident()
        self.overhead = 0.0
        # (monotonic time, group, stack, seconds, time of the read before) of the last RECENT_S, for a burst.
        self.recent: deque = deque(maxlen=RECENT_SAMPLES)
        self._stacks: dict[tuple[str, ...], tuple[str, ...]] = {}
        self.rpc_cpu: dict[str, list[int]] = {}
        self.recent_rpc: deque = deque(maxlen=RECENT_SAMPLES)

    @phase_function("gateway.background.cpu_sampler")
    def sample(self) -> None:
        t0 = time.thread_time()
        threads = threading.enumerate()
        names = {t.ident: (t.name, t.native_id) for t in threads if t.ident is not None and t.ident != self._me}
        moved, seen = self._read(names)
        sample_unscoped_workers(threads, self._last, seen)
        for ident in [i for i in self._last if i not in seen]:
            del self._last[ident]
        self._primed = True
        self._take_rpc_cpu()
        self._charge(moved, names)
        self.overhead += time.thread_time() - t0

    def _read(self, names: dict) -> tuple[dict[int, float], set]:
        moved: dict[int, float] = {}
        seen = set()
        for ident, (_name, native_id) in names.items():
            clock = _thread_clock(native_id)
            if clock is None:
                continue
            seen.add(ident)
            before = self._last.get(ident, 0.0 if self._primed else None)
            self._last[ident] = clock
            if before is not None and clock > before:
                moved[ident] = clock - before
        return moved, seen

    def _charge(self, moved: dict[int, float], names: dict) -> None:
        now = time.monotonic()
        prev, self._at = self._at, now
        if not moved:
            return
        frames = sys._current_frames()
        frames.pop(threading.get_ident(), None)
        for ident, used in moved.items():
            group = thread_group(names[ident][0])
            self.groups[group] += used
            frame = frames.get(ident)
            stack = _stack(frame) if frame is not None else ()
            if len(self._stacks) > _STACKS_KEPT:
                self._stacks.clear()
            stack = self._stacks.setdefault(stack, stack)
            if stack:
                self.charges[(group, stack)] += used
            self.recent.append((now, group, stack, used, prev))
        while self.recent and self.recent[0][0] < now - RECENT_S:
            self.recent.popleft()

    def _take_rpc_cpu(self) -> None:
        drained = rpc_latency.drain_executor_cpu()
        if not drained:
            return
        now = time.monotonic()
        for method, (jobs, ns, peak) in drained.items():
            _merge(self.rpc_cpu, method, jobs, ns, peak)
            self.recent_rpc.append((now, method, jobs, ns, peak))
        while self.recent_rpc and self.recent_rpc[0][0] < now - RECENT_S:
            self.recent_rpc.popleft()

    def burst_rpc_cpu(self, since: float, until: float) -> dict[str, list[int]]:
        """Executor CPU by RPC method (``[jobs, ns, max ns]``) drained between *since* and *until*."""
        out: dict[str, list[int]] = {}
        for at, method, jobs, ns, peak in list(self.recent_rpc):
            if since < at <= until + SAMPLE_S:
                _merge(out, method, jobs, ns, peak)
        return out

    def burst(self, since: float, until: float) -> tuple[Counter, Counter]:
        """``(CPU seconds by thread group, by (group, stack))`` charged between the monotonic times *since* and
        *until*. A charge covers the interval since the read before it, so one whose interval overlaps the window
        counts, however late the sampler woke under the load the burst reports."""
        groups: Counter = Counter()
        stacks: Counter = Counter()
        for at, group, stack, used, prev in list(self.recent):
            if at > since and prev < until:
                groups[group] += used
                if stack:
                    stacks[(group, stack)] += used
        return groups, stacks

    def write_burst(self, directory: Path, method: str, seconds: float, since: float, until: float,
                    loop_stacks: Optional[Counter] = None) -> str:
        """Write a slow request's burst (``burst``) to *directory*; return its one-line summary. For a stalled
        event loop (*loop_stacks*: loop-thread stack -> times seen) those stacks head the file."""
        from persistence.sqlite._state import write
        groups, stacks = self.burst(since, until)
        rpc = self.burst_rpc_cpu(since, until)
        total = sum(groups.values())
        what = f"event loop stall ({seconds:.1f}s)" if loop_stacks is not None else f"slow rpc {method} ({seconds:.1f}s)"
        summary = (f"cpu during {what}: total={total:.2f}s "
                   + " ".join(f"{g}={u:.2f}s" for g, u in groups.most_common(8)) + _rpc_cpu_part(rpc, 5))
        lines = [f"=== {summary} at {datetime.now(UTC).isoformat()} pid={os.getpid()} ===", "",
                 "rpc executor cpu (method jobs/total/max):"]
        lines.extend(f"  {_rpc_cpu_entry(name, entry)}" for name, entry in _top_rpc(rpc, TOP_RPC_BURST))
        lines.append("sqlite writer owners:")
        lines.extend(f"  {db}: thread {thread!r} in {site} (held {held:.2f}s)"
                     for db, thread, site, held in write.writer_owners())
        lines.append("")
        if loop_stacks is not None:
            lines.append("event loop thread stacks seen while it was late (times seen):")
            for stack, seen in loop_stacks.most_common(TOP_LOOP_STACKS):
                lines.append(f"{seen:7d}x")
                lines.extend(f"      {line}" for line in stack)
            lines.append("")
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
        self.rpc_cpu = {}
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
                + " ".join(f"{g}={u / window:.3f}" for g, u in self.groups.most_common(8))
                + _rpc_cpu_part(self.rpc_cpu, 8))


def _merge(table: dict[str, list[int]], method: str, jobs: int, ns: int, peak: int) -> None:
    entry = table.setdefault(method, [0, 0, 0])
    entry[0] += jobs
    entry[1] += ns
    entry[2] = max(entry[2], peak)


def _top_rpc(table: dict[str, list[int]], n: int) -> list[tuple[str, list[int]]]:
    return sorted(table.items(), key=lambda item: item[1][1], reverse=True)[:n]


def _rpc_cpu_entry(method: str, entry: list[int]) -> str:
    return f"{_METHOD_UNSAFE.sub('?', method)[:64]}={entry[0]}/{entry[1] / 1e9:.3f}s/{entry[2] / 1e9:.3f}s"


def _rpc_cpu_part(table: dict[str, list[int]], n: int) -> str:
    if not table:
        return ""
    total = sum(entry[1] for entry in table.values()) / 1e9
    return f" rpc_cpu={total:.3f}s " + " ".join(_rpc_cpu_entry(m, e) for m, e in _top_rpc(table, n))


_thread: Optional[threading.Thread] = None
_bursts: deque = deque(maxlen=16)  # (method, seconds, since, until) the sampler thread writes on its next wake


def note_slow_request(method: str, seconds: float) -> None:
    """A request that just answered took *seconds*: have the sampler thread report the CPU each thread used
    meanwhile (nothing when the sampler does not run). Cheap: the work happens on the sampler thread."""
    if _thread is not None and _thread.is_alive():
        now = time.monotonic()
        _bursts.append((method, seconds, now - seconds, now))


_stoppers: deque = deque(maxlen=1)


def stop() -> None:
    """Stop the sampler thread (tests; the gateway lets it die with the process)."""
    global _thread
    while _stoppers:
        _stoppers.pop().set()
    if _thread is not None:
        _thread.join(timeout=5)
    _thread = None


_stalls: deque = deque(maxlen=16)  # (seconds, since, until) of event-loop stalls over loop_lag.LONG_S


def note_loop_stall(seconds: float, since: float, until: float) -> None:
    """The event loop just woke *seconds* late: have the sampler thread dump what ran meanwhile."""
    if _thread is not None and _thread.is_alive():
        _stalls.append((seconds, since, until))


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
    stopping = threading.Event()
    _stoppers.append(stopping)

    def run() -> None:
        sampler = CpuSampler()
        next_report = time.monotonic() + report_s
        last_burst = 0.0
        last_stall = 0.0
        while not stopping.wait(sample_s):
            try:
                loop_lag.sampler_wake(logs_dir)
                sampler.sample()
                while _stalls and _stalls[0][2] + sample_s <= time.monotonic():
                    seconds, since, until = _stalls.popleft()
                    if until - last_stall >= BURST_GAP_S:
                        last_stall = until
                        mon = loop_lag.monitor
                        seen = mon.stacks_between(since, until) if mon is not None else Counter()
                        logger.info("%s", sampler.write_burst(logs_dir / "stalls", "", seconds, since, until, seen))
                while _bursts and _bursts[0][3] + sample_s <= time.monotonic():
                    method, seconds, since, until = _bursts.popleft()
                    if until - last_burst >= BURST_GAP_S:
                        last_burst = until
                        logger.info("%s", sampler.write_burst(logs_dir / "stalls", method, seconds, since, until))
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