"""Stall detection for background jobs an agent is waiting on.

A job that prints nothing and uses next to no CPU for a set time is stalled: an ``until [ -f X ]`` loop whose producer
died waits forever, and a subagent that handed it off with ``resume_on_exit`` showed "waiting" for hours. Each running
job on this host is sampled for output growth (``total_output_chars``) and the CPU time of its process tree. After
``terminal.stall_wake_minutes`` (default 20, 0 = off) without either, the owner of a handed-off or watched job is woken
once with the job's command, how long it has been idle and has run, and the files its command waits on. Output or CPU
resuming re-arms it, so the next stall wakes again. Nothing is ever killed. ``process_manage`` poll and list carry the
same facts as a ``stall_warning`` line.

CPU time is read from ``/proc`` (Linux, processes this host spawned). Where it cannot be read (other platforms, sandbox
and remote backends) the job is never called stalled: a compile with no output must not be woken for.
"""

from __future__ import annotations

import os
import re
import time
from dataclasses import dataclass
from typing import Any, Optional

DEFAULT_STALL_MINUTES = 20.0
SAMPLE_SECONDS = 5.0      # a job is sampled at most this often
CPU_WINDOW_SECONDS = 5.0  # CPU use is judged over at least this much wall time (clock ticks are 10 ms)
TICK_SECONDS = 10.0       # the registry's stall thread
BUSY_CPU_FRACTION = 0.05  # more than 5% of one core over a window is work, not waiting
_CLK_TCK = os.sysconf("SC_CLK_TCK") if hasattr(os, "sysconf") else 100

_FILE_TEST = (r"(?:until|while)\s+(?:!\s*)?(?:\[\[?|test)\s+(?:!\s+)?-[a-z]\s+"
              r"(\"[^\"]+\"|'[^']+'|[^\s\];&|]+)")
_FILE_TEST_RE = re.compile(_FILE_TEST)


def stall_threshold_seconds() -> float:
    """``terminal.stall_wake_minutes`` in seconds; 0 turns detection off."""
    try:
        from hermes_cli.config import cfg_get, read_raw_config
        value = cfg_get(read_raw_config(), "terminal", "stall_wake_minutes")
        minutes = DEFAULT_STALL_MINUTES if value is None else float(value)
    except Exception:
        minutes = DEFAULT_STALL_MINUTES
    return max(minutes, 0.0) * 60.0


def waited_files(command: str) -> list[str]:
    """Paths a command waits on, from ``until [ -f X ]`` and ``while ! test -e X`` loops (the first test of each)."""
    found: list[str] = []
    for match in _FILE_TEST_RE.finditer(command or ""):
        path = match.group(1).strip("\"'")
        if path and path not in found:
            found.append(path)
    return found


def _stat_fields(pid: int) -> Optional[list[str]]:
    try:
        with open(f"/proc/{pid}/stat", encoding="utf-8", errors="replace") as handle:
            raw = handle.read()
    except OSError:
        return None
    return raw[raw.rfind(")") + 2:].split()  # fields from state (3) on: comm may hold spaces and parentheses


def tree_cpu_seconds(pid: Optional[int]) -> Optional[float]:
    """CPU time (user + system, reaped children included) of ``pid`` and everything below it or in its process group;
    None when it cannot be read."""
    if not pid or not os.path.isdir("/proc/self"):
        return None
    root = _stat_fields(pid)
    if root is None:
        return None
    pgid = root[2]
    members = {pid: root}
    parents: dict[int, list[int]] = {}
    try:
        names = [n for n in os.listdir("/proc") if n.isdigit()]
    except OSError:
        return None
    table = {}
    for name in names:
        fields = _stat_fields(int(name))
        if fields is not None:
            table[int(name)] = fields
            parents.setdefault(int(fields[1]), []).append(int(name))
    pending = [pid]
    while pending:
        for child in parents.get(pending.pop(), []):
            if child not in members:
                members[child] = table[child]
                pending.append(child)
    for other, fields in table.items():
        if fields[2] == pgid and other not in members:
            members[other] = fields
    ticks = sum(int(f[11]) + int(f[12]) + int(f[13]) + int(f[14]) for f in members.values())  # utime stime cutime cstime
    return ticks / _CLK_TCK


@dataclass
class StallState:
    sampled_at: float
    output: int
    cpu: Optional[float]
    window_at: float
    window_cpu: Optional[float]
    progress_at: float
    notified: bool = False


def _local(session: Any) -> bool:
    return (getattr(session, "pid_scope", "host") == "host" and getattr(session, "pid", None)
            and getattr(session, "env_ref", None) is None and not getattr(session, "detached", False)
            and not getattr(session, "exited", False))


def sample(session: Any, now: Optional[float] = None) -> Optional[StallState]:
    """Look at the job: output growth and CPU time since the last look move its progress mark. None when the job
    cannot be judged (exited, not a process of this host, no ``/proc``)."""
    if not _local(session):
        return None
    now = time.time() if now is None else now
    with session._lock:
        state = session._stall
        if state is not None and now - state.sampled_at < SAMPLE_SECONDS:
            return state
        output = int(session.total_output_chars)
        cpu = tree_cpu_seconds(session.pid)
        if cpu is None:
            return None
        if state is None:
            session._stall = StallState(now, output, cpu, now, cpu, now)
            return session._stall
        state.sampled_at = now
        if output != state.output:
            state.output = output
            state.progress_at, state.window_at, state.window_cpu = now, now, cpu
        elif now - state.window_at >= CPU_WINDOW_SECONDS:
            busy = cpu - (state.window_cpu or 0.0) > BUSY_CPU_FRACTION * (now - state.window_at)
            state.window_at, state.window_cpu = now, cpu
            if busy:
                state.progress_at = now
        if state.progress_at == now:
            state.notified = False  # it moved: the next stall wakes again
        state.cpu = cpu
        return state


def idle_seconds(session: Any, now: Optional[float] = None) -> Optional[float]:
    """Seconds without output or CPU once past the threshold, else None."""
    threshold = stall_threshold_seconds()
    if threshold <= 0:
        return None
    now = time.time() if now is None else now
    state = sample(session, now)
    if state is None:
        return None
    idle = now - state.progress_at
    return idle if idle >= threshold else None


def _ago(seconds: float) -> str:
    minutes = int(max(seconds, 0) // 60)
    if minutes >= 60:
        return f"{minutes // 60}h {minutes % 60}m"
    return f"{minutes}m" if minutes else f"{int(max(seconds, 0))}s"


def _files_line(command: str) -> str:
    files = waited_files(command)
    if not files:
        return ""
    parts = []
    for path in files:
        real = os.path.expanduser(os.path.expandvars(path))
        parts.append(f"{path} ({'exists' if os.path.exists(real) else 'missing'})")
    return "The command waits on: " + ", ".join(parts) + ". "


def describe(session: Any, idle: float, now: Optional[float] = None) -> str:
    now = time.time() if now is None else now
    ran = now - float(getattr(session, "started_at", 0) or now)
    return (f"`{str(session.command)[:300]}` ({session.id}) has been idle for {_ago(idle)} (no output, next to no CPU) "
            f"and has run for {_ago(ran)}. {_files_line(session.command)}")


def warning(session: Any, now: Optional[float] = None) -> Optional[str]:
    """The ``stall_warning`` line of a poll or list entry, or None."""
    idle = idle_seconds(session, now)
    if idle is None:
        return None
    return describe(session, idle, now) + "Check whether what it waits on is still running, or kill it."


def claim(session: Any, now: Optional[float] = None) -> Optional[str]:
    """The wake text for a stalled job, once per stall (None while it moves, is below the threshold, or was told)."""
    now = time.time() if now is None else now
    idle = idle_seconds(session, now)
    if idle is None:
        return None
    with session._lock:
        state = session._stall
        if state is None or state.notified:
            return None
        state.notified = True
    return (describe(session, idle, now) + "Check the process that should produce what it waits on, or kill the job "
            "with process_manage(action='kill'). It is still running; Hermes did not stop it.")
