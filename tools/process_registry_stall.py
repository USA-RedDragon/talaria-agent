"""Stall detection for background jobs an agent is waiting on.

A job that prints nothing and uses next to no CPU for a set time is stalled: an ``until [ -f X ]`` loop whose producer
died waits forever, and a subagent that handed it off with ``resume_on_exit`` showed "waiting" for hours. Each running
job is sampled for output growth (``total_output_chars``) and, where it can be read, the CPU time of its process tree.
After ``terminal.stall_wake_minutes`` (default 20, 0 = off) without either, the owner of a handed-off or watched job is
woken once with the job's command, how long it has been idle and has run, and the files its command waits on. Output or
CPU resuming re-arms it, so the next stall wakes again. Nothing is ever killed. ``process_manage`` poll and list carry
the same facts as a ``stall_warning`` line.

CPU time is read from ``/proc`` for processes this host spawned. A job on a device or another non-local backend runs
elsewhere, so its CPU cannot be read: it is judged by its output alone (no output for the same time), and the wake says
so. Where ``/proc`` is missing (other platforms) a local job is not judged by idleness: a compile with no output must
not be woken for.

A second, CPU-blind limit catches a polling loop with no deadline: a job that prints nothing for
``terminal.stall_quiet_wake_minutes`` (default 120, 0 = off) wakes its owner once however busy it is, with the command
and how long it has run. Only output re-arms it.
"""

from __future__ import annotations

import os
import re
import threading
import time
from dataclasses import dataclass
from typing import Any, Optional

DEFAULT_STALL_MINUTES = 20.0
DEFAULT_QUIET_MINUTES = 120.0
SAMPLE_SECONDS = 5.0      # a job is sampled at most this often
CPU_WINDOW_SECONDS = 5.0  # CPU use is judged over at least this much wall time (clock ticks are 10 ms)
TICK_SECONDS = 10.0       # the registry's stall thread
BUSY_CPU_FRACTION = 0.05  # more than 5% of one core over a window is work, not waiting
TABLE_SECONDS = 1.0       # the /proc table of every process is read at most this often, shared by every job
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


def quiet_threshold_seconds() -> float:
    """``terminal.stall_quiet_wake_minutes`` in seconds; 0 turns the long-quiet wake off."""
    try:
        from hermes_cli.config import cfg_get, read_raw_config
        value = cfg_get(read_raw_config(), "terminal", "stall_quiet_wake_minutes")
        minutes = DEFAULT_QUIET_MINUTES if value is None else float(value)
    except Exception:
        minutes = DEFAULT_QUIET_MINUTES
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


@dataclass
class _ProcTable:
    taken_at: float
    ticks: dict[int, int]
    children: dict[int, list[int]]
    groups: dict[str, list[int]]


_TABLE_LOCK = threading.Lock()
_table: Optional[_ProcTable] = None


def _scan() -> Optional[_ProcTable]:
    try:
        names = [n for n in os.listdir("/proc") if n.isdigit()]
    except OSError:
        return None
    ticks: dict[int, int] = {}
    children: dict[int, list[int]] = {}
    groups: dict[str, list[int]] = {}
    for name in names:
        try:
            handle = os.open(f"/proc/{name}/stat", os.O_RDONLY)
        except OSError:
            continue
        try:
            raw = os.read(handle, 4096)
        except OSError:
            continue
        finally:
            os.close(handle)
        fields = raw[raw.rfind(b")") + 2:].split()
        if len(fields) < 15:
            continue
        pid = int(name)
        ticks[pid] = int(fields[11]) + int(fields[12]) + int(fields[13]) + int(fields[14])  # utime stime cutime cstime
        children.setdefault(int(fields[1]), []).append(pid)
        groups.setdefault(fields[2].decode(), []).append(pid)
    return _ProcTable(time.monotonic(), ticks, children, groups)


def _proc_table(pid: int) -> Optional[_ProcTable]:
    """The table of every process, shared by all callers and read again at most every TABLE_SECONDS, or at once when
    ``pid`` started after the last read."""
    global _table
    table = _table
    if table is not None and time.monotonic() - table.taken_at < TABLE_SECONDS and pid in table.ticks:
        return table
    with _TABLE_LOCK:
        table = _table
        if table is None or time.monotonic() - table.taken_at >= TABLE_SECONDS or pid not in table.ticks:
            table = _table = _scan()
        return table


def _forget_snapshot() -> None:
    global _table
    with _TABLE_LOCK:
        _table = None


def tree_cpu_seconds(pid: Optional[int]) -> Optional[float]:
    """CPU time (user + system, reaped children included) of ``pid`` and everything below it or in its process group;
    None when it cannot be read."""
    read = tree_cpu_read(pid)
    return None if read is None else read[0]


def tree_cpu_read(pid: Optional[int]) -> Optional[tuple[float, float]]:
    """``tree_cpu_seconds`` and how many seconds ago the shared table it came from was read."""
    if not pid or not os.path.isdir("/proc/self"):
        return None
    root = _stat_fields(pid)
    if root is None:
        return None
    table = _proc_table(pid)
    if table is None or pid not in table.ticks:
        return None
    members = {pid}
    pending = [pid]
    while pending:
        for child in table.children.get(pending.pop(), []):
            if child not in members:
                members.add(child)
                pending.append(child)
    members.update(table.groups.get(root[2], []))
    age = max(time.monotonic() - table.taken_at, 0.0)
    return sum(table.ticks[member] for member in members) / _CLK_TCK, age


@dataclass
class StallState:
    sampled_at: float
    output: int
    cpu: Optional[float]
    window_at: float
    window_cpu: Optional[float]
    progress_at: float
    notified: bool = False
    output_at: float = 0.0          # when the output last grew (the job's start until it prints)
    quiet_notified: bool = False    # the long-quiet wake went out; only output re-arms it
    idle_judged: bool = True        # False: CPU unreadable on this host, so idleness proves nothing


def _local(session: Any) -> bool:
    return (getattr(session, "pid_scope", "host") == "host" and getattr(session, "pid", None)
            and getattr(session, "env_ref", None) is None and not getattr(session, "detached", False)
            and not getattr(session, "exited", False))


def _judged(session: Any) -> bool:
    """A running job whose output this registry sees: a local process, a sandbox or device job whose log a poller
    reads, or a process handle a backend provided."""
    if getattr(session, "exited", False) or getattr(session, "handed_off", False):
        return False
    if _local(session) or getattr(session, "env_ref", None) is not None:
        return True
    return getattr(session, "process", None) is not None and not getattr(session, "detached", False)


def sample(session: Any, now: Optional[float] = None) -> Optional[StallState]:
    """Look at the job: output growth and CPU time since the last look move its progress mark. None when the job
    cannot be judged (exited, output not seen here)."""
    if not _judged(session):
        return None
    now = time.time() if now is None else now
    local = bool(_local(session))
    with session._lock:
        state = session._stall
        if state is not None and now - state.sampled_at < SAMPLE_SECONDS:
            return state
        output = int(session.total_output_chars)
        read = tree_cpu_read(session.pid) if local else None
        cpu, cpu_at = (None, now) if read is None else (read[0], now - read[1])
        # A remote job is judged by output alone; a local one only when /proc gave its CPU.
        judged = cpu is not None or not local
        if state is None:
            session._stall = StallState(now, output, cpu, cpu_at, cpu, now, output_at=now, idle_judged=judged)
            return session._stall
        state.sampled_at = now
        state.idle_judged = judged
        if output != state.output:
            state.output = output
            state.progress_at, state.window_at, state.window_cpu, state.output_at = now, cpu_at, cpu, now
            state.quiet_notified = False
        elif cpu is not None and cpu_at - state.window_at >= CPU_WINDOW_SECONDS:
            busy = cpu - (state.window_cpu or 0.0) > BUSY_CPU_FRACTION * (cpu_at - state.window_at)
            state.window_at, state.window_cpu = cpu_at, cpu
            if busy:
                state.progress_at = now
        if state.progress_at == now:
            state.notified = False  # it moved: the next stall wakes again
        state.cpu = cpu
        return state


@dataclass
class Verdict:
    kind: str       # "idle": no output and no CPU, or no output where CPU is unreadable; "quiet": no output for hours
    seconds: float  # how long without what the kind names
    cpu_blind: bool


def verdict(session: Any, now: Optional[float] = None) -> Optional[Verdict]:
    """Why the job counts as stalled now, or None."""
    now = time.time() if now is None else now
    state = sample(session, now)
    if state is None:
        return None
    blind = state.cpu is None
    threshold = stall_threshold_seconds()
    if threshold > 0 and state.idle_judged and now - state.progress_at >= threshold:
        return Verdict("idle", now - state.progress_at, blind)
    quiet = quiet_threshold_seconds()
    if quiet > 0 and now - state.output_at >= quiet:
        return Verdict("quiet", now - state.output_at, blind)
    return None


def idle_seconds(session: Any, now: Optional[float] = None) -> Optional[float]:
    """Seconds without output or CPU once past the threshold, else None."""
    found = verdict(session, now)
    return found.seconds if found is not None else None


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


def describe(session: Any, found: Verdict, now: Optional[float] = None) -> str:
    now = time.time() if now is None else now
    ran = now - float(getattr(session, "started_at", 0) or now)
    command = str(session.command)[:300]
    if found.kind == "quiet":
        return (f"`{command}` ({session.id}) has printed nothing for {_ago(found.seconds)}, busy or not, and has run "
                f"for {_ago(ran)}. A loop that polls with no deadline looks like this: give it one, or check that "
                f"what it waits for can still happen. {_files_line(session.command)}")
    why = ("no output; its CPU cannot be seen from here, as it runs on another machine"
           if found.cpu_blind else "no output, next to no CPU")
    return (f"`{command}` ({session.id}) has been idle for {_ago(found.seconds)} ({why}) and has run for "
            f"{_ago(ran)}. {_files_line(session.command)}")


def warning(session: Any, now: Optional[float] = None) -> Optional[str]:
    """The ``stall_warning`` line of a poll or list entry, or None."""
    found = verdict(session, now)
    if found is None:
        return None
    return describe(session, found, now) + "Check whether what it waits on is still running, or kill it."


def claim(session: Any, now: Optional[float] = None) -> Optional[str]:
    """The wake text for a stalled job, once per stall (None while it moves, is below the threshold, or was told)."""
    now = time.time() if now is None else now
    found = verdict(session, now)
    if found is None:
        return None
    with session._lock:
        state = session._stall
        if state is None:
            return None
        if found.kind == "quiet":
            if state.quiet_notified:
                return None
            state.quiet_notified = True
        else:
            if state.notified:
                return None
            state.notified = True
    return (describe(session, found, now) + "Check the process that should produce what it waits on, or kill the job "
            "with process_manage(action='kill'). It is still running; Hermes did not stop it.")
