"""Work a background job's process tree has done, read from ``/proc`` where the job runs.

A job that prints nothing can still be working (a recording that writes its trace when it exits, a long
build). Its tree's CPU time and written bytes tell it from ``sleep``, ``tail -f /dev/null`` or an idle watcher
loop, which use essentially none. The goal watcher compares two reads (``moved``). No command text is looked at.

A job on a device or sandbox is read through its environment's ``execute`` (one dump of ``/proc`` files,
parsed here); a local one reads ``/proc`` directly. Blocking I/O: call it from a worker thread.
"""

from __future__ import annotations

import logging
import os
from typing import Any, Optional

logger = logging.getLogger(__name__)

# CPU milliseconds and written bytes the tree must add between two looks to count as working: above what
# an idle watcher loop's forks and a log flush cost, far below any recording or build.
CPU_FLOOR_MS = 100
WRITE_FLOOR_BYTES = 64 * 1024

# One round trip: every process's stat and write_bytes (labelled by path) and the clock tick.
_DUMP = ("grep -H '' /proc/[0-9]*/stat 2>/dev/null; grep -H '^write_bytes' /proc/[0-9]*/io 2>/dev/null; "
         "echo \"clk:$(getconf CLK_TCK 2>/dev/null || echo 100)\"")


def _parse_stat(line: str) -> Optional[tuple[int, int, int, int]]:
    """``(pid, ppid, session, own+children cpu ticks)`` of one stat line.
    The command name may hold spaces and parentheses: fields count from the last ``)``."""
    head, sep, tail = line.rpartition(")")
    if not sep:
        return None
    fields = tail.split()
    try:
        ppid, session = int(fields[1]), int(fields[3])
        ticks = sum(int(fields[i]) for i in (11, 12, 13, 14))  # utime stime cutime cstime
        pid = int(head.split(" ", 1)[0])
    except (IndexError, ValueError):
        return None
    return pid, ppid, session, ticks


def tree_work_from(stats: dict[int, str], writes: dict[int, int], root: int, clk: int) -> Optional[tuple[int, int]]:
    """``(cpu_ms, write_bytes)`` summed over ``root`` and its descendants (a session ``root`` leads too);
    None when ``root`` is not in ``stats``. Time of descendants that exited sits in their parents' children
    totals, so it still counts."""
    procs = {}
    for line in stats.values():
        parsed = _parse_stat(line)
        if parsed:
            procs[parsed[0]] = parsed
    if root not in procs:
        return None
    members = {root}
    leader = procs[root][2] == root
    grew = True
    while grew:
        grew = False
        for pid, ppid, session, _ticks in procs.values():
            if pid not in members and (ppid in members or (leader and session == root)):
                members.add(pid)
                grew = True
    ticks = sum(procs[p][3] for p in members)
    return ticks * 1000 // max(1, clk), sum(writes.get(p, 0) for p in members)


def _local_tree_work(pid: int) -> Optional[tuple[int, int]]:
    stats: dict[int, str] = {}
    writes: dict[int, int] = {}
    try:
        names = [n for n in os.listdir("/proc") if n.isdigit()]
    except OSError:
        return None
    for name in names:
        try:
            with open(f"/proc/{name}/stat", encoding="utf-8", errors="replace") as fh:
                stats[int(name)] = fh.read()
        except OSError:
            continue
        try:
            with open(f"/proc/{name}/io", encoding="utf-8") as fh:
                for row in fh:
                    if row.startswith("write_bytes:"):
                        writes[int(name)] = int(row.split()[1])
        except (OSError, ValueError, IndexError):
            continue
    try:
        clk = os.sysconf("SC_CLK_TCK")
    except (ValueError, OSError):
        clk = 100
    return tree_work_from(stats, writes, pid, clk)


def parse_dump(raw: str) -> tuple[dict[int, str], dict[int, int], int]:
    """The ``_DUMP`` output as ``(stats, write_bytes, clk)``."""
    stats: dict[int, str] = {}
    writes: dict[int, int] = {}
    clk = 100
    for row in (raw or "").splitlines():
        if row.startswith("clk:"):
            try:
                clk = int(row[4:])
            except ValueError:
                pass
            continue
        path, _, body = row.partition(":")
        parts = path.split("/")
        if len(parts) != 4 or parts[1] != "proc" or not parts[2].isdigit():
            continue
        pid = int(parts[2])
        if parts[3] == "stat":
            stats[pid] = body
        elif parts[3] == "io":
            try:
                writes[pid] = int(body.split(":")[-1].split()[0])
            except (ValueError, IndexError):
                continue
    return stats, writes, clk


def tree_work(session: Any) -> Optional[tuple[int, int]]:
    """``(cpu_ms, write_bytes)`` of a registry session's process tree where it runs; None when it cannot be
    read (no pid, a platform without ``/proc``, a backend that did not answer): unknown is not progress.
    Every unknown says why at INFO, so a job that is never seen to work can be told from one that does not."""
    pid = getattr(session, "pid", None)
    if not pid or getattr(session, "exited", False):
        return None
    env = getattr(session, "env_ref", None)
    try:
        if env is not None:
            reply = env.execute(_DUMP, cwd="/", timeout=10, rewrite_compound_background=False)
            raw = str((reply or {}).get("output", "") or "")
            stats, writes, clk = parse_dump(raw)
            work = tree_work_from(stats, writes, int(pid), clk)
            if work is None:
                logger.info("process tree work unknown for pid %s: it is not in the dump (%d processes, %d chars, "
                            "returncode %s, starts %r)", pid, len(stats), len(raw), (reply or {}).get("returncode"),
                            raw[:160])
            return work
        work = _local_tree_work(int(pid))
        if work is None:
            logger.info("process tree work unknown for pid %s: not in this host's /proc", pid)
        return work
    except Exception as exc:  # health: allow BLE001 -- an unreadable job is unknown, never a reason to fail the scan
        logger.info("process tree work unknown for pid %s: %s: %s", pid, type(exc).__name__, exc)
        return None


def moved(before: Optional[tuple[int, int]], now: Optional[tuple[int, int]]) -> bool:
    """Whether the tree did work between two reads: CPU or written bytes grew past the noise floor.
    An unread side is unknown, not work."""
    if before is None or now is None:
        return False
    return now[0] - before[0] > CPU_FLOOR_MS or now[1] - before[1] > WRITE_FLOOR_BYTES
