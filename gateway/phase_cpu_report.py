"""Gateway phase CPU reporting: ``phase-cpu.json`` and the ``phase cpu`` INFO line.

The JSON holds the latest reporting window and cumulative process-lifetime counters;
those counters start over on restart. On Linux, CPU includes open scopes at the
same cut as process_cpu_ns; wall and visit counts post on completion. If reading
individual clocks straddles that cut, process_cpu_ns.cut bounds the CPU spent
between the clock reads and process_cpu_ns.pending shows CPU held for
the next window, not dropped or added to process time. The previous file remains until the new
owner's first 300-second report. A released restart carrier still logs its windows
but no longer publishes the shared file. The gc section measures pauses overlapping
any interrupted phase. Dispatch, turn_other and request_details break down existing
parents; their CPU and wall times are not additive. Request counts are stage visits,
not calls. request_cache holds outcome counts, including partial hits and bypasses.
SDK serialization and compression belong to send. Receive excludes separately timed
fanout, restart frame writes, post-response persistence and usage accounting.
"""

from __future__ import annotations

import asyncio
import json
import logging
import os
import tempfile
import time
from datetime import UTC, datetime
from pathlib import Path

from agent.phase_cpu import REQUEST_PHASES, Publication, loop_checkpoint, publication, snapshot
from gateway.runtime_ownership import process_ownership
from hermes_constants import mkdir_under_hermes_home

logger = logging.getLogger(__name__)
REPORT_EVERY_S = 300
_TOP_PHASES = 10


def _window_delta(current, previous):
    return {
        name: {field: value - previous.get(name, {}).get(field, 0) for field, value in entry.items()}
        for name, entry in current.items()
        if entry != previous.get(name)
    }


def _split_dispatch(rows):
    tools = {name: row for name, row in rows.items() if name.startswith("tool.dispatch.")}
    if not tools:
        return rows, tools
    totals = {name: row for name, row in rows.items() if name not in tools}
    totals["tool.dispatch"] = {
        field: sum(row[field] for row in tools.values()) for field in ("cpu_ns", "wall_ns", "count")
    }
    return totals, tools


def _transcript(rows):
    reads = {}
    prefix = 'gateway.rpc.session.transcript.worker.'
    for name, row in rows.items():
        if name.startswith(prefix):
            kind, field = name[len(prefix):].split('.', 1)
            reads.setdefault(kind, {})[field] = row['count']
    return reads


def _split_details(rows):
    totals, dispatch = _split_dispatch(rows)
    turns = {name: row for name, row in totals.items() if name.startswith("turn.other.")}
    collections = {name: row for name, row in totals.items() if name.startswith("gc.")}
    prefixes = tuple(name + "." for name in REQUEST_PHASES)
    details = {name: row for name, row in totals.items() if name.startswith(prefixes)}
    cache = {name.removeprefix("request_cache."): row["count"] for name, row in totals.items()
             if name.startswith("request_cache.")}
    phases = {name: row for name, row in totals.items()
              if name not in turns and name not in collections and name not in details
              and not name.startswith(("request_cache.", "gateway.rpc.session.transcript.worker.",
                                       "diagnostic.revision_views."))}
    return phases, dispatch, turns, collections, details, cache


def _carry_skew(current, delta, phases, dispatch, excess):
    """Defer clock-read skew proportionally; raw counters retain every nanosecond."""
    def defer(names, pending):
        names = [key for key in names if delta[key]["cpu_ns"] > 0]
        remaining = sum(delta[key]["cpu_ns"] for key in names)
        for key in names:
            if not pending or remaining <= 0:
                break
            row = delta[key]
            amount = pending * row["cpu_ns"] // remaining
            remaining -= row["cpu_ns"]
            pending -= amount
            row["cpu_ns"] -= amount
            current[key]["cpu_ns"] -= amount
            if amount and (key == "turn.other" or key in REQUEST_PHASES):
                defer([part for part in delta if part.startswith(key + ".")], amount)

    names = [name for name in phases if name != "tool.dispatch" or not dispatch]
    defer(names + list(dispatch), excess)


def _top_summary(window):
    top = sorted(window, key=lambda name: (-window[name]["cpu_ns"], name))[:_TOP_PHASES]
    return " ".join(f"{name} ({window[name]['cpu_ns'] / 1e6:.3f}ms/{window[name]['count']})"
                    for name in top) or "idle"


def _publish(logs_dir: Path, payload: dict) -> None:
    target = logs_dir / "phase-cpu.json"
    mkdir_under_hermes_home(logs_dir)
    fd, name = tempfile.mkstemp(dir=logs_dir, prefix=".phase-cpu-", suffix=".tmp")
    staged = Path(name)
    try:
        with os.fdopen(fd, "w", encoding="utf-8") as stream:
            json.dump(payload, stream, indent=2, sort_keys=True)
            stream.write("\n")
        process_ownership.replace_if_owned(logs_dir.parent, staged, target)
    finally:
        staged.unlink(missing_ok=True)


def write_window(logs_dir: Path, previous: dict[str, dict[str, int]], window_s: float) -> dict[str, dict[str, int]]:
    current = publication()
    process_cpu = current.process_cpu_ns
    process_delta = process_cpu - getattr(previous, "process_cpu_ns", 0)
    if isinstance(previous, Publication):
        window_s = current.sampled_at - previous.sampled_at
    delta = _window_delta(current, previous)
    window, dispatch, turns, collections, details, cache = _split_details(delta)
    excess = max(0, sum(row["cpu_ns"] for row in window.values()) - process_delta)
    if excess:
        _carry_skew(current, delta, window, dispatch, excess)
        window, dispatch, turns, collections, details, cache = _split_details(delta)
    logger.info("phase cpu (last %.0fs): %s", window_s, _top_summary(window))
    if dispatch:
        logger.info("dispatch cpu (last %.0fs): %s", window_s, _top_summary(dispatch))
    if process_ownership.owns(logs_dir.parent):
        lifetime, all_dispatch, all_turns, all_collections, all_details, all_cache = _split_details(current)
        try:
            payload = {
                "generated_at": datetime.fromtimestamp(current.wall_time, UTC).isoformat(),
                "process_cpu_ns": {
                    "lifetime": process_cpu, "window": process_delta, "pending": excess,
                    "cut": current.cut_cpu_ns,
                },
                "window_s": window_s,
                "transcript": {"window": _transcript(delta), "lifetime": _transcript(current)},
                "window": window,
                "lifetime": lifetime,
                "dispatch": {"window": dispatch, "lifetime": all_dispatch},
                "turn_other": {"window": turns, "lifetime": all_turns},
                "gc": {"window": collections, "lifetime": all_collections},
                "request_details": {"window": details, "lifetime": all_details},
                "request_cache": {"window": cache, "lifetime": all_cache},
            }
            mode = os.getenv('TALARIA_REVISION_VIEWS')
            if mode in ('shadow', 'on'):
                from gateway.revision_view_metrics import totals
                payload['revision_views'] = {
                    'mode': mode, 'window': totals(delta, mode), 'lifetime': totals(current, mode),
                }
            _publish(logs_dir, payload)
        except OSError:
            logger.debug("phase cpu snapshot not written", exc_info=True)
    return current


def log_carry_completion(previous: dict[str, dict[str, int]], started: float) -> None:
    current = {name: entry for name, entry in snapshot().items()
               if name == "gateway.restart_carry" or name.startswith("gateway.restart_carry.")}
    logger.info("phase cpu (restart carry %.1fs): %s", time.monotonic() - started,
                _top_summary(_window_delta(current, previous)))


def _sample_window(logs_dir, previous, started):
    sampled = time.monotonic()
    return write_window(logs_dir, previous, sampled - started), sampled


async def report_periodically(logs_dir: Path, *, interval_s: float = REPORT_EVERY_S) -> None:
    loop = asyncio.get_running_loop()
    loop_checkpoint(loop)
    previous = await asyncio.to_thread(publication)
    started = previous.sampled_at
    while True:
        await asyncio.sleep(max(0.0, started + interval_s - time.monotonic()))
        loop_checkpoint(loop)
        previous, started = await asyncio.to_thread(_sample_window, logs_dir, previous, started)
