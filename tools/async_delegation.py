#!/usr/bin/env python3
"""Async (background) delegation registry behind ``delegate_task(background=true)``.

The parent dispatches a subagent on a module-level daemon executor and returns a handle
immediately. On completion a ``type="async_delegation"`` event (self-contained task-source
block) is pushed onto the SHARED ``process_registry.completion_queue`` the CLI/gateway drain
while idle, so results surface as a NEW turn (never mid-turn) and inherit its de-dup and
crash-recovery wiring. Only the async lifecycle lives here; the child run is an injected ``runner``."""

from __future__ import annotations

import collections
import contextlib
import contextvars
import itertools
import json
import logging
import os
import threading
import time
import uuid
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
from typing import Any, Callable, Dict, Iterable, List, Optional

from hermes_constants import get_hermes_home, hermes_home_key
from persistence.core.context import delegated_work
from persistence.authority.coordination import (
    DELEGATION_CLAIM_STALE_SECONDS, DELEGATION_MAX_DELIVERY_ATTEMPTS, DELEGATION_ORPHAN_STALE_SECONDS,
    DELEGATION_REPLAY_MAX_AGE_SECONDS, OwnerStamp,
)
from tools.daemon_pool import DaemonThreadPoolExecutor
from tools.thread_context import propagate_context_to_thread
from tools.async_delegation_worker import worker_ledger, require_ledger_owner
from tools.delegate_tool_progress import SUBAGENT_FAILURE_STATUSES
from tools.delegation_redaction import redact_child_result, redact_completion_event

logger = logging.getLogger(__name__)

# ── Module-level state ──────────────────────────────────────────────────────
# Persistent daemon executor (never a `with ThreadPoolExecutor()` block, which
# would join on exit and defeat async); daemon workers can't hang a hard exit.
_executor: Optional[ThreadPoolExecutor] = None
_executor_lock = threading.Lock()
_executor_max_workers: int = 0

_records_lock = threading.Lock()
# delegation_id -> record dict; kept for the run plus a short completed tail.
_records: dict[str, dict[str, Any]] = {}
# A closed session's token -> the (field, value) selectors a new dispatch is refused for (``refuse_for_session``),
# and each selector -> the tokens refusing it, so a dispatch checks its own selectors, not every fence.
_refused: dict[Any, frozenset] = {}
_refused_by: dict[tuple, set] = {}
_FENCED_FIELDS = ("session_key", "parent_session_id")

_DEFAULT_MAX_ASYNC_CHILDREN = 3
# Completed records retained (in memory and in the ledger) for status queries.
_MAX_RETAINED_COMPLETED = 50
# Cap retried deliveries so an unroutable row converges to terminal 'dropped'.
_MAX_DELIVERY_ATTEMPTS = DELEGATION_MAX_DELIVERY_ATTEMPTS
# Pending completions older than this are dropped on restart replay instead of
# re-run as a full-context turn; 48h keeps weekend results deliverable.
_MAX_COMPLETION_REPLAY_AGE_S = DELEGATION_REPLAY_MAX_AGE_SECONDS
# A delivery claim older than this is abandoned and may be re-claimed.
_CLAIM_LEASE_S = DELEGATION_CLAIM_STALE_SECONDS
_DB_LOCK = threading.Lock()

# ── Orphaned-completion sweep ────────────────────────────────────────────────
# Startup replay runs once per process, so a completion whose owner died while THIS process was
# already running (a desktop reload) would wait for the next restart (#97202). Delivery loops (gateway
# watcher, TUI poller) sweep each home they serve at most once per interval.
ORPHAN_SWEEP_INTERVAL_S = 30.0
# Idle time before a dead owner's pending row is re-offered; keeps the sweep off a row just touched.
_ORPHAN_STALE_S = DELEGATION_ORPHAN_STALE_SECONDS
_orphan_lock = threading.Lock()
# (home key, delegation_id) put on this process's queue by replay or sweep and not re-offered while
# that copy is alive. A consumer that discards its copy with the row still pending hands it back
# (``return_completion_offer``); the delivery claim stays the only thing that settles the row.
_offered: set = set()
# Delegation ids this process first offered from its startup replay. Their copies carry
# ``startup_replay`` on the sweep's later re-offers too, so a refused one stays gated.
_startup_replayed: set = set()
_last_orphan_sweep: dict[str, float] = {}
# (home key, delegation_id) -> when the sweep last re-offered a lost copy. A consumer that keeps
# handing the copy back would otherwise be re-offered every tick: re-offering touches no ledger
# column, so each re-offer gets its own ``_CLAIM_LEASE_S`` here, and only the first one warns.
_reoffered_at: dict[tuple[str, str], float] = {}
# delegation_id -> number of copies a consumer holds off-queue (``mark_copy_held``). The sweep counts
# them as live alongside the queued ones, so it never adds a duplicate beside a held copy.
_held_copies: collections.Counter = collections.Counter()
_held_lock = threading.Lock()  # taken after a queue's mutex, never before

# ── Stale-delegation detection (progress-based, on by default) ──────────────
# A runner wedged before returning never reaches its finalizer, so it would show
# "dispatched" forever. No wall-clock timeout (heavy work must never be killed for
# taking long): one monitor thread samples per-dispatch PROGRESS via an injected
# ``progress_fn``; a frozen child is interrupted, given a grace window to unwind via
# the normal finalize path, and only force-finalized (terminal ``stalled`` event) if
# it never returns. Thresholds mirror delegate_tool's sync heartbeat monitor.
_STALE_CHECK_INTERVAL = 30.0
_STALE_IDLE_SECONDS = 450.0
_STALE_IN_TOOL_SECONDS = 1200.0
_STALL_GRACE_SECONDS = 120.0


class StallHold:
    """Held while an adopted unit waits to run on this gateway (for its admission slot or its children's rebuild):
    the stall clock stands still while any hold is open and starts again when the last one closes."""

    def __init__(self, record: dict[str, Any]):
        self._record, self._open = record, 0

    def held(self) -> bool:
        return self._open > 0

    def __enter__(self) -> StallHold:
        with _records_lock:
            self._open += 1
        return self

    def __exit__(self, *exc: object) -> None:
        with _records_lock:
            self._open -= 1
            if not self._open:
                self._record["_progress_ts"] = time.time()


_monitor_lock = threading.Lock()
_monitor_thread: Optional[threading.Thread] = None
_monitor_stop = threading.Event()

# "queued" (delegation.at_capacity: queue): admitted while the pool was full, waiting for a slot. Live work that
# holds no slot: it starts (``_start_queued``) when a slot frees, oldest first.
_LIVE_STATES = {"queued", "running", "stalling", "finalizing"}
_ACTIVE_STATES = ("running", "stalling")
_STOPPABLE_STATES = (*_ACTIVE_STATES, "queued")
_queue_seq = itertools.count()


def _chat_of(record: dict[str, Any]) -> str:
    """The chat a unit counts against under ``delegation.at_capacity: queue``: its routing key (stable across the
    chat's compression rotations), else the dispatching session. Only top-level delegations reach this pool (a
    subagent's own children run inside it), so a chat's whole spawn tree counts here through its root."""
    return str(record.get("session_key") or record.get("parent_session_id") or "")


def _capacity_blocked(record: dict[str, Any], records, cap: int, total_cap: int) -> Optional[str]:
    """Why ``record`` cannot take a slot now: "chat" (its chat runs ``cap`` units), "total" (the process runs
    ``total_cap``), or None. A unit whose call already holds a slot (``slot_key``) always fits."""
    slots = {r.get("slot_key") or r["delegation_id"]: _chat_of(r) for r in records if r.get("status") in _ACTIVE_STATES}
    if record["slot_key"] in slots:
        return None
    chat = _chat_of(record)
    if sum(1 for owner in slots.values() if owner == chat) >= max(1, cap):
        return "chat"
    if total_cap > 0 and len(slots) >= total_cap:
        return "total"
    return None
# Routing origin persisted at dispatch so a restart-recovered completion can
# reconstruct a full SessionSource (scope_id drives relay tenant egress).
_ROUTING_KEYS = ("scope_id", "user_id", "user_name")
# Structured stall metadata — additive, present only on stall finalizations.
_STALL_META_KEYS = ("stalled_after_quiet_seconds", "stall_threshold_seconds", "stall_phase", "stall_grace_seconds")
# Private stall bookkeeping on the record -> public field in list_async_delegations().
_STALL_FIELD_MAP = (("_stall_quiet_seconds", "stalled_after_quiet_seconds"),
                    ("_stall_threshold_seconds", "stall_threshold_seconds"), ("_stall_in_tool", "stall_in_tool"))


# ── Durable ledger (the profile store's async_delegations) ──────────────────
def _scope():
    from persistence_assembly import profile_scope
    return profile_scope()


def _ledger_exists():
    """Whether the ledger's store exists yet; a read or a sweep never creates it."""
    from persistence_assembly import store_exists
    return store_exists(_scope())


def _ledger():
    """A handle on the ledger's store through the profile's registered writer; the caller closes it."""
    from agent.runtime_session_store import WorkerPersistenceError, is_worker_process
    if is_worker_process():
        raise WorkerPersistenceError('worker_delegation_ledger_unavailable')
    from persistence_assembly import open_persistence
    return open_persistence(_scope())


def _ledger_reader():
    """A read-only handle on the ledger's store, which opens no store writer; the caller closes it."""
    from persistence_assembly import open_persistence_reader
    return open_persistence_reader(_scope().profile_dir)


def _capture_routing_origin() -> dict[str, Any]:
    """Snapshot scope_id/user_id/user_name on the PARENT thread (the daemon worker
    has no contextvars) so a restart-replayed completion can rebuild a SessionSource.
    Best-effort: empty values are omitted."""
    try:
        from gateway.session_context import get_session_env
        return {k: v for k in _ROUTING_KEYS if (v := get_session_env(f"HERMES_SESSION_{k.upper()}", ""))}
    except Exception:
        return {}


def _persist_dispatch(record: dict[str, Any]) -> None:
    if remote := worker_ledger():
        return remote.dispatch(record)
    try:
        from gateway.status import get_process_start_time
        owner_started_at = get_process_start_time(os.getpid())
    except Exception:
        owner_started_at = None
    task_payload = {
        key: record.get(key)
        for key in ("goal", "goals", "context", "toolsets", "role", "model", "is_batch", "task_indexes", "task_transcripts",
                    "handoff", *_ROUTING_KEYS)
        if key in record}
    try:  # where the children's terminals started; lets recovery add a git-state hint
        task_payload["owner_cwd"] = os.getcwd()
    except OSError:
        pass
    with _DB_LOCK, _ledger() as store:
        store.coordination.record_delegation_dispatch(
            delegation_id=record["delegation_id"], origin_session=record.get("session_key", ""),
            origin_ui_session_id=record.get("origin_ui_session_id", ""),
            parent_session_id=record.get("parent_session_id"), dispatched_at=record["dispatched_at"],
            owner=OwnerStamp(pid=os.getpid(), started_at=owner_started_at), task=task_payload,
            origin_session_id=record.get("origin_session_id", ""))
    _prune_durable_records()


def _prune_durable_records() -> None:
    """Bound terminal history, preferring delivered records for deletion."""
    require_ledger_owner()
    with _DB_LOCK, _ledger() as store:
        store.coordination.prune_delegation_ledger()


def _persist_completion(event: dict[str, Any], result: dict[str, Any], *, delivery: str = "pending") -> None:
    """*delivery* ``delivered``: a unit whose every child waits on a promised automatic resume is recorded but never
    offered (restart recovery must not resurrect it)."""
    event, result = redact_completion_event(event), redact_child_result(result)
    if remote := worker_ledger():
        return remote.complete(event, result, delivery)
    with _DB_LOCK, _ledger() as store:
        store.coordination.record_delegation_completion(
            delegation_id=event["delegation_id"], state=event.get("status", "completed"),
            completed_at=event.get("completed_at", time.time()), event=event, result=result, delivery=delivery)


def record_unit_child(delegation_id: str, entry: dict[str, Any]) -> None:
    """Durably record ONE finished child of a still-running multi-child unit on the unit's own row, so a crash before
    the unit joins loses only the children that had not finished. Stored in ``result_json`` (overwritten by the real
    result at finalize); ``recover_abandoned_delegations`` replays it. Best-effort: a failed write costs recovery
    fidelity, never the live result."""
    entry = redact_child_result(entry)
    with _records_lock:
        record = _records.get(delegation_id)
        if record is not None and record.get("_handoff") and entry.get("status") in _RESUMABLE_STATUSES:
            return  # stopped for a restart handoff: unfinished, the next gateway resumes it
        if isinstance(entry.get("task_index"), int) and record is not None and record.get("status") in _ACTIVE_STATES:
            # a stall or runner crash keeps it (``_keep_finished_children``)
            record.setdefault("_finished_children", {})[entry["task_index"]] = entry
    if remote := worker_ledger():
        return remote.child(delegation_id, entry)
    try:
        with _DB_LOCK, _ledger() as store:
            store.coordination.record_unit_child(delegation_id=delegation_id, entry=entry)
    except Exception:
        logger.warning("Async delegation %s: could not record finished child %s", delegation_id, entry.get("task_index"), exc_info=True)


def _recovered_results(task: dict[str, Any], stored: Any, error: str) -> Optional[list[dict[str, Any]]]:
    """Per-task results for an abandoned unit: recorded children as they finished, the rest ``unknown``."""
    partial = stored if isinstance(stored, dict) else {}
    if not (task.get("is_batch") and partial.get("partial") and partial.get("results")):
        return None
    recorded = {r["task_index"]: r for r in partial["results"] if isinstance(r.get("task_index"), int)}
    indexes = task.get("task_indexes") or list(range(len(task.get("goals") or [])))
    return [recorded.get(i) or {"task_index": i, "status": "unknown", "summary": None, "error": error} for i in indexes]


def _owner_liveness() -> Optional[Callable[[Any, Any], bool]]:
    """``alive(owner_pid, owner_started_at)`` over the shared drift-tolerant start-time comparator,
    or None when the liveness probes cannot be imported."""
    try:
        from gateway.status import _pid_exists, get_process_start_time, start_time_fingerprints_match
    except Exception:
        return None

    def alive(pid, started) -> bool:
        return bool(pid) and _pid_exists(int(pid)) and (
            started is None or start_time_fingerprints_match(started, get_process_start_time(int(pid)) or 0))
    return alive


def _live_carrier_pid() -> Optional[int]:
    """``gateway.restart_turn_handoff_per_turn``: the pid of the previous gateway while it still carries its turns.
    It may run in another pod whose pids this process cannot see, so its units are not read as abandoned."""
    try:
        from gateway.turn_carry import live_carrier_pid
        return live_carrier_pid(get_hermes_home())
    except Exception:
        return None


def recover_abandoned_delegations() -> int:
    """Classify records whose owning process disappeared as outcome unknown; children a multi-child unit had already
    recorded (``record_unit_child``) are replayed with their real results."""
    require_ledger_owner()
    alive = _owner_liveness()
    if alive is None:
        return 0
    # gateway.restart_turn_handoff_per_turn: a carrier that released the profile but still runs its turns keeps
    # its units (a subagent waiting on its process included): they are not abandoned.
    carrier = _live_carrier_pid()
    if carrier is not None:
        owner_alive = alive
        alive = lambda pid, started: owner_alive(pid, started) or pid == carrier
    if not _ledger_exists():
        return 0  # nothing to recover; a recovery must not create the ledger
    from tools.delegate_tool_resumable import _limits, recovered_records, recovery_plan, subagent_recoveries
    # Everything is read and built before the one recovery write (the plan's git probes first, holding no lock); a
    # ledger with nothing abandoned is never opened for writing. The write lands each record and row only while it
    # is still the one read here.
    with _ledger_reader() as reader:
        recovered = recovered_records(recovery_plan(reader.coordination.list_inflight_subagents(), alive))
        recoveries, promised = _recoveries(reader.coordination, alive, recovered)
    if not (recoveries or recovered):
        return 0
    with _DB_LOCK, _ledger() as store:
        count = store.coordination.recover_abandoned_delegations(
            recoveries=recoveries, subagent_recoveries=subagent_recoveries(recovered, promised), limits=_limits())
    # Each lane that died with its owner goes on its parent's plan, so it outlives the summary (todo_lane_ends).
    from tools.todo_lane_ends import note_end
    with contextlib.suppress(Exception), _ledger() as store:
        for sid, (record, _stopped) in recovered.items():
            cause = record.get("stop_cause")
            note_end(store, sid, record, {"status": "interrupted" if cause == "gateway_shutdown" else "unknown"},
                     cause)
    return count


def _recoveries(ledger, alive: Callable[[Any, Any], bool], recovered: dict[str, Any]) -> tuple[list[Any], set[str]]:
    """``(recoveries, promised ids)``: the ``unknown`` outcome of every ``running`` unit whose owner
    is gone, and the subagents among *recovered* the scheduler will report on (``boot_notice``)."""
    from persistence import DelegationId
    from persistence.authority.coordination import DelegationRecovery
    from tools.delegate_tool_resumable import continuable_of
    now = time.time()
    records = {sid: record for sid, (record, _stopped) in recovered.items()}
    recoveries, promised_ids = [], set()
    for row in ledger.list_inflight_delegations():
        if alive(row.owner_pid, row.owner_started_at):
            continue
        delegation_id, last_state = row.delegation_id, row.state
        task = row.task if isinstance(row.task, dict) else {}
        error = "Delegation owner exited before recording a terminal result; outcome unknown."
        recovered_results = _recovered_results(task, row.result, error)
        goals = [g for g in (task.get("goals") or [task.get("goal")]) if g]
        if recovered_results:
            done = sum(1 for r in recovered_results if r.get("status") != "unknown")
            error = (f"Delegation owner exited before the unit finished; {done}/{len(recovered_results)} child "
                     "results were recorded and are included below, the rest are unknown.")
        diagnostics = {"last_known_status": last_state, "task_transcripts": task.get("task_transcripts") or {}}
        # Verbatim transcript tails + a git snapshot of the owner's cwd, so the parent can
        # continue or re-dispatch from the event alone instead of opening files (#116000).
        from tools.async_delegation_recovery_hints import git_state_hint, transcript_tails
        if tails := transcript_tails(diagnostics["task_transcripts"]):
            diagnostics["transcript_tails"] = tails
        if hint := git_state_hint(task.get("owner_cwd")):
            diagnostics["git_state_hint"] = hint
        silent = False
        if continuable := continuable_of(ledger, delegation_id, recovered):
            diagnostics["resumable_subagent_ids"] = continuable
            from tools.delegate_tool_auto_resume import boot_notice
            notice, promised = boot_notice(continuable, records)
            promised_ids.update(promised)
            error += notice or (
                " Its subagents can be continued on their own conversation and worktree: "
                "delegate_task(action='continue', subagent_id=..., message=...); check git state and the "
                "last tool before re-running side effects.")
            n_tasks = len(task.get("task_indexes") or task.get("goals") or [0])
            finished = any(r.get("status") != "unknown" for r in recovered_results or ())
            silent = len(promised) >= n_tasks and not finished  # the scheduler reports each child: no wake
            diagnostics.update({"waiting_to_resume": promised} if silent else {})
        elif goals:
            # No record to continue from: the work is lost unless the parent starts it again. Say what it was.
            shown = "; ".join(" ".join(str(g).split())[:200] for g in goals[:5])
            error += (f" Nothing can continue it, and no subagent is working on it now: re-dispatch the lane "
                      f"(delegate_task with the same goal) unless it is no longer wanted. Goal: {shown}")
        event = {
            "type": "async_delegation", "delegation_id": delegation_id, "session_key": row.origin_session,
            "origin_ui_session_id": row.origin_ui_session_id, "origin_session_id": row.origin_session_id or "",
            "parent_session_id": row.parent_session_id, "goal": task.get("goal", ""), "goals": task.get("goals"),
            "context": task.get("context"), "toolsets": task.get("toolsets"), "role": task.get("role"),
            "model": task.get("model"), "is_batch": bool(task.get("is_batch")),
            "status": "unknown", "summary": None, "error": error, **diagnostics,
            **({"results": recovered_results} if recovered_results else {}),
            "dispatched_at": row.dispatched_at, "completed_at": now,
            **{k: task[k] for k in _ROUTING_KEYS if task.get(k)}}
        result = {"status": "unknown", "summary": None, "error": event["error"], **diagnostics,
                  **({"results": recovered_results} if recovered_results else {})}
        event, result = redact_completion_event(event), redact_child_result(result)
        recoveries.append(DelegationRecovery(
            delegation_id=DelegationId(delegation_id), expected_state=last_state, expected_updated_at=row.updated_at,
            completed_at=now, event=event, result=result, delivery="delivered" if silent else "pending"))
    return recoveries, promised_ids


def restore_undelivered_completions(target_queue) -> int:
    """Enqueue durable pending completions as fresh turns after process start.
    Restored events are stamped ``restored=True`` in memory only: they came from a PREVIOUS
    process, so drains without an ownership filter must leave them for a consumer that can
    prove ownership. Rows older than ``_MAX_COMPLETION_REPLAY_AGE_S`` are terminally dropped
    instead of replaying a turn nobody is waiting on.

    Every restored event is stamped ``restored=True`` (in-memory only — the stamp is added after the durable
    payload is deserialized and is never persisted). Restored events originate from a *previous* process, so
    no consumer in THIS process implicitly owns them: drain paths that run without an ownership filter (the
    legacy single-session behavior) must leave them queued for a consumer that can positively prove
    ownership, otherwise a brand-new session adopts a dead session's delegation results seconds after boot
    (#64484).
    """
    from agent.runtime_session_store import is_worker_process
    if is_worker_process():
        # The ordinary owner restores delivery-only results; a compute import
        # must neither reap that owner's ledger nor steal its delivery queue.
        return 0
    if not _ledger_exists():
        return 0  # nothing to replay; a replay must not create (or migrate) the ledger (#123265)
    recover_abandoned_delegations()
    with _ledger_reader() as reader:
        if not reader.coordination.has_replayable_completions():
            return 0
    with _DB_LOCK, _ledger() as store:
        return _offer_pending(store.coordination.take_replayable_completions(), target_queue, startup=True)


def _offer_pending(completions, target_queue, *, startup: bool = False) -> int:
    """Put each pending completion's event on ``target_queue`` stamped ``restored`` (the store already dropped
    rows past ``_MAX_COMPLETION_REPLAY_AGE_S``). Records the offer so the orphan sweep skips the row until the
    copy is handed back (``return_completion_offer``)."""
    home, restored = hermes_home_key(get_hermes_home()), 0
    for completion in completions:
        delegation_id = completion.delegation_id
        with _orphan_lock:
            if (home, delegation_id) in _offered:
                # The owner's explicit startup replay and the first-consume replay
                # (process_registry.restore_completions) may both run: offer once.
                continue
        evt = completion.event
        if isinstance(evt, dict):
            evt = redact_completion_event(evt)
        with _orphan_lock:
            if startup:
                _startup_replayed.add(delegation_id)
            if isinstance(evt, dict):
                evt["restored"] = True
                if delegation_id in _startup_replayed:
                    evt["startup_replay"] = True
        target_queue.put(evt)
        with _orphan_lock:
            _offered.add((home, delegation_id))
        restored += 1
    return restored


def completion_copy_id(evt: Any) -> str:
    """The delegation id ``evt`` is the final-result copy of, or "" (other events, interim notices)."""
    if not isinstance(evt, dict) or evt.get("type") != "async_delegation" or is_interim_delegation_event(evt):
        return ""
    return str(evt.get("delegation_id") or "")


def mark_copy_held(delegation_id: str) -> None:
    """Record that a consumer holds a copy of ``delegation_id`` off every queue (a poller between dequeue and
    requeue, a parked copy). The orphan sweep treats a held copy like a queued one. A holder that moves a copy
    onto a queue marks before it dequeues, or under the queue's mutex, and unmarks only after any requeue, so
    the sweep never sees the copy as neither queued nor held. Pair every call with ``unmark_copy_held``."""
    if delegation_id:
        with _held_lock:
            _held_copies[delegation_id] += 1


def unmark_copy_held(delegation_id: str) -> None:
    """End one ``mark_copy_held`` hold on ``delegation_id``."""
    if delegation_id:
        with _held_lock:
            _held_copies[delegation_id] -= 1
            if _held_copies[delegation_id] <= 0:
                del _held_copies[delegation_id]


def _queued_completion_ids(*queues) -> Optional[set]:
    """Delegation ids with a final-result copy sitting in any of ``queues`` or held off-queue by a consumer
    (``mark_copy_held``), or None when a queue cannot be inspected. Each queue is read under its own mutex
    (the lock ``put``/``get`` and ``take_ready`` take) with the held ids read inside it, so a copy moving
    between a queue and a hold is always seen in one of them. Interim per-task notices share their batch's
    id but are not the result, so they never count as its copy."""
    ids: set = set()
    for q in {id(q): q for q in queues if q is not None}.values():
        mutex, items = getattr(q, "mutex", None), getattr(q, "queue", None)
        if mutex is None or items is None:
            return None
        with mutex:
            snapshot = list(items)
            with _held_lock:
                ids.update(_held_copies)
        ids.update(completion_copy_id(evt) for evt in snapshot)
    ids.discard("")
    return ids


def _copy_may_be_live(delegation_id: str, pid, updated_at: float, live_ids: set, home: str,
                      offered: set, now: float) -> bool:
    """For a row whose copy this process made (it owns the row or offered it): whether that copy may still be
    delivered, so the sweep must not add another. Live = queued or held (``live_ids``), or the row or this
    process's last re-offer was touched within a claim lease, the span after which a silent claim counts as
    abandoned. A row owned by ANOTHER live process is left to it: its queue is out of sight."""
    if not (delegation_id in offered or int(pid) == os.getpid()):
        return True
    if delegation_id in live_ids or updated_at >= now - _CLAIM_LEASE_S:
        return True
    with _orphan_lock:
        return _reoffered_at.get((home, delegation_id), float("-inf")) >= now - _CLAIM_LEASE_S


def _note_reoffers(home: str, lost: list, now: float) -> None:
    """Start each lost copy's re-offer lease and log it: WARNING the first time a row is re-offered, DEBUG
    after that (a consumer that keeps handing the copy back would otherwise warn once per lease)."""
    with _orphan_lock:
        first = [d for d in lost if (home, d) not in _reoffered_at]
        for key in [k for k, at in _reoffered_at.items() if now - at > _MAX_COMPLETION_REPLAY_AGE_S]:
            del _reoffered_at[key]  # its row is past the replay cap, so it was dropped
        _reoffered_at.update({(home, d): now for d in lost})
        _offered.difference_update({(home, d) for d in lost})
    log = logger.warning if first else logger.debug
    log("Re-offering %d pending async completion(s) whose in-memory copy was lost while this process ran: %s",
        len(lost), ", ".join(lost))


def sweep_orphaned_completions(target_queue, *, now: Optional[float] = None) -> int:
    """Re-offer this home's pending completions that no live in-memory copy will deliver (#97202, #140718).

    Startup replay (``restore_undelivered_completions``) covers owners that died before the process
    started; this covers the rest while it runs. Abandoned in-flight rows are first classified by
    ``recover_abandoned_delegations``. A terminal row qualifies when it is pending with an event, idle
    past ``_ORPHAN_STALE_S`` and not under a live delivery claim, and then:

    - its owner is dead and this process has not offered it yet; or
    - its owner is THIS process, or this process already offered it, the row has been idle for a whole
      ``_CLAIM_LEASE_S`` and no copy of it sits in ``target_queue`` or the producers'
      ``completion_queue``: the one in-memory copy was lost (a consumer discarded it, or it went onto
      a queue no delivery loop drains), and without this the row would stay pending with zero
      attempts until a restart (#144563).

    The sweep never adds a copy beside a live one: queued, held off-queue by a consumer
    (``mark_copy_held``), under a claim lease (filtered above), or touched within a lease (a claim, defer
    or release refreshes ``updated_at``). Each re-offer starts its own lease, so a consumer that keeps
    handing the copy back sees it at most once per lease, and only the first re-offer warns. A row owned
    by ANOTHER live process is left to that process, whose queue this one cannot see. The consumer's
    ``claim_completion_delivery`` stays the atomic cross-process gate, so a duplicate copy can never
    deliver twice. Rows past the delivery budget or the replay age converge to ``dropped``. Reads the
    current profile's ledger: callers bind the owning profile first."""
    alive = _owner_liveness()
    if alive is None or not _ledger_exists():
        return 0  # never create a ledger just to sweep it
    recover_abandoned_delegations()
    now = time.time() if now is None else now
    home = hermes_home_key(get_hermes_home())
    from tools.process_registry import process_registry
    live = _queued_completion_ids(target_queue, process_registry.completion_queue)
    with _orphan_lock:
        offered = frozenset(delegation_id for key, delegation_id in _offered if key == home)
    with _DB_LOCK, _ledger() as store:
        # Owners are probed and lost copies judged between the candidate read and the sweep's write; the store
        # drops rows past the delivery budget or the replay age. The offers go out before that write commits,
        # so a crash between them leaves every candidate pending.
        candidates = store.coordination.list_orphan_completions(now=now)
        dead = frozenset(item.owner for item in candidates if not alive(item.owner.pid, item.owner.started_at))
        lost = frozenset(item.delegation_id for item in candidates
                         if (item.owner not in dead or item.delegation_id in offered) and live is not None
                         and not _copy_may_be_live(item.delegation_id, item.owner.pid, item.updated_at, live, home,
                                                   offered, now))
        sweep = dict(now=now, exclude_ids=offered, dead_owners=dead, lost_ids=lost)
        orphans = store.coordination.list_orphan_completion_offers(**sweep)
        reoffered = [item.delegation_id for item in orphans if item.delegation_id in lost]
        if reoffered:
            _note_reoffers(home, reoffered, now)
        restored = _offer_pending(orphans, target_queue)
        store.coordination.sweep_orphaned_completions(**sweep)
        return restored


def maybe_sweep_orphaned_completions(target_queue, *, now: Optional[float] = None) -> int:
    """``sweep_orphaned_completions`` at most once per ``ORPHAN_SWEEP_INTERVAL_S`` per home (``now`` is
    monotonic), for delivery loops that tick far more often. Never raises into the loop."""
    home = hermes_home_key(get_hermes_home())
    now = time.monotonic() if now is None else now
    with _orphan_lock:
        last = _last_orphan_sweep.get(home)
        if last is not None and now - last < ORPHAN_SWEEP_INTERVAL_S:
            return 0
        _last_orphan_sweep[home] = now
    try:
        return sweep_orphaned_completions(target_queue)
    except Exception:
        logger.debug("Orphaned async delegation sweep failed", exc_info=True)
        return 0


def claim_completion_delivery(delegation_id: str, claim_id: str) -> bool:
    """Claim one pending completion across competing consumers/processes."""
    if remote := worker_ledger():
        return remote.claim(delegation_id, claim_id)
    with _DB_LOCK, _ledger() as store:
        return store.coordination.claim_delivery(delegation_id=delegation_id, claim_id=claim_id)


def is_interim_delegation_event(evt: dict[str, Any]) -> bool:
    """An early per-task notice for a batch that is still running. It shares the batch's
    ``delegation_id`` but is NOT the durable completion: it must never claim, acknowledge or
    dedup against the final result's row (independent review reproduced exactly that loss)."""
    return evt.get("type") == "async_delegation" and bool(evt.get("task_failure_notice"))


def claim_event_delivery(evt: dict[str, Any], consumer: str) -> Optional[str]:
    """Claim a durable delegation event; non-durable events (and interim notices) need no token."""
    if is_interim_delegation_event(evt):
        return ""
    delegation_id = str(evt.get("delegation_id") or "") if evt.get("type") == "async_delegation" else ""
    if not delegation_id:
        return ""
    claim_id = f"{consumer}:{os.getpid()}:{uuid.uuid4().hex}"
    return claim_id if claim_completion_delivery(delegation_id, claim_id) else None


def release_completion_delivery(delegation_id: str, claim_id: str) -> bool:
    """Release a failed delivery claim so another consumer may retry. Attempts are
    counted at claim time; once the budget is exhausted the row converges to
    terminal ``dropped`` (only pending rows replay on restart)."""
    if remote := worker_ledger():
        return remote.release(delegation_id, claim_id)
    with _DB_LOCK, _ledger() as store:
        return store.coordination.release_delivery(delegation_id=delegation_id, claim_id=claim_id)


def defer_completion_delivery(delegation_id: str, claim_id: str) -> bool:
    """Return an unadmitted completion to pending without spending a delivery attempt."""
    if remote := worker_ledger():
        return remote.defer(delegation_id, claim_id)
    with _DB_LOCK, _ledger() as store:
        return store.coordination.defer_delivery(delegation_id=delegation_id, claim_id=claim_id)


def drop_completion_delivery(delegation_id: str, claim_id: str) -> bool:
    """Terminally drop a claimed completion whose target is permanently gone (the
    spawning session ended at an explicit user boundary such as /new or reset).
    ``dropped`` — not ``delivered`` — keeps the ack honest; not ``pending`` keeps
    restart recovery from replaying it into a fail-closed drop forever."""
    if remote := worker_ledger():
        return remote.drop(delegation_id, claim_id)
    with _DB_LOCK, _ledger() as store:
        return store.coordination.drop_delivery(delegation_id=delegation_id, claim_id=claim_id)


def complete_completion_delivery(delegation_id: str, claim_id: str) -> bool:
    """Acknowledge acceptance for the consumer holding this claim."""
    if remote := worker_ledger():
        return remote.ack(delegation_id, claim_id)
    with _DB_LOCK, _ledger() as store:
        return store.coordination.complete_delivery(delegation_id=delegation_id, claim_id=claim_id)


def requeue_admitted_completion(delegation_id: str, target_queue) -> bool:
    """Offer an acknowledged completion again when its receiving turn could not confirm the owner.

    The row returns to pending and its event goes back on ``target_queue``, so the next delivery
    re-runs the pre-flight. A row past the delivery budget converges to ``dropped`` instead, which
    bounds the loop; a row without a stored event is left as it is."""
    with _DB_LOCK, _ledger() as store:
        # The copy is offered before the reopen commits, so a crash between them leaves the row delivered; a
        # consumer's claim waits on ``_DB_LOCK`` until the row is pending.
        admitted = store.coordination.get_admitted_completion(delegation_id=delegation_id)
        offered = 0
        if admitted is not None:
            with _orphan_lock:  # an admitted copy already had its consumer: requeue keeps live routing
                _startup_replayed.discard(delegation_id)
            offered = _offer_pending((admitted,), target_queue)
        reopened = store.coordination.reopen_admitted_completion(delegation_id=delegation_id)
        return reopened is not None and offered == 1


def complete_event_delivery(evt: dict[str, Any], claim_id: str) -> None:
    _event_delivery(complete_completion_delivery, evt, claim_id)


def release_event_delivery(evt: dict[str, Any], claim_id: str) -> None:
    """Release a failed claim for a consumer that discards its copy (the TUI poller): the row is pending
    again, so it must stay eligible for the orphan sweep."""
    _event_delivery(release_completion_delivery, evt, claim_id)
    return_completion_offer(evt)


def return_completion_offer(evt: dict[str, Any]) -> None:
    """Hand an offered completion back to the orphan sweep after its in-memory copy was discarded while
    the durable row stays pending, e.g. a TUI session that cannot prove it owns the event drops it (every
    session poller drains one process-wide queue). The next sweep may offer the row again. Delegation ids
    are unique across profiles, so this clears the offer in every home."""
    delegation_id = str(evt.get("delegation_id") or "") if evt.get("type") == "async_delegation" else ""
    if not delegation_id or is_interim_delegation_event(evt):
        return
    with _orphan_lock:
        _offered.difference_update({key for key in _offered if key[1] == delegation_id})


def _event_delivery(fn, evt: dict[str, Any], claim_id: str) -> None:
    if claim_id and evt.get("type") == "async_delegation":
        fn(str(evt.get("delegation_id") or ""), claim_id)


def get_durable_delegation(delegation_id: str) -> Optional[dict[str, Any]]:
    if remote := worker_ledger():
        saved = remote.read(delegation_id)
        if saved is not None and saved.get("result") is not None:
            return {**saved, "result": redact_child_result(saved["result"])}
        return saved
    with _DB_LOCK, _ledger() as store:
        record = store.coordination.get_delegation(delegation_id=delegation_id)
    return None if record is None else {
        "delegation_id": delegation_id, "origin_session": record.origin_session, "state": record.state,
        "dispatched_at": record.dispatched_at, "completed_at": record.completed_at,
        "result": redact_child_result(record.result) if record.result is not None else None,
        "delivery_state": record.delivery_state.value, "delivery_attempts": record.delivery_attempts,
        "origin_session_id": record.origin_session_id}


_FAILED_TASK_STATES = SUBAGENT_FAILURE_STATUSES | {"stalled", "unknown", "interrupted"}


def recent_task_results(parent_agent: Any, *, limit: int = 40) -> list[dict[str, Any]]:
    """Small transcript references for direct children, independent of the live registry."""
    from tools.delegate_tool_auto_resume import waiting_on_resume
    from tools.delegation_redaction import redact_child_text

    from persistence_assembly import open_persistence_reader
    from tools.delegate_tool import _parent_live_home

    parent_session_id = getattr(parent_agent, "session_id", None)
    if not isinstance(parent_session_id, str) or not parent_session_id:
        return []
    home = _parent_live_home(parent_agent)
    if home is None:
        return []
    with open_persistence_reader(home, patience_s=0.5) as reader:
        rows = reader.coordination.list_finished_delegations(parent_session_id=parent_session_id, limit=limit)
    out = []
    for row in rows:
        if row.state == "finalizing" or waiting_on_resume(row.result):
            continue
        for entry in row.result.get("results") or [row.result]:
            if not isinstance(entry, dict) or waiting_on_resume(entry):
                continue
            sid = entry.get("subagent_id")
            if not isinstance(sid, str) or not sid:
                continue
            text = redact_child_text(entry.get("summary") or entry.get("error") or "")
            out.append({"subagent_id": sid, "delegation_id": str(row.delegation_id).split("-", 1)[0],
                        "task_index": entry.get("task_index", 0), "status": entry.get("status") or row.state,
                        "summary": " ".join(text.split())[:300]})
            if len(out) >= limit:
                return out
    return out


def failed_delegations_for_session(
    origin_ui_session_id: str = "", parent_session_id: str = "", *, limit: int = 20, now: Optional[float] = None,
) -> list[dict[str, Any]]:
    """Recently failed async delegation tasks owned by a session, newest first.

    The live roster forgets a child once it ends and does not survive a renderer reload, so a failed
    delegation had nowhere to show (#97202). This reads the durable row instead: one entry per failed
    task (a batch unit that "completed" can still carry failed tasks) with ``delegation_id``,
    ``task_index``, ``goal``, ``status``, ``error``, ``dispatched_at`` and ``completed_at``. Either selector claims a row:
    the UI session id at dispatch, or the spawner's durable session id (survives a reload re-mint)."""
    if not (origin_ui_session_id or parent_session_id):
        return []
    with _DB_LOCK, _ledger() as store:
        rows = store.coordination.list_finished_delegations(
            origin_ui_session_id=origin_ui_session_id, parent_session_id=parent_session_id, limit=limit, now=now)
    failed: list[dict[str, Any]] = []
    for row in rows:
        delegation_id, state, dispatched_at, completed_at = row.delegation_id, row.state, row.dispatched_at, row.completed_at
        task, result = row.task, redact_child_result(row.result)
        goals = task.get("goals") if isinstance(task.get("goals"), list) and task["goals"] else [task.get("goal") or ""]
        tasks = result["results"] if isinstance(result.get("results"), list) else [] if task.get("is_batch") else [result]
        from tools.delegate_tool_auto_resume import waiting_on_resume
        if waiting_on_resume(result):  # every child waits on its automatic resume (or its one give-up failure)
            continue
        if not tasks and str(state).lower() in _FAILED_TASK_STATES:  # crash, stall or owner exit: no per-task rows
            tasks = [{"task_index": i, "error": result.get("error")} for i in task.get("task_indexes") or [0]]
        for entry in tasks:
            status = str(entry.get("status") or state or "").lower()
            if status not in _FAILED_TASK_STATES or waiting_on_resume(entry):
                continue
            index = entry.get("task_index") if isinstance(entry.get("task_index"), int) else 0
            error = entry.get("error") or result.get("error")
            failed.append({
                "delegation_id": delegation_id, "task_index": index, "status": status,
                # ``goals`` is the whole call's list (split units store it too); task_index indexes it.
                "goal": str((goals[index] if 0 <= index < len(goals) else goals[0]) or ""),
                "error": str(error) if error else None,
                "dispatched_at": dispatched_at, "completed_at": completed_at})
    return failed[:limit]


# ── In-memory registry queries ──────────────────────────────────────────────
def _get_executor(max_workers: int) -> ThreadPoolExecutor:
    """Lazily create (or grow in place, never shrink) the shared daemon executor. Raising
    ``_max_workers`` is enough: the next ``submit`` spawns threads up to the new cap."""
    global _executor, _executor_max_workers
    with _executor_lock:
        if _executor is None:
            _executor = DaemonThreadPoolExecutor(max_workers=max_workers, thread_name_prefix="async-delegate")
            _executor_max_workers = max_workers
        elif max_workers > _executor_max_workers:
            _executor._max_workers = max_workers
            _executor_max_workers = max_workers
        return _executor


def active_count(*, home: Optional[Path] = None) -> int:
    """Number of live async delegation UNITS (one per completion message: one per task);
    *home*: only the ones that profile dispatched."""
    key = hermes_home_key(home) if home is not None else None
    with _records_lock:
        return sum(1 for r in _records.values() if r.get("status") in _LIVE_STATES
                   and (key is None or r.get("_home") == key))


def active_task_count() -> int:
    """Number of running child subagents (a batch of N contributes N; a batch with
    no goal list counts 1) — the truthful observability figure, unlike slots."""
    with _records_lock:
        return sum(
            len(r.get("task_indexes") or r["goals"])
            if r.get("is_batch") and isinstance(r.get("goals"), (list, tuple)) and r["goals"] else 1
            for r in _records.values() if r.get("status") in {"running", "finalizing"})


def _session_records(statuses, session_key: str, origin_ui_session_id: str, parent_session_id: str) -> list:
    """Records in ``statuses`` owned by a session: any non-empty selector claims the
    record — ``origin_ui_session_id`` (TUI tab), ``session_key`` (routing key at
    dispatch), or ``parent_session_id`` (spawner's durable id — the right one for
    gateway chats, whose session_key survives ``/new`` while the session id rotates)."""
    selectors = [(field, wanted) for field, wanted in (
        ("origin_ui_session_id", origin_ui_session_id), ("session_key", session_key),
        ("parent_session_id", parent_session_id)) if wanted]
    if not selectors:
        return []
    with _records_lock:
        return [r for r in _records.values() if r.get("status") in statuses
                and any(str(r.get(field) or "") == wanted for field, wanted in selectors)]


def has_live_for_session(session_key: str = "", origin_ui_session_id: str = "", parent_session_id: str = "") -> bool:
    """Whether a session still owns any live (running/stalling/finalizing) delegation."""
    return bool(_session_records(_LIVE_STATES, session_key, origin_ui_session_id, parent_session_id))


def _new_delegation_id() -> str:
    return f"deleg_{uuid.uuid4().hex[:8]}"


def _prune_completed_locked() -> None:
    """Drop the oldest completed records beyond the cap. Caller holds ``_records_lock``.
    ``stalling``/``finalizing`` are still live: evicting one makes the late runner return hit
    ``_finalize``'s missing-record path and silently drop a real result."""
    completed = [(rid, r) for rid, r in _records.items() if r.get("status") not in _LIVE_STATES]
    completed.sort(key=lambda kv: kv[1].get("completed_at") or kv[1].get("dispatched_at") or 0)
    for rid, _ in completed[: max(0, len(completed) - _MAX_RETAINED_COMPLETED)]:
        _records.pop(rid, None)


def _current_origin_session_id() -> str:
    """Raw session id of the ORIGINATING api_server request, or ``""``. ``HERMES_SESSION_ID``
    is unsafe here: building the child agent calls ``set_current_session_id(child.session_id)``
    just before dispatch, so the wake would self-post into the subagent's own session. The
    request-scoped ``HERMES_SESSION_CHAT_ID`` (raw X-Hermes-Session-Id on api_server) survives
    child construction; on push platforms chat_id is a chat, not a session => ``""``."""
    try:
        from gateway.session_context import get_session_env
        is_api = get_session_env("HERMES_SESSION_PLATFORM", "") == "api_server"
        return (get_session_env("HERMES_SESSION_CHAT_ID", "") or "") if is_api else ""
    except Exception:
        return ""


# ── Dispatch ────────────────────────────────────────────────────────────────
def _single_crash(error: str, duration: float) -> dict[str, Any]:
    return {"status": "error", "summary": None, "error": error, "api_calls": 0, "duration_seconds": duration}


def _batch_crash(error: str, duration: float) -> dict[str, Any]:
    return {"results": [], "error": error, "total_duration_seconds": duration}


def _batch_status(combined: dict[str, Any]) -> str:
    """Batch status: completed unless every child errored/was interrupted."""
    child_results = combined.get("results") or []
    return "error" if child_results and all(r.get("status") != "completed" for r in child_results) else "completed"


def _dispatch(**kwargs) -> dict[str, Any]:
    from hermes_cli.backend_retirement import retirement

    with retirement.work() as admitted:
        if not admitted:
            return {"status": "rejected", "error": "backend is retiring; reconnect to continue"}
        return _dispatch_admitted(**kwargs)


def _dispatch_admitted(
    *, delegation_id: str, goal: str, goals: Optional[list[str]], context: Optional[str],
    toolsets: Optional[list[str]], role: str, model: Optional[str], session_key: str,
    parent_session_id: Optional[str], runner: Callable[[], dict[str, Any]], origin_ui_session_id: str,
    origin_session_id: str, interrupt_fn: Optional[Callable[[], None]], max_async_children: int,
    progress_fn: Optional[Callable[[], tuple]], capacity_error: str, slot_key: Optional[str] = None,
    task_indexes: Optional[list[int]] = None,
    task_transcripts: Optional[dict[str, str]] = None,
    handoff: Optional[dict[str, Any]] = None, handoff_fn: Optional[Callable[[float, dict], None]] = None,
    queue_at_capacity: bool = False, on_queued: Optional[Callable[[], None]] = None,
    release_fn: Optional[Callable[[], None]] = None, max_total: int = 0,
) -> dict[str, Any]:
    """Shared dispatch core for single (``goals is None``) and batch units. Capacity check +
    record insert happen under ONE lock hold so concurrent dispatches can't both pass the check
    and exceed the cap. At capacity the dispatch is REJECTED (never queued) so a runaway model
    can't pile up unbounded background work, unless ``queue_at_capacity`` (``delegation.at_capacity: queue``):
    then ``max_async_children`` caps the units of the dispatching chat only (``_chat_of``) and ``max_total``
    (0 = none) the whole process, and a unit over a cap is recorded ``queued`` and starts when its chat (or the
    process) frees a slot, oldest first; ``on_queued`` runs (under the
    registry lock, before it can start) when it is queued, and ``release_fn`` releases its never-started children
    when a restart hands it off while still queued. ``slot_key`` names the pool slot the unit occupies
    (default: its own id); the units of one delegate_task call share the first unit's id so
    splitting a call into per-task completions never consumes more capacity than the call did."""
    worker_ledger()  # refuse unbound workers before publishing a live record
    is_batch = goals is not None
    label = " batch" if is_batch else ""
    classify = _batch_status if is_batch else (lambda r: r.get("status") or "completed")
    crash_result = _batch_crash if is_batch else _single_crash
    dispatched_at = time.time()
    record: dict[str, Any] = {
        "delegation_id": delegation_id, "goal": goal, **({"goals": list(goals)} if is_batch else {}),
        "context": context, "toolsets": list(toolsets) if toolsets else None, "role": role, "model": model,
        "session_key": session_key, "origin_ui_session_id": origin_ui_session_id,
        "origin_session_id": origin_session_id, "parent_session_id": parent_session_id,
        **_capture_routing_origin(),
        "status": "running", "dispatched_at": dispatched_at, "completed_at": None,
        "interrupt_fn": interrupt_fn, **({"is_batch": True} if is_batch else {}), "progress_fn": progress_fn,
        "slot_key": slot_key or delegation_id,
        **({"task_transcripts": dict(task_transcripts)} if task_transcripts else {}),
        # Which of the call's ``goals`` this unit runs (None = all of them).
        **({"task_indexes": list(task_indexes)} if task_indexes is not None else {}),
        # What the next gateway needs to resume the unit's children (``hand_off_for_restart``).
        **({"handoff": handoff, "handoff_fn": handoff_fn} if handoff and handoff_fn else {}),
        # The one stale-monitor thread serves every profile and starts with an empty Context;
        # a forced finalization runs under the dispatcher's so it settles the same state.db.
        "_context": contextvars.copy_context(),
        # Stale-monitor bookkeeping (see _stale_monitor_loop).
        "_progress_token": None, "_progress_ts": dispatched_at, "_interrupted_at": None,
        "_home": hermes_home_key(get_hermes_home())}  # the profile that dispatched it (``active_count(home=...)``)
    with _records_lock:
        if any((field, record[field]) in _refused_by for field in _FENCED_FIELDS):
            return {"status": "rejected", "error": "This session was closed (exit or /new): no new background work."}
        active_slots = {r.get("slot_key") or r["delegation_id"] for r in _records.values() if r.get("status") in _ACTIVE_STATES}
        if queue_at_capacity:
            # Per chat: max_async_children caps this chat's units, max_total (0 = none) the whole process. FIFO:
            # while an older unit of the same chat (or any unit, at the process cap) waits, a new one waits too.
            blocked = _capacity_blocked(record, _records.values(), max_async_children, max_total)
            chat = _chat_of(record)
            waiting = any(r.get("status") == "queued" and (_chat_of(r) == chat or max_total > 0)
                          for r in _records.values())
            queued = blocked is not None or waiting
        else:
            if record["slot_key"] not in active_slots and len(active_slots) >= max_async_children:
                return {"status": "rejected", "error": capacity_error}
            queued = False
        if queued:
            record.update(
                status="queued", _queued_seq=next(_queue_seq), _max_async_children=max_async_children,
                _max_total=max_total,
                _queued_run=(runner, classify, crash_result, label),
                # The dispatching thread's context and approval callbacks, for a start from another thread.
                _launcher=propagate_context_to_thread(lambda fn: fn()), _persisted=False,
                **({"_release_fn": release_fn} if callable(release_fn) else {}))
        _records[delegation_id] = record
        if queued and on_queued is not None:
            on_queued()
        live_units = sum(1 for r in _records.values() if r.get("status") in _LIVE_STATES)
    _persist_dispatch(record)
    if queued:
        with _records_lock:
            record["_persisted"] = True  # its row exists: a start (and its completion write) may follow
        _start_queued()
        with _records_lock:
            still_queued = record.get("status") == "queued"
            position = 1 + sum(1 for r in _records.values() if r.get("status") == "queued"
                               and r.get("_queued_seq", 0) < record.get("_queued_seq", 0))
        if still_queued:
            if progress_fn is not None:
                _ensure_stale_monitor()
            with _records_lock:
                reason = _capacity_blocked(record, _records.values(), max_async_children, max_total) or "chat"
            return {"status": "queued", "delegation_id": delegation_id, "queue_position": position,
                    "queued_by": reason}
        return {"status": "dispatched", "delegation_id": delegation_id}
    # Units of one call share a slot, so live units can exceed slots: size the pool by units or a
    # unit queues behind a full pool and the stale monitor kills it before its child ever starts.
    executor = _get_executor(max(max_async_children, live_units))
    try:
        _submit_worker(executor, delegation_id, runner, classify, crash_result, label, dispatched_at)
    except Exception as exc:  # pragma: no cover — pool submit failure is rare
        with _records_lock:
            _records.pop(delegation_id, None)
        if remote := worker_ledger():
            remote.unscheduled(delegation_id)
        else:
            with _DB_LOCK, _ledger() as store:
                store.coordination.delete_unscheduled_delegation(delegation_id=delegation_id)
        return {"status": "rejected", "error": f"Failed to schedule async delegation{label}: {exc}"}
    if progress_fn is not None:
        _ensure_stale_monitor()
    return {"status": "dispatched", "delegation_id": delegation_id}


def _submit_worker(executor, delegation_id: str, runner: Callable[[], dict[str, Any]], classify, crash_result,
                   label: str, dispatched_at: float, launcher: Optional[Callable] = None) -> None:
    """Run ``runner`` for the registered record on ``executor`` and finalize it with the outcome."""
    from tools.approval_notify_lease import acquire, run as run_with_notify_lease
    with _records_lock:
        record = _records.get(delegation_id) or {}
        lease = acquire(record.get("session_key") or "")
        record["_approval_lease"] = lease

    def _worker() -> None:
        # Child executors copy this context. Include ledger settlement, but never
        # leave the scheduling hint on the pool worker for the next dispatch.
        token = delegated_work.set(True)
        try:
            _run_and_finalize()
        finally:
            delegated_work.reset(token)

    def _run_and_finalize() -> None:
        result: dict[str, Any] = {}
        status = "error"
        with _records_lock:
            rec = _records.get(delegation_id)
            if rec is not None:
                # The stall clock starts when the runner starts; a unit queued behind a full pool is not stalled.
                rec.update(_started=True, _progress_ts=time.time())
        try:
            result = run_with_notify_lease(lease, runner) or {}
            status = classify(result)
        except Exception as exc:
            from storage_user_copy import error_type_name
            logger.exception(f"Async delegation{label} %s crashed", delegation_id)
            result = crash_result(f"{error_type_name(exc)}: {exc}", round(time.time() - dispatched_at, 2))
        finally:
            _finalize(delegation_id, result, status)

    from hermes_cli.backend_retirement import retirement

    # The outer dispatch reservation prevents a freeze during this handoff. Retain a worker
    # reservation too: the stall monitor may finalize its registry record before it really exits.
    retirement.acquire()
    try:
        future = executor.submit(launcher, _worker) if launcher is not None else executor.submit(
            propagate_context_to_thread(_worker))

        def worker_done(completed):
            try:
                lease.release()
                if completed.cancelled():
                    _finalize(delegation_id, crash_result("Worker cancelled before start", 0), "interrupted")
            finally:
                retirement.release()

        future.add_done_callback(worker_done)
    except Exception:
        retirement.release()
        lease.release()
        raise


def _start_queued(force=()) -> int:
    """Start queued units: each in ``force`` at once (a stopped unit, whose children only settle), then the oldest
    whose chat has a free slot (or whose call already holds one) while the process cap allows. FIFO per chat: a
    unit that cannot start holds the later ones of its chat; one held by the process cap holds every later one.
    Returns how many started."""
    force, starts = set(force), []
    with _records_lock:
        waiting = sorted((r for r in _records.values() if r.get("status") == "queued" and r.get("_persisted")),
                         key=lambda r: r.get("_queued_seq", 0))
        picked = [r for r in waiting if r["delegation_id"] in force]
        for r in picked:
            r["status"] = "running"
        held_chats = set()
        for r in waiting:
            if r["delegation_id"] in force or _chat_of(r) in held_chats:
                continue
            blocked = _capacity_blocked(r, _records.values(), int(r.get("_max_async_children") or 1),
                                        int(r.get("_max_total") or 0))
            if blocked == "total":
                break
            if blocked == "chat":
                held_chats.add(_chat_of(r))
                continue
            r["status"] = "running"  # takes its slot before the next unit is weighed
            picked.append(r)
        for r in picked:
            r.update(status="running", _progress_ts=time.time(), dispatched_at=r.get("dispatched_at") or time.time())
            r.pop("_release_fn", None)
            starts.append((r["delegation_id"], r.pop("_queued_run"), r.pop("_launcher", None), r.get("dispatched_at"),
                           r.get("progress_fn") is not None, int(r.get("_max_async_children") or 1)))
        live_units = sum(1 for r in _records.values() if r.get("status") in _LIVE_STATES)
    monitor = False
    for delegation_id, (runner, classify, crash_result, label), launcher, dispatched_at, monitored, cap in starts:
        logger.info("Starting queued async delegation%s %s", label, delegation_id)
        try:
            _submit_worker(_get_executor(max(cap, live_units)), delegation_id, runner, classify, crash_result, label,
                           dispatched_at, launcher)
        except Exception as exc:  # pragma: no cover - pool submit failure is rare
            logger.error("Async delegation %s: could not start it from the queue", delegation_id, exc_info=True)
            _finalize(delegation_id, crash_result(f"Failed to start queued async delegation{label}: {exc}", 0), "error")
            continue
        monitor = monitor or monitored
    if monitor:
        _ensure_stale_monitor()
    return len(starts)


def release_queued(delegation_id: str) -> bool:
    """Start one queued unit now, outside the pool limit: every child of it was stopped while queued, so it only
    settles their results. False when it is not queued."""
    with _records_lock:
        if (_records.get(delegation_id) or {}).get("status") != "queued":
            return False
    return bool(_start_queued(force=[delegation_id]))


def dispatch_async_delegation(
    *, goal: str, context: Optional[str], toolsets: Optional[list[str]], role: str, model: Optional[str],
    session_key: str, parent_session_id: Optional[str] = None, runner: Callable[[], dict[str, Any]],
    origin_ui_session_id: str = "", origin_session_id: str = "", interrupt_fn: Optional[Callable[[], None]] = None,
    max_async_children: int = _DEFAULT_MAX_ASYNC_CHILDREN, progress_fn: Optional[Callable[[], tuple]] = None,
) -> dict[str, Any]:
    """Spawn ``runner`` on the daemon executor and return a handle immediately.
    ``session_key``/``parent_session_id`` are captured on the parent thread (the worker carries
    no contextvars) and route the completion back to the spawning session.
    ``progress_fn() -> (token, in_tool)`` enables stale monitoring; omitted = unmonitored.
    Returns ``{"status": "dispatched", "delegation_id"}`` or ``{"status": "rejected", "error"}``."""
    delegation_id = _new_delegation_id()
    handle = _dispatch(
        delegation_id=delegation_id, goal=goal, goals=None, context=context,
        toolsets=toolsets, role=role, model=model, session_key=session_key,
        parent_session_id=parent_session_id, runner=runner,
        origin_ui_session_id=origin_ui_session_id, origin_session_id=origin_session_id,
        interrupt_fn=interrupt_fn, max_async_children=max_async_children, progress_fn=progress_fn,
        capacity_error=(
            f"Async delegation capacity reached ({max_async_children} running). Wait for one to finish "
            "(its result will re-enter the chat), or run this task synchronously (background=false). "
            "This cap counts every chat because delegation.at_capacity is 'sync'; 'queue' counts it per chat and "
            "queues the call."))
    if handle["status"] == "dispatched":
        logger.info("Dispatched async delegation %s (session_key=%s): %s",
                    delegation_id, session_key or "<cli>", (goal or "")[:80])
    return handle


def dispatch_async_delegation_batch(
    *, goals: list[str], context: Optional[str], toolsets: Optional[list[str]], role: str, model: Optional[str],
    session_key: str, parent_session_id: Optional[str] = None, runner: Callable[[], dict[str, Any]],
    origin_ui_session_id: str = "", origin_session_id: str = "", interrupt_fn: Optional[Callable[[], None]] = None,
    max_async_children: int = _DEFAULT_MAX_ASYNC_CHILDREN, delegation_id: Optional[str] = None,
    progress_fn: Optional[Callable[[], tuple]] = None, slot_key: Optional[str] = None,
    task_indexes: Optional[list[int]] = None,
    task_transcripts: Optional[dict[str, str]] = None,
    handoff: Optional[dict[str, Any]] = None, handoff_fn: Optional[Callable[[float, dict], None]] = None,
    queue_at_capacity: bool = False, on_queued: Optional[Callable[[], None]] = None,
    release_fn: Optional[Callable[[], None]] = None, max_total: int = 0,
) -> dict[str, Any]:
    """Dispatch a fan-out unit (a whole batch, or one task of a delegate_task call) as ONE
    background unit: ``runner`` runs its tasks and returns the combined ``{"results": [...],
    "total_duration_seconds": N}`` dict. The unit occupies ONE async slot — or joins the slot named
    by ``slot_key`` (in-unit parallelism is bounded separately) — and produces a SINGLE completion
    event carrying per-task ``results``. ``handoff`` (JSON) and ``handoff_fn(deadline, state)`` let a graceful
    restart hand the unit to the next gateway (``hand_off_for_restart``); without them it is interrupted."""
    delegation_id = delegation_id or _new_delegation_id()
    # ``goals`` is the whole call (result task_index indexes it); the unit's own goals label the record.
    unit_goals = [goals[i] for i in task_indexes] if task_indexes is not None else list(goals)
    n = len(unit_goals)
    combined_goal = unit_goals[0] if n == 1 else f"{n} parallel subagents: " + "; ".join(g[:40] for g in unit_goals)
    handle = _dispatch(
        delegation_id=delegation_id, goal=combined_goal, goals=goals, context=context,
        toolsets=toolsets, role=role, model=model, session_key=session_key,
        parent_session_id=parent_session_id, runner=runner,
        origin_ui_session_id=origin_ui_session_id, origin_session_id=origin_session_id,
        interrupt_fn=interrupt_fn, max_async_children=max_async_children, progress_fn=progress_fn, slot_key=slot_key,
        task_indexes=task_indexes, task_transcripts=task_transcripts, handoff=handoff, handoff_fn=handoff_fn,
        queue_at_capacity=queue_at_capacity, on_queued=on_queued, release_fn=release_fn, max_total=max_total,
        capacity_error=(
            f"Async delegation capacity reached ({max_async_children} running). Wait for one to finish "
            "(its result will re-enter the chat). This cap counts every chat because "
            "delegation.at_capacity is 'sync'; 'queue' counts it per chat and queues the call."))
    if handle["status"] == "dispatched":
        logger.info("Dispatched async delegation batch %s (%d task(s), session_key=%s)",
                    delegation_id, n, session_key or "<cli>")
    elif handle["status"] == "queued":
        logger.info("Queued async delegation batch %s (%d task(s), session_key=%s, position %d): the pool is full",
                    delegation_id, n, session_key or "<cli>", handle.get("queue_position", 0))
    return handle


# ── Finalization + completion events ────────────────────────────────────────
def _keep_finished_children(record: dict[str, Any], result: Any, status: str) -> Any:
    """A batch unit that stalled or whose runner raised has no per-task results: children that already
    finished (``record_unit_child``) keep theirs, and only the rest take the unit's status."""
    finished = record.get("_finished_children")  # only batch units record children
    if not finished or result.get("results"):
        return result
    indexes = record.get("task_indexes") or range(len(record.get("goals") or []))
    return {**result, "results": [finished.get(i) or {"task_index": i, "status": status, "summary": None,
                                                      "error": result.get("error")} for i in indexes]}


def _finalize(delegation_id: str, result: Any, status: str) -> None:
    """Atomically claim terminal delivery, push the completion event, then mark ``status``.
    ``result`` is a dict or a callable receiving the record snapshot (stall path). The record
    stays active ("finalizing") until durable persistence and queue publication finish; otherwise
    process shutdown can kill this daemon worker after status flips but before SQLite commits.
    A second call for the same id (late runner return after a forced stall) is a no-op."""
    with _records_lock:
        record = _records.get(delegation_id)
        if record is None or record.get("status") not in _ACTIVE_STATES:
            return
        # Read before the status flips: the stall monitor stopped this unit (``_push_completion_event``).
        record["_stall_stopped"] = record.get("status") == "stalling"
        record["status"] = "finalizing"
        record["completed_at"] = time.time()
        record["interrupt_fn"] = None  # drop the closure; child is done
        record["progress_fn"] = None  # stop stale-monitor sampling
        record.pop("handoff_fn", None)
        snapshot = dict(record)
    if snapshot.get("_adopted"):
        from tools.delegate_tool_carried import discard_pending
        discard_pending(delegation_id)  # a child already answered, failed to rebuild or never started
    lease = snapshot.get("_approval_lease")
    if lease is not None:
        lease.release()
    final = _keep_finished_children(snapshot, result(snapshot) if callable(result) else result, status)
    if snapshot.get("_handoff") and _hand_off_unit(snapshot, final):
        status = "handed_off"
    else:
        _push_completion_event(snapshot, final, status)
    with _records_lock:
        if delegation_id in _records:
            _records[delegation_id]["status"] = status
            # Only an active record is ever force-finalized under its dispatcher's Context; a
            # retained completed one would otherwise pin that turn's agent and history.
            _records[delegation_id].pop("_context", None)
            _records[delegation_id].pop("_finished_children", None)
        _prune_completed_locked()
    _start_queued()  # this unit's slot is free: the oldest queued unit takes it


def completion_event(record: dict[str, Any], result: dict[str, Any], status: str) -> tuple[dict, dict, bool]:
    """``(event, result, silent)`` for a finished unit: the type='async_delegation' event, the result it carries,
    and whether every child waits on a promised automatic resume (the parent then hears nothing)."""
    result = redact_child_result(result, force=False)
    if record.get("_stall_stopped") and "stall_grace_seconds" not in result:
        # Its runner unwound on the stall monitor's stop inside the grace window: the children read as
        # interrupted, exactly like a user stop. The stall context says which one it was.
        result = {**result, **_stall_meta(record)}
    is_batch = bool(record.get("is_batch"))
    children = result.get("results") or ([] if is_batch else [result])
    from tools.delegate_tool_auto_resume import waiting_on_resume
    waiting = [r for r in children if waiting_on_resume(r)]
    silent = bool(children) and len(waiting) == len(children)  # every child will resume: the parent hears nothing
    if waiting and not silent:  # a mixed unit: the promised child reads as waiting, not failed
        result = {**result, "results": [{**r, "status": "waiting_to_resume"} if r in waiting else r
                                        for r in children]}
    dispatched_at = record.get("dispatched_at") or time.time()
    completed_at = record.get("completed_at") or time.time()
    if is_batch:
        payload = {
            "is_batch": True, "results": result.get("results") or [],
            "live_transcripts": result.get("live_transcripts"), "error": result.get("error"),
            "total_duration_seconds": result.get("total_duration_seconds")}
    else:
        # A runner with no measured count (a cron run without a session) omits api_calls: never a fake 0.
        payload = {
            "summary": result.get("summary"), "error": result.get("error"),
            **({"api_calls": result["api_calls"]} if result.get("api_calls") is not None else {}),
            **({"ran_on": result["ran_on"]} if result.get("ran_on") else {}),
            "duration_seconds": result.get("duration_seconds", round(completed_at - dispatched_at, 2))}
    evt = {
        "type": "async_delegation", "delegation_id": record.get("delegation_id"),
        # session_key routes back to the originating gateway session; "" => CLI.
        "session_key": record.get("session_key", ""),
        "origin_ui_session_id": record.get("origin_ui_session_id", ""),
        "origin_session_id": record.get("origin_session_id", ""),
        "parent_session_id": record.get("parent_session_id"),
        "goal": record.get("goal", ""), **({"goals": record.get("goals")} if is_batch else {}),
        "context": record.get("context"), "toolsets": record.get("toolsets"), "role": record.get("role"),
        "model": record.get("model") if is_batch else (result.get("model") or record.get("model")),
        "status": status, **payload, "dispatched_at": dispatched_at, "completed_at": completed_at,
        **({} if is_batch else {"exit_reason": result.get("exit_reason")}),
        **{k: record[k] for k in _ROUTING_KEYS if record.get(k)},
        **{k: result[k] for k in _STALL_META_KEYS if k in result}}
    return evt, result, silent


def _push_completion_event(record: dict[str, Any], result: dict[str, Any], status: str) -> None:
    """Push a type='async_delegation' event onto the shared completion queue. Batch records
    (``is_batch``) carry the per-task ``results`` list (plus live transcript paths, the
    full-fidelity record of each child's run) instead of a single summary. Best-effort: failure
    must not crash the worker, but it WOULD mean a silently-lost result, so we log loudly.

    The queued event is the parent's in-process copy and honours ``security.redact_secrets: false``;
    ``_persist_completion`` re-scrubs with force for the durable row (and the worker IPC)."""
    label = " batch" if record.get("is_batch") else ""
    try:
        from tools.process_registry import process_registry
    except Exception as exc:  # pragma: no cover  # health: allow BLE001 -- a worker thread logs the lost result
        logger.error(f"Async delegation{label} %s finished but process_registry import failed; "
                     "result lost: %s", record.get("delegation_id"), exc)
        return
    evt, result, silent = completion_event(record, result, status)
    try:
        _persist_completion(evt, result, delivery="delivered" if silent else "pending")
    except Exception as exc:
        logger.error(f"Async delegation{label} %s: durable completion write failed; delivering in-memory "
                     "only (a restart may report this unit as unknown): %s", record.get("delegation_id"), exc)
    if silent:
        logger.info("Async delegation %s: every child waits on an automatic resume; no completion delivered",
                    record.get("delegation_id"))
        return
    try:
        process_registry.completion_queue.put(evt)
    except Exception as exc:  # pragma: no cover
        logger.error(f"Async delegation{label} %s: failed to enqueue completion event; "
                     "result lost: %s", record.get("delegation_id"), exc)


def push_task_failure_notice(delegation_id: str, entry: dict[str, Any], *, n_tasks: int) -> None:
    """Surface ONE failed child of a still-running detached batch to the parent now, instead of
    when the slowest sibling finishes. In a 1,393-agent run every wave-1 child died in a 401 storm
    at 08:29 and the parent learned of it at 09:36, when the batch's "unknown outcome" block finally
    arrived: 66 minutes of a dead wave with nothing running. The notice rides the same
    ``type="async_delegation"`` event shape as the batch result (so every drain/route/format path
    treats it identically) with ``task_failure_notice=True`` and a single-entry ``results`` list; the
    batch record is NOT finalized and its consolidated result still arrives as before. In-process
    queue only (never persisted), so the parent's copy honours ``security.redact_secrets: false``."""
    entry = redact_child_result(entry, force=False)
    with _records_lock:
        record = _records.get(delegation_id)
        if record is None or record.get("status") not in _ACTIVE_STATES:
            return
        snapshot = dict(record)
    try:
        from tools.process_registry import process_registry
    except Exception as exc:  # pragma: no cover
        logger.error("Async delegation batch %s: task failure notice dropped (process_registry import): %s", delegation_id, exc)
        return
    evt = {
        "type": "async_delegation", "task_failure_notice": True, "is_batch": True, "n_tasks": n_tasks,
        "delegation_id": delegation_id, "results": [entry],
        "session_key": snapshot.get("session_key", ""),
        "origin_ui_session_id": snapshot.get("origin_ui_session_id", ""),
        "origin_session_id": snapshot.get("origin_session_id", ""),
        "parent_session_id": snapshot.get("parent_session_id"),
        "goal": snapshot.get("goal", ""), "goals": snapshot.get("goals"), "context": snapshot.get("context"),
        "toolsets": snapshot.get("toolsets"), "role": snapshot.get("role"), "model": snapshot.get("model"),
        "status": "running", "dispatched_at": snapshot.get("dispatched_at") or time.time(), "completed_at": time.time(),
        **{k: snapshot[k] for k in _ROUTING_KEYS if snapshot.get(k)}}
    try:
        process_registry.completion_queue.put(evt)
    except Exception as exc:  # pragma: no cover
        logger.error("Async delegation batch %s: failed to enqueue task failure notice: %s", delegation_id, exc)


# ── Restart handoff (delegation.restart_handoff) ────────────────────────────
# A child that stopped for the handoff with one of these is resumed by the next gateway; any other
# entry (completed, or a failure of its own) is the child's result and is kept.
_RESUMABLE_STATUSES = frozenset({"interrupted", "stalled"})
# What a child's stop records about its own work (``delegate_tool_handoff._handoff_fn``), written only when it has some.
_CHILD_STOP_KEYS = ("waits", "units", "waiting", "prompts")


def hand_off_for_restart(grace_seconds: float, timeout_seconds: float, *, boundary_seconds: Optional[float] = None,
                         marked: Optional[threading.Event] = None) -> int:
    """Restart only: hand every running unit dispatched with a ``handoff`` to the next gateway; returns how many.

    Each unit's row turns ``handed_off`` first, so a process killed from here on is still resumed. Its
    ``handoff_fn(deadline, state)`` then stops each child at a clean point: out of its tool call, or at
    ``grace_seconds`` at the latest. When the unit finalizes, children that finished keep their entries and the
    others are left for the next gateway (``adopt_handed_off_delegations``). Waits up to ``timeout_seconds``.

    ``boundary_seconds`` (the per-turn carry): each child in a turn first runs on to its next step boundary, for up
    to that long (``delegate_tool_handoff._handoff_fn``), and the unit is handed off even when every child finished
    meanwhile, so the next gateway, which owns the chats by then, delivers it. ``marked`` is set once every unit is
    recorded as handed off, before any child stops."""
    require_ledger_owner()
    boundary = boundary_seconds is not None
    with _records_lock:
        # A unit already being handed off (the per-turn carry's, at the stop that follows it) is not stopped twice.
        targets = [r for r in _records.values() if r.get("status") in _ACTIVE_STATES and callable(r.get("handoff_fn"))
                   and not r.get("_handoff")]
        for record in targets:
            record.update(_handoff=True, _handoff_state={}, _handoff_boundary=boundary,
                          _handoff_finished=frozenset(record.get("_finished_children") or ()))
        # Queued units never started: handed off whole, and the next gateway queues them again.
        queued = [r for r in _records.values() if r.get("status") == "queued" and callable(r.get("handoff_fn"))
                  and r.get("_persisted")]
        for record in queued:
            record["status"] = "handed_off"
            record.pop("_queued_run", None)
            record.pop("_launcher", None)
    try:
        queued_handed = _hand_off_queued(queued)
        if not targets:
            return queued_handed
        ids = [r["delegation_id"] for r in targets]
        now = time.time()
        with _DB_LOCK, _ledger() as store:
            store.coordination.mark_delegations_handed_off(delegation_ids=ids, now=now)
    finally:
        if marked is not None:
            marked.set()
    deadline = time.monotonic() + max(0.0, grace_seconds)
    boundary_until = time.monotonic() + max(0.0, boundary_seconds) if boundary else None
    threads = {}
    for record in targets:
        threads[record["delegation_id"]] = thread = threading.Thread(
            target=_call_handoff, args=(record, deadline, boundary_until), daemon=True,
            name=f"async-delegate-handoff-{record['delegation_id']}")
        thread.start()
    end = time.monotonic() + max(grace_seconds, timeout_seconds) + max(0.0, boundary_seconds or 0.0)
    stopped_at: dict[str, float] = {}
    while time.monotonic() < end:
        with _records_lock:
            live = [i for i in ids if (_records.get(i) or {}).get("status") in _LIVE_STATES]
        if not live:
            break
        if boundary:
            # The per-turn carry: a unit whose children all stopped settles at once. One that does not (its runner
            # is stuck after its children stopped) is handed over on its own after UNIT_SETTLE_SECONDS: it held
            # every other unit and the process handoff (``gateway.turn_carry.subagents_carried``) until the end.
            now = time.monotonic()
            for i in live:
                if not threads[i].is_alive():
                    stopped_at.setdefault(i, now)
            if all(now - stopped_at.get(i, now) >= UNIT_SETTLE_SECONDS and i in stopped_at for i in live):
                _hand_off_unsettled(live)
                break
        time.sleep(0.2)
    with _records_lock:
        handed = sum(1 for i in ids if (_records.get(i) or {}).get("status") == "handed_off"
                     or (_records.get(i) or {}).get("_handed_unsettled"))
        unsettled = sum(1 for i in ids if (_records.get(i) or {}).get("status") in _LIVE_STATES
                        and not (_records.get(i) or {}).get("_handed_unsettled"))
    if unsettled:
        logger.warning("Restart handoff: %d background delegation(s) did not stop in time; the next gateway "
                       "resumes them from their stored transcripts", unsettled)
    if handed:
        logger.info("Handed %d background delegation(s) to the next gateway", handed)
    return handed + queued_handed


# The per-turn carry (``hand_off_for_restart`` with ``boundary_seconds``): how long a unit may take to settle after
# its handoff stopped all its children, before the restart goes on without it and it is handed over on its own.
UNIT_SETTLE_SECONDS = 10.0


def _hand_off_unsettled(ids: list[str]) -> None:
    """Record each unit whose children all stopped for the carry but whose runner has not settled since as handed
    off now, with the state its handoff kept (``_handoff_state``) and the children that had finished, so the next
    gateway resumes it with the others. Its own finalize later updates the record while this process still owns
    it, and is a no-op once the next gateway adopted it (``_persist_handoff``)."""
    for delegation_id in ids:
        with _records_lock:
            record = _records.get(delegation_id)
            if record is None or record.get("status") not in _LIVE_STATES:
                continue
            snapshot = dict(record)
        indexes = list(snapshot.get("task_indexes") or range(len(snapshot.get("goals") or [])))
        finished = dict(snapshot.get("_finished_children") or {})
        resume = [i for i in indexes if i not in finished]
        kept = [redact_child_result(finished[i]) for i in indexes if i in finished]
        try:
            if _persist_handoff(delegation_id, kept, resume, snapshot.get("_handoff_state") or {}):
                with _records_lock:
                    if delegation_id in _records:
                        _records[delegation_id]["_handed_unsettled"] = True
                logger.warning("Async delegation %s did not settle within %.0fs after its subagents stopped for the "
                               "restart; handed to the next gateway on its own", delegation_id, UNIT_SETTLE_SECONDS)
        except Exception:
            logger.error("Async delegation %s: could not hand the unsettled unit to the next gateway", delegation_id,
                         exc_info=True)


def _hand_off_queued(records: list[dict[str, Any]]) -> int:
    """Record each queued unit as handed off with every task to resume, then release its unstarted children."""
    handed = 0
    for record in records:
        indexes = list(record.get("task_indexes") or range(len(record.get("goals") or [])))
        try:
            if _persist_handoff(record["delegation_id"], [], indexes, {}, queued=True,
                                max_async_children=record.get("_max_async_children"),
                                max_total=record.get("_max_total")):
                handed += 1
        except Exception:
            logger.error("Async delegation %s: could not hand the queued unit to the next gateway",
                         record.get("delegation_id"), exc_info=True)
        release = record.pop("_release_fn", None)
        if callable(release):
            try:
                release()
            except Exception:
                logger.debug("Async delegation %s: releasing queued children failed", record.get("delegation_id"),
                              exc_info=True)
    if handed:
        logger.info("Handed %d queued background delegation(s) to the next gateway", handed)
    return handed


def _call_handoff(record: dict[str, Any], deadline: float, boundary_until: Optional[float] = None) -> None:
    fn, state = record.get("handoff_fn"), record.get("_handoff_state")
    if not callable(fn):
        return
    try:
        if boundary_until is None:
            fn(deadline, state)
        else:
            fn(deadline, state, boundary_until=boundary_until)
    except Exception:
        logger.warning("Async delegation %s: restart handoff failed to stop its children", record.get("delegation_id"),
                       exc_info=True)


def _hand_off_unit(record: dict[str, Any], result: dict[str, Any]) -> bool:
    """Persist a unit stopped by ``hand_off_for_restart`` as ``handed_off``. False when nothing is left to resume
    (every child finished) or the write fails: the unit is then delivered as usual."""
    indexes = list(record.get("task_indexes") or range(len(record.get("goals") or [])))
    entries = {r["task_index"]: r for r in result.get("results") or []
               if isinstance(r, dict) and isinstance(r.get("task_index"), int)}
    finished = record.get("_handoff_finished") or frozenset()
    resume = [i for i in indexes
              if i not in finished and (entries.get(i) or {}).get("status", "interrupted") in _RESUMABLE_STATUSES]
    if not resume and not record.get("_handoff_boundary"):
        return False
    kept = [redact_child_result(entries[i]) for i in indexes if i in entries and i not in resume]
    try:
        if not _persist_handoff(record["delegation_id"], kept, resume, record.get("_handoff_state") or {}):
            logger.warning("Async delegation %s: another gateway owns it now; not delivered here",
                           record.get("delegation_id"))
            return True
    except Exception:
        logger.error("Async delegation %s: could not record the restart handoff; delivering it as interrupted",
                     record.get("delegation_id"), exc_info=True)
        return False
    logger.info("Async delegation %s: %d child(ren) handed to the next gateway, %d finished",
                record.get("delegation_id"), len(resume), len(kept))
    return True


def _persist_handoff(delegation_id: str, kept: list, resume: list, state: dict, *, queued: bool = False,
                     max_async_children: Optional[int] = None, max_total: Optional[int] = None) -> bool:
    """Record the handoff on the unit's row; False when this process no longer owns the row. ``queued``: the unit
    never started, and the next gateway queues it again under ``max_async_children``."""
    now = time.time()

    def update_task(task: dict) -> dict:
        spec = task.get("handoff") if isinstance(task.get("handoff"), dict) else {}
        children = spec.get("children") if isinstance(spec.get("children"), dict) else {}
        for key, extra in state.items():
            if isinstance(children.get(key), dict) and isinstance(extra, dict):
                for stale in _CHILD_STOP_KEYS:  # what an earlier handoff recorded is gone if this stop found none
                    children[key].pop(stale, None)
                children[key].update(extra)
        task["handoff"] = {**spec, "children": children, "resume": list(resume), "handed_off_at": now,
                           "queued": bool(queued)}
        if queued and max_async_children:
            task["handoff"]["max_async_children"] = int(max_async_children)
        if queued and max_total:
            task["handoff"]["max_total"] = int(max_total)
        return task

    with _DB_LOCK, _ledger() as store:
        written = store.coordination.record_delegation_handoff(
            delegation_id=delegation_id, update_task=update_task, kept=kept, owner_pid=os.getpid(), now=now)
    if written is None:
        raise LookupError(delegation_id)
    return written


def _handoff_fallback_result(record: dict[str, Any], kept: dict, error: str) -> dict[str, Any]:
    """Combined result for an adopted unit that cannot run: the kept entries, every other child interrupted."""
    indexes = record.get("task_indexes") or range(len(record.get("goals") or []))
    return {"results": [kept.get(i) or {"task_index": i, "status": "interrupted", "summary": None, "error": error,
                                        "api_calls": 0, "duration_seconds": 0} for i in indexes]}


def stage_handed_off_delegations() -> None:
    """Expose handed children before their parents reconnect, without claiming or running the units."""
    from tools.delegate_tool_carried import stage
    if _ledger_exists():
        with _ledger_reader() as reader:
            stage(reader.coordination.list_inflight_delegations(handed_off=True), reader)


def pending_handoff_count() -> int:
    """Local delegation units still settling for the per-turn carry, not past handoffs."""
    with _records_lock:
        return sum(1 for r in _records.values() if r.get("_handoff_boundary")
                   and r.get("status") in _LIVE_STATES and not r.get("_handed_unsettled"))


def handed_off_units() -> set[str]:
    """The per-turn carry: the units this process carried to their step boundaries and handed over since (recorded as
    handed off), while it may still carry others. The next gateway resumes each of these at once."""
    with _records_lock:
        return {i for i, r in _records.items() if r.get("_handoff") and r.get("_handoff_boundary")
                and (r.get("status") == "handed_off" or r.get("_handed_unsettled"))}


def adopt_handed_off_delegations(make_runner: Callable[[dict], tuple], only: Optional[Iterable[str]] = None) -> int:
    """Gateway start: claim this home's ``handed_off`` units (only those of ``only`` when given: what a carrying
    gateway handed over so far, while it still carries the others) and run each as a live unit of this process.

    ``make_runner(unit)`` receives the unit's record fields plus ``kept`` (task_index -> entry of a child that
    already finished) and returns ``(runner, interrupt_fn, progress_fn, handoff_fn)``. The runner's combined result
    finalizes the unit like a first run: one completion event and the usual delivery. The claim is one conditional
    update, so two processes never both adopt a unit. Returns how many were adopted."""
    require_ledger_owner()
    if not _ledger_exists():
        return 0
    try:
        from gateway.status import get_process_start_time
        owner_started_at = get_process_start_time(os.getpid())
    except Exception:
        owner_started_at = None
    from persistence.authority.coordination import OwnerStamp
    now = time.time()
    with _DB_LOCK, _ledger() as store:
        from persistence import DelegationId
        claimed = store.coordination.claim_handed_off_delegations(
            owner=OwnerStamp(pid=os.getpid(), started_at=owner_started_at), now=now,
            delegation_ids=None if only is None else [DelegationId(i) for i in only])
    if claimed:
        from gateway.resume_admission import mark_takeover
        mark_takeover()
    for row in claimed:
        delegation_id, session_key, origin_ui, parent_id = (row.delegation_id, row.origin_session,
                                                             row.origin_ui_session_id, row.parent_session_id)
        dispatched_at, origin_sid = row.dispatched_at, row.origin_session_id
        task, partial = dict(row.task or {}), dict(row.result or {})
        kept = {r["task_index"]: r for r in partial.get("results") or []
                if isinstance(r, dict) and isinstance(r.get("task_index"), int)}
        spec = task.get("handoff") if isinstance(task.get("handoff"), dict) else {}
        record: dict[str, Any] = {
            "delegation_id": delegation_id, "goal": task.get("goal", ""), "goals": list(task.get("goals") or []),
            "context": task.get("context"), "toolsets": task.get("toolsets"), "role": task.get("role"),
            "model": task.get("model"), "session_key": session_key or "", "origin_ui_session_id": origin_ui or "",
            "origin_session_id": origin_sid or "", "parent_session_id": parent_id,
            **{k: task[k] for k in _ROUTING_KEYS if task.get(k)},
            "status": "running", "dispatched_at": dispatched_at or now, "completed_at": None, "is_batch": True,
            "slot_key": spec.get("slot_key") or delegation_id, "handoff": spec,
            **({"task_transcripts": dict(task["task_transcripts"])} if task.get("task_transcripts") else {}),
            **({"task_indexes": list(task["task_indexes"])} if task.get("task_indexes") is not None else {}),
            "_adopted": True, "_finished_children": dict(kept), "_context": contextvars.copy_context(),
            "_progress_token": None, "_progress_ts": now, "_interrupted_at": None,
            "_home": hermes_home_key(get_hermes_home())}
        hold = record["_stall_hold"] = StallHold(record)
        try:
            runner, interrupt_fn, progress_fn, handoff_fn = make_runner(
                {**record, "kept": dict(kept), "stall_hold": hold})
            from gateway.resume_admission import gated_unit
            runner, interrupt_fn, handoff_fn = gated_unit(runner, interrupt_fn, handoff_fn, waiting=hold)
        except Exception as exc:
            logger.warning("Async delegation %s: cannot resume after the restart", delegation_id, exc_info=True)
            fallback = _handoff_fallback_result(record, kept, f"Could not be resumed after a gateway restart: {exc}")
            runner, interrupt_fn, progress_fn, handoff_fn = (lambda f=fallback: f), None, None, None
        record.update(interrupt_fn=interrupt_fn, progress_fn=progress_fn,
                      **({"handoff_fn": handoff_fn} if callable(handoff_fn) else {}))
        if spec.get("queued"):  # it never started: queue it again, behind nothing older than itself
            record.update(status="queued", _queued_seq=next(_queue_seq), _persisted=True,
                          _max_async_children=int(spec.get("max_async_children") or _DEFAULT_MAX_ASYNC_CHILDREN),
                          _max_total=int(spec.get("max_total") or 0),
                          _queued_run=(runner, _batch_status, _batch_crash, " batch"),
                          _launcher=propagate_context_to_thread(lambda fn: fn()))
            with _records_lock:
                _records[delegation_id] = record
            logger.info("Adopted queued background delegation %s from the previous gateway", delegation_id)
            continue
        with _records_lock:
            _records[delegation_id] = record
            live_units = sum(1 for r in _records.values() if r.get("status") in _LIVE_STATES)
        try:
            _submit_worker(_get_executor(max(_DEFAULT_MAX_ASYNC_CHILDREN, live_units)), delegation_id, runner,
                           _batch_status, _batch_crash, " batch", record["dispatched_at"])
        except Exception as exc:  # pragma: no cover - pool submit failure is rare
            logger.error("Async delegation %s: could not schedule the resumed unit", delegation_id, exc_info=True)
            _finalize(delegation_id, _handoff_fallback_result(record, kept, f"Could not be resumed: {exc}"), "error")
            continue
        if progress_fn is not None:
            _ensure_stale_monitor()
        logger.info("Adopted background delegation %s from the previous gateway", delegation_id)
    _start_queued()
    return len(claimed)


# ── Stale monitor ───────────────────────────────────────────────────────────
def _ensure_stale_monitor() -> None:
    """Start (once) the stale-delegation monitor thread. One daemon thread serves
    every dispatch; it exits when no monitorable records remain and is restarted
    by the next dispatch with a ``progress_fn``."""
    global _monitor_thread
    with _monitor_lock:
        if _monitor_thread is not None and _monitor_thread.is_alive():
            return
        _monitor_stop.clear()
        _monitor_thread = threading.Thread(
            target=_stale_monitor_loop, name="async-delegate-stale-monitor", daemon=True)
        _monitor_thread.start()


def _sweep_stale_locked(now: float):
    """One monitor pass over ``_records``; caller holds ``_records_lock``. Returns
    ``(stalled, expired, any_monitorable)``: newly-stalling ``(delegation_id, quiet_for, in_tool)``
    tuples, stalling ids past the grace window, and whether anything is left to monitor."""
    stalled, expired, any_monitorable = [], [], False  # (delegation_id, quiet_for, in_tool) / ids past grace
    for record in _records.values():
        status = record.get("status")
        if status == "stalling":
            any_monitorable = True
            if now - (record.get("_interrupted_at") or now) >= _STALL_GRACE_SECONDS:
                expired.append(record["delegation_id"])
            continue
        progress_fn = record.get("progress_fn")
        if status != "running" or progress_fn is None:
            continue
        any_monitorable = True
        if not record.get("_started"):
            continue  # queued behind a full pool: not stalled, but keep the monitor alive for when it starts
        if (hold := record.get("_stall_hold")) is not None and hold.held():
            continue
        try:
            token, in_tool = progress_fn()
        except Exception:
            # An unreadable child must not look permanently healthy —
            # keep the last timestamp running instead of refreshing it.
            token, in_tool = record.get("_progress_token"), False
        if token != record.get("_progress_token"):
            record.update(_progress_token=token, _progress_ts=now)
            continue
        quiet_for = now - (record.get("_progress_ts") or now)
        limit = _STALE_IN_TOOL_SECONDS if in_tool else _STALE_IDLE_SECONDS
        if quiet_for >= limit:
            # Stall context feeds the terminal event and status listings.
            record.update(
                status="stalling", _interrupted_at=now, _stall_quiet_seconds=round(quiet_for, 2),
                _stall_threshold_seconds=limit, _stall_in_tool=bool(in_tool))
            stalled.append((record["delegation_id"], quiet_for, in_tool))
    return stalled, expired, any_monitorable


def _call_interrupt(fn, msg: str, *args) -> bool:
    """Invoke an ``interrupt_fn``; True on success, else debug-log ``msg`` (+ exc)."""
    if not callable(fn):
        return False
    try:
        fn()
        return True
    except Exception as exc:
        logger.debug(msg, *args, exc)
        return False


def _stale_monitor_loop() -> None:
    """Sweep running delegations for stalled progress. A changed progress token refreshes the
    record's timestamp; a frozen token past the idle/in-tool threshold marks the record
    ``stalling`` and calls ``interrupt_fn``; a ``stalling`` record still unreturned after the
    grace window is force-finalized with a terminal ``stalled`` event."""
    while not _monitor_stop.wait(_STALE_CHECK_INTERVAL):
        now = time.time()
        with _records_lock:
            stalled, expired, any_monitorable = _sweep_stale_locked(now)
        for delegation_id, quiet_for, in_tool in stalled:
            logger.warning("Async delegation %s made no progress for %.0fs "
                           "(in_tool=%s) — interrupting; grace window %.0fs",
                           delegation_id, quiet_for, in_tool, _STALL_GRACE_SECONDS)
            with _records_lock:
                fn = (_records.get(delegation_id) or {}).get("interrupt_fn")
            _call_interrupt(fn, "Async delegation %s stall interrupt failed: %s", delegation_id)
        for delegation_id in expired:
            with _records_lock:
                ctx = (_records.get(delegation_id) or {}).get("_context") or contextvars.copy_context()
            ctx.run(_finalize, delegation_id, lambda rec, d=delegation_id: _stalled_result(d, rec), "stalled")
        if not any_monitorable:
            return


def _stalled_error_text(event_record: dict[str, Any]) -> str:
    """Human wording for a force-finalized stall. This string reaches the user (CLI timeline, Desktop
    async-result card), so it names the task, how long it was silent, and what to do — no issue
    numbers or worker internals (those stay in the log line and the stall_* metadata)."""
    goal = " ".join(str(event_record.get("goal") or "").split())
    label = f'Background task "{goal[:120]}"' if goal else "The background task"
    quiet = float(event_record.get("_stall_quiet_seconds") or 0)
    silence = f" after {round(quiet / 60)} min of no progress" if quiet >= 60 else ""
    return (f"{label} stopped responding{silence} and was cancelled. Nothing else was affected; "
            "ask me to run it again if you still need it.")


def _stall_meta(event_record: dict[str, Any]) -> dict[str, Any]:
    """Structured stall context: lets parents/UIs tell a stall-monitor stop from other outcomes
    without parsing the error string."""
    stall_in_tool = event_record.get("_stall_in_tool")
    return {
        "stalled_after_quiet_seconds": event_record.get("_stall_quiet_seconds"),
        "stall_threshold_seconds": event_record.get("_stall_threshold_seconds"),
        "stall_phase": "in_tool" if stall_in_tool else "idle" if stall_in_tool is not None else None,
        "stall_grace_seconds": _STALL_GRACE_SECONDS}


def _stalled_result(delegation_id: str, event_record: dict[str, Any]) -> dict[str, Any]:
    """Synthetic terminal result for a stalling delegation whose runner never returned."""
    completed_at = event_record.get("completed_at") or time.time()
    duration = round(completed_at - (event_record.get("dispatched_at") or completed_at), 2)
    error = _stalled_error_text(event_record)
    logger.error("Async delegation %s force-finalized as stalled after %.0fs", delegation_id, duration)
    stall_meta = _stall_meta(event_record)
    if event_record.get("is_batch"):
        return {**_batch_crash(error, duration), **stall_meta}
    return {**_single_crash(error, duration), "status": "stalled", "exit_reason": "stalled", **stall_meta}


# ── Observability + control ─────────────────────────────────────────────────
def _children_activity_from_token(token: Any, now: float) -> Optional[list]:
    """Parse a progress token into per-child activity dicts (best-effort): delegate_tool
    emits one ``(api_call_count, current_tool, last_activity_ts)`` tuple per child;
    foreign token shapes degrade to ``None`` entries."""
    try:
        parts = list(token)
    except TypeError:
        return None
    out: list[Optional[dict[str, Any]]] = []
    for part in parts:
        if not (isinstance(part, (list, tuple)) and len(part) >= 2):
            out.append(None)
            continue
        entry: dict[str, Any] = {"api_calls": part[0], "current_tool": part[1]}
        if len(part) >= 3 and isinstance(part[2], (int, float)):
            entry["seconds_since_activity"] = round(max(0.0, now - float(part[2])), 1)
        out.append(entry)
    return out


def list_async_delegations() -> list[dict[str, Any]]:
    """Snapshot of async delegations (running + recently completed) without callables or private
    monitor bookkeeping; adds computed live fields for UIs (``seconds_since_progress``,
    ``children_activity``/``in_tool`` sampled from ``progress_fn``) and stall context once tripped.

    Safe to call from any thread. See #51690.
    """
    now = time.time()
    samplers: dict[str, Callable] = {}
    with _records_lock:
        items = []
        order = sorted((r.get("_queued_seq", 0), r["delegation_id"]) for r in _records.values()
                       if r.get("status") == "queued")
        positions = {delegation_id: k + 1 for k, (_, delegation_id) in enumerate(order)}
        for r in _records.values():
            item = {k: v for k, v in r.items()
                    if k not in {"interrupt_fn", "progress_fn", "handoff", "handoff_fn"} and not k.startswith("_")}
            status = r.get("status")
            if status == "queued":
                item["queue_position"] = positions.get(r["delegation_id"])
            if status in _ACTIVE_STATES:
                if r.get("_progress_ts"):
                    item["seconds_since_progress"] = round(now - r["_progress_ts"], 1)
                if callable(r.get("progress_fn")):
                    samplers[r["delegation_id"]] = r["progress_fn"]
            if status in ("stalling", "stalled"):
                for src, dst in _STALL_FIELD_MAP:
                    if r.get(src) is not None:
                        item[dst] = r.get(src)
            items.append(item)
    # Sample OUTSIDE the lock — progress_fn reads child-agent attributes and a
    # slow/broken sampler must not block every dispatch/finalize.
    for item in items:
        fn = samplers.get(item.get("delegation_id"))
        if fn is None:
            continue
        try:
            token, in_tool = fn()
        except Exception:
            continue
        activity = _children_activity_from_token(token, now)
        if activity is not None:
            item["children_activity"] = activity
        item["in_tool"] = bool(in_tool)
    return items


def _interrupt_records(targets: list[dict[str, Any]], caller: str, reason: str, msg: str) -> int:
    """Call ``interrupt_fn`` on each record; log ``msg`` once; returns how many succeeded."""
    for record in targets:
        lease = record.get("_approval_lease")
        if lease is not None:
            lease.release()
    count = sum(
        _call_interrupt(r.get("interrupt_fn"), "%s: %s interrupt failed: %s", caller, r.get("delegation_id"))
        for r in targets)
    if count:
        logger.info(msg, count, reason)
    return count


def interrupt_all(reason: str = "shutdown", *, resumable: bool = False) -> int:
    """Signal every running async delegation to stop (``/stop``, shutdown). Returns how
    many. The child still emits a completion event (status='interrupted') via the
    normal finalize path. ``resumable`` (gateway shutdown): a restart, not a person, stops
    them, so each child keeps a resumable record (``delegate_tool_resumable``)."""
    if resumable:
        from tools.delegate_tool_resumable import note_gateway_shutdown
        note_gateway_shutdown()
    with _records_lock:
        targets = [r for r in _records.values() if r.get("status") in _STOPPABLE_STATES]
    return _interrupt_with_queued(targets, "interrupt_all", reason, "Interrupted %d async delegation(s) (%s)")


def _interrupt_with_queued(targets: list[dict[str, Any]], caller: str, reason: str, msg: str) -> int:
    """``_interrupt_records``, then start each stopped queued unit at once so its children settle as interrupted."""
    queued = [r["delegation_id"] for r in targets if r.get("status") == "queued"]
    count = _interrupt_records(targets, caller, reason, msg)
    if queued:
        _start_queued(force=queued)
    return count


def interrupt_for_session(
    session_key: str = "", origin_ui_session_id: str = "", parent_session_id: str = "", reason: str = "session_end",
) -> int:
    """Signal running async delegations owned by ONE ending session to stop (any
    selector matches, see ``_session_records``). Returns how many."""
    targets = _session_records(_STOPPABLE_STATES, session_key, origin_ui_session_id, parent_session_id)
    # Its children already waiting to resume must not wake up after the person stopped or closed it.
    from tools.delegate_tool_auto_resume import supersede_for_session
    try:
        supersede_for_session(session_key=session_key, origin_ui_session_id=origin_ui_session_id,
                              parent_session_id=parent_session_id, reason=reason)
    except Exception:  # health: allow BLE001 -- the interrupt itself must still run
        logger.warning("could not cancel automatic resumes for an ending session", exc_info=True)
    return _interrupt_with_queued(
        targets, "interrupt_for_session", reason, "Interrupted %d async delegation(s) for ending session (%s)")


def refuse_for_session(token: Any, *, session_key: str = "", parent_session_ids=()) -> None:
    """Refuse new dispatches for ONE closing session (any selector matches) until ``allow_for_session``.
    Set before ``interrupt_for_session``: a dispatch registered first is interrupted, a later one refused."""
    fence = {("session_key", session_key)} if session_key else set()
    fence.update(("parent_session_id", parent) for parent in parent_session_ids if parent)
    with _records_lock:
        _unfence(token)
        _refused[token] = frozenset(fence)
        for selector in fence:
            _refused_by.setdefault(selector, set()).add(token)


def refused_for_session(token: Any) -> bool:
    """Whether *token*'s session is closed to new dispatches (``refuse_for_session``, not yet lifted)."""
    with _records_lock:
        return token in _refused


def refused_dispatch(delegation_ids) -> bool:
    """Whether the session that dispatched any of *delegation_ids* is closed to new dispatches: its
    record's own route or parent row is refused, as a new dispatch from it would be."""
    with _records_lock:
        records = [_records[i] for i in delegation_ids if i in _records]
        return any((field, record.get(field)) in _refused_by for record in records for field in _FENCED_FIELDS)


def dispatching_sessions(delegation_ids) -> Optional[set]:
    """The ``parent_session_id`` of each of *delegation_ids*' records, or None when any record is not in this
    process (a completion replayed after a restart) or names no parent."""
    with _records_lock:
        records = [_records.get(i) for i in delegation_ids]
    parents = {record.get("parent_session_id") for record in records if record is not None}
    if not delegation_ids or None in records or not all(isinstance(p, str) and p for p in parents):
        return None
    return parents


def allow_for_session(token: Any) -> None:
    """Lift ONE session's refusal: a viewer attached again, or the owner retired its live state."""
    with _records_lock:
        _unfence(token)


def _unfence(token: Any) -> None:
    """Drop *token*'s refusal; caller holds ``_records_lock``."""
    for selector in _refused.pop(token, ()):
        tokens = _refused_by[selector]
        tokens.discard(token)
        if not tokens:
            del _refused_by[selector]


def _reset_for_tests() -> None:
    """Test-only: clear all state and tear down the executor + monitor."""
    global _executor, _executor_max_workers, _monitor_thread
    with _executor_lock:
        if _executor is not None:
            _executor.shutdown(wait=False)
        _executor = None
        _executor_max_workers = 0
    _monitor_stop.set()
    with _monitor_lock:
        thread, _monitor_thread = _monitor_thread, None
    if thread is not None and thread.is_alive():
        thread.join(timeout=2)
    with _records_lock:
        _records.clear()
        _refused.clear()
        _refused_by.clear()
    with _orphan_lock:
        _offered.clear()
        _startup_replayed.clear()
        _last_orphan_sweep.clear()
        _reoffered_at.clear()
    with _held_lock:
        _held_copies.clear()
