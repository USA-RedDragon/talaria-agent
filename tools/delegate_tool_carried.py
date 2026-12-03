"""Subagents a carrying gateway still runs, as the next gateway lists and controls them.

With ``gateway.restart_turn_handoff_per_turn`` and ``delegation.restart_handoff`` the old gateway (the carrier,
``gateway/turn_carry.py``) releases the profile at once and runs its background subagents on to their step boundaries
before it hands them over; their parent chats run on the next gateway meanwhile. The carrier publishes the roster of
its live children (:func:`snapshot`) on the carry's relay, and the next gateway mirrors it into its own registry
(:func:`sync`) as records marked ``carried``, so ``delegate_task(action='list')``, the hub's ``subagent.list`` and
roster, and the plugins' running-subagent snapshot (``agent_send``) list them with their real status. Their agent
(:class:`CarriedAgent`) forwards a steer or stop to the carrier, which applies it to its own record (:func:`apply`).

A mirrored record never replaces or removes a record of this process: once the next gateway resumed the child, its
own record wins.
"""
from __future__ import annotations

import threading
import weakref
from typing import Any, Callable, Optional

# The record fields the carrier publishes (never the agent, nor the carrier's transport-bound owner fields).
SNAPSHOT_FIELDS = (
    "subagent_id", "parent_id", "depth", "goal", "context", "delegation_id", "model", "started_at", "status",
    "tool_count", "last_tool", "last_preview", "accepting_steer", "waiting_on", "owner_agent_session_id",
    "ancestor_owner_session_ids",
)

_lock = threading.Lock()
# carrier key -> subagent ids mirrored for it
_mirrored: dict[str, set[str]] = {}


def _jsonable(value: Any) -> Any:
    import json
    try:
        json.dumps(value)
        return value
    except (TypeError, ValueError):
        return str(value)


def snapshot() -> list[dict[str, Any]]:
    """The carrier's side: its live children (``_active_subagents``), as plain data, by subagent id."""
    from tools.delegate_tool_registry import _active_subagents, _active_subagents_lock
    with _active_subagents_lock:
        records = [dict(r) for r in _active_subagents.values() if not r.get("carried")]
    rows = []
    for record in records:
        if not record.get("subagent_id"):
            continue
        row = {key: _jsonable(record[key]) for key in SNAPSHOT_FIELDS if record.get(key) is not None}
        agent = record.get("agent")
        for key, attr in (("session_id", "session_id"), ("live_transcript", "_live_transcript_path")):
            value = getattr(agent, attr, None)
            if isinstance(value, str) and value:
                row[key] = value
        rows.append(row)
    return sorted(rows, key=lambda r: str(r["subagent_id"]))


class CarriedAgent:
    """The live agent of a mirrored record: what the registry's readers and controls use of a child's agent."""

    def __init__(self, subagent_id: str, send: Callable[[dict], None], store: Any):
        self.subagent_id = subagent_id
        self._send = send
        self._session_db = store  # the profile's store: the hub roster's ownership check reads it
        self.session_id: Optional[str] = None
        self._live_transcript_path: Optional[str] = None

    def steer(self, text: str, *, authorship: Optional[dict] = None) -> bool:
        op = {"op": "subagent_steer", "subagent_id": self.subagent_id, "text": text}
        if authorship:
            op["authorship"] = dict(authorship)
        self._send(op)
        return True

    def hard_interrupt(self, message: Optional[str] = None) -> bool:
        self._send({"op": "subagent_stop", "subagent_id": self.subagent_id})
        return True

    interrupt = hard_interrupt


def sync(key: str, rows: list[dict[str, Any]], send: Callable[[dict], None], store: Any) -> None:
    """The next gateway's side: mirror the carrier *key*'s latest roster into the registry."""
    from tools.delegate_tool_registry import _active_subagents, _active_subagents_lock
    rows = [r for r in rows if isinstance(r, dict) and isinstance(r.get("subagent_id"), str) and r["subagent_id"]]
    with _lock, _active_subagents_lock:
        listed = {r["subagent_id"] for r in rows}
        for sid in _mirrored.get(key, set()) - listed:
            record = _active_subagents.get(sid)
            if record is not None and record.get("carried_by") == key:
                del _active_subagents[sid]
        mirrored = set()
        for row in rows:
            sid = row["subagent_id"]
            record = _active_subagents.get(sid)
            if record is not None and record.get("carried_by") != key:
                continue  # this process runs it (resumed here): its own record wins
            agent = record["agent"] if record is not None else CarriedAgent(sid, send, store)
            agent.session_id = row.get("session_id")
            agent._live_transcript_path = row.get("live_transcript")
            fresh = {k: row[k] for k in SNAPSHOT_FIELDS if k in row}
            fresh.update(agent=agent, carried=True, carried_by=key, accepting_steer=bool(row.get("accepting_steer")))
            if record is None:
                _active_subagents[sid] = fresh
            else:
                record.clear()
                record.update(fresh)
            mirrored.add(sid)
        # A grandchild's spawn ancestry runs through its parent's agent, as for a child of this process.
        for sid in mirrored:
            record = _active_subagents[sid]
            parent = _active_subagents.get(record.get("parent_id") or "")
            if parent is not None and parent.get("carried_by") == key:
                record["agent"]._delegate_parent_ref = weakref.ref(parent["agent"])
        _mirrored[key] = mirrored


def clear(key: str) -> None:
    """The carrier exited: its mirrored records go."""
    sync(key, [], lambda _op: None, None)
    with _lock:
        _mirrored.pop(key, None)


def apply(op: dict[str, Any]) -> bool:
    """The carrier's side: a steer or stop the next gateway forwarded for one of its children. True when applied."""
    from tools.delegate_tool_registry import (
        _active_subagents, _active_subagents_lock, interrupt_subagent, steer_record_locked,
    )
    sid = op.get("subagent_id")
    if not isinstance(sid, str) or not sid:
        return False
    if op.get("op") == "subagent_stop":
        with _active_subagents_lock:
            record = _active_subagents.get(sid)
        return record is not None and not record.get("carried") and interrupt_subagent(sid)
    if op.get("op") != "subagent_steer":
        return False
    text = str(op.get("text") or "")
    if not text.strip():
        return False
    from agent.authorship import AGENT_MESSAGE, injected, normalize
    authorship = normalize(op.get("authorship")) or injected(AGENT_MESSAGE)
    with _active_subagents_lock:
        record = _active_subagents.get(sid)
        if record is None or record.get("carried") or not record.get("accepting_steer", False):
            return False
        return bool(steer_record_locked(record, text, authorship))
