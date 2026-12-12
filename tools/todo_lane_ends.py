"""A subagent lane's end, written onto its parent's durable todo list.

A parent plans lanes in its todo list (one item per lane, ``owner`` = the subagent id), but nothing told the list
when a lane's run ended. The item kept saying ``blocked [owner sa-...]`` after the subagent finished, was stopped
by the parent, or died with its gateway, and every compaction replayed it as if a lane were still on it. Lanes the
parent stopped that had no item at all left no trace once the summary dropped them. Found live in Jacob's relift
chat (2026-12-06): Windows CI, the x86-64 corpus and Tux Racer, and the GB/GBA/NDS/N64 lanes sat idle for a day.

``note_end`` runs at each run's end (``delegate_tool_resumable.record_stop``) and for each run boot recovery finds
abandoned (``async_delegation.recover_abandoned_delegations``): every open item the subagent owns gets ``ended``
(how and when), and a lane that did not complete and owns no open item gets a ``blocked`` item of its own. The
post-compaction snapshot shows these as ENDED (``TodoStore.format_for_injection``) until the parent continues the
lane (``note_running`` clears the mark), gives the item to another owner, or closes it. Best effort: a list that
cannot be written never fails the run's stop.
"""

from __future__ import annotations

import logging
import time
from typing import Any, Iterable, Optional

logger = logging.getLogger(__name__)

_OPEN = ("pending", "in_progress", "blocked")
_GOAL_CHARS = 300


def describe(entry: Optional[dict[str, Any]], cause: Optional[str] = None) -> Optional[str]:
    """How the run ended, for the item; None when it completed (an item it owns is then only marked, not added)."""
    entry = entry or {}
    status, reason = entry.get("status"), entry.get("failure_reason")
    if status == "completed" and entry.get("exit_reason") in (None, "completed"):
        return None
    if entry.get("exit_reason") == "handed_off":
        return "carried over a restart (handed to the next gateway)"
    if cause == "gateway_shutdown":
        return "stopped by a gateway restart"
    if status == "interrupted":
        return "stopped (by you or the user)"
    if status == "unknown":
        return "its process died (crash or restart) before it finished"
    if status == "completed":
        return f"ended early ({entry.get('exit_reason')})"
    return f"failed{f' ({reason})' if reason else ''}"


def _stamp(how: str) -> str:
    return f"{how}, {time.strftime('%Y-%m-%d %H:%M %Z', time.localtime())}"


def _lane_item(subagent_id: str, goal: Optional[str], how: str) -> dict[str, Any]:
    goal = " ".join(str(goal or "").split())
    if len(goal) > _GOAL_CHARS:
        goal = goal[:_GOAL_CHARS] + "…"
    return {"id": f"lane-{subagent_id}", "status": "blocked", "owner": subagent_id, "ended": _stamp(how),
            "content": f"Lane {subagent_id}: {goal or '(goal not recorded)'}",
            "notes": f"The harness added this when the lane {how.split(' (')[0]}. Continue it with delegate_task("
                     f"action='continue', subagent_id='{subagent_id}'), re-dispatch it, or close this item."}


def _owners(record: dict[str, Any]) -> tuple[Optional[str], list[str]]:
    """``(parent, every owner)``: the session that spawned the run (None when not recorded and several sessions
    own it), and every session whose items it may own (its ancestors' lists included)."""
    parent = str(record.get("parent_session_id") or "") or None
    owners = [str(o) for o in record.get("owners") or () if o]
    if parent is None and len(owners) == 1:
        parent = owners[0]
    return parent, ([parent] if parent else []) + [o for o in owners if o != parent]


def with_store(target: Any, fn) -> Any:
    """``fn(store)`` on the full store of *target* (a ``state.db`` path, a profile scope or an open handle)."""
    if target is None:
        return None
    if callable(getattr(getattr(target, "sessions", None), "update_todos", None)):
        return fn(target)
    from pathlib import Path

    from persistence import ProfileScope
    from persistence_assembly import open_persistence, profile_scope
    scope = target if isinstance(target, ProfileScope) else profile_scope(home=Path(target).parent)
    try:
        with open_persistence(scope, eager=True) as store:
            return fn(store)
    except Exception:
        logger.debug("lane end: no store at %s", target, exc_info=True)
        return None


def note_end(db: Any, subagent_id: str, record: dict[str, Any], entry: Optional[dict[str, Any]],
             cause: Optional[str] = None) -> bool:
    """Mark the end of *subagent_id*'s run on its parent's list (see the module doc). True when a list changed."""
    from tools import todo_durable
    from tools.todo_tool import TodoStore

    if db is None or not subagent_id or not callable(getattr(getattr(db, "sessions", None), "update_todos", None)):
        return False
    how = describe(entry, cause)
    done = how is None
    parent, owners = _owners(record)
    changed = False
    for owner in owners:
        try:
            target = db.lineage.tip(owner) or owner
        except Exception:
            target = owner

        def mutate(store, how=how, is_parent=owner == parent):
            items = store.read()
            mine = [i for i in items if i.get("owner") == subagent_id and i.get("status") in _OPEN]
            if mine:
                stamp = _stamp(how or "completed its run")
                return store.write([{"id": i["id"], "ended": stamp} for i in mine], merge=True)
            if done or not items or not is_parent:
                return None  # finished with nothing open, a parent that keeps no list, or not its own lane
            return store.write([_lane_item(subagent_id, record.get("goal"), how)], merge=True)

        try:
            changed |= todo_durable.transact(db, target, TodoStore(), mutate, origin="subagent") is not None
        except Exception:
            logger.debug("lane end not recorded on %s for %s", target, subagent_id, exc_info=True)
    return changed


def note_running(db: Any, subagent_id: str, owners: Iterable[str]) -> None:
    """The lane runs again (a continue): clear the ``ended`` mark on the items it owns."""
    from tools import todo_durable
    from tools.todo_tool import TodoStore

    if db is None or not subagent_id or not callable(getattr(getattr(db, "sessions", None), "update_todos", None)):
        return
    for owner in [o for o in owners if o]:
        try:
            target = db.lineage.tip(owner) or owner
        except Exception:
            target = owner

        def mutate(store):
            marked = [i for i in store.read() if i.get("owner") == subagent_id and i.get("ended")]
            if not marked:
                return None
            # A merge sets fields; an emptied ``ended`` drops it (TodoStore._merge).
            return store.write([{"id": i["id"], "ended": ""} for i in marked], merge=True)

        try:
            todo_durable.transact(db, target, TodoStore(), mutate, origin="subagent")
        except Exception:
            logger.debug("lane restart not recorded on %s for %s", target, subagent_id, exc_info=True)
