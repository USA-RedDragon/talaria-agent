"""``process_manage(action="handoff")``: a subagent hands a running background process to its parent."""

from __future__ import annotations

import time
from typing import Any, Optional

_MAX_HANDOFFS_PER_CHILD = 3


def handoff_process(session_id: str, args: dict, task_id: Optional[str]) -> dict:
    """Subagent-only: transfer a running background process to the parent agent so its completion is delivered THERE
    (child-owned process notices are suppressed and child teardown kills what it owns). Validated against the live spawn
    tree: the caller must be a registered child and must own the process; anything else is an error, never a silent
    no-op, so a PID mentioned in prose can't masquerade as a transfer."""
    from tools.process_registry import process_registry
    from tools.delegate_tool_registry import _active_subagents, _active_subagents_lock
    from tools.terminal_tool import _resolve_container_task_id
    with _active_subagents_lock:
        record = _active_subagents.get(str(task_id or ""))
    child = record.get("agent") if record else None
    if args.get("resume_on_exit"):
        return _watch_process(session_id, args, str(task_id or ""), child)
    parent_ref = getattr(child, "_delegate_parent_ref", None)
    parent = parent_ref() if callable(parent_ref) else None
    if parent is None:
        return {"error": "handoff is only available to a running subagent with a live parent; you are not one."}
    parent_owner = str(getattr(parent, "_current_task_id", "") or getattr(parent, "session_id", "") or "")
    if not parent_owner:
        return {"error": "parent has no process owner id yet; retry after the parent's turn has started."}
    handed = getattr(child, "_handed_off_processes", None)
    if handed is None:
        handed = child._handed_off_processes = []
    if len(handed) >= _MAX_HANDOFFS_PER_CHILD:
        return {"error": f"handoff cap reached ({_MAX_HANDOFFS_PER_CHILD} per subagent); wait on or kill the rest yourself."}
    note = str(args.get("data") or "").strip()
    if not note:
        return {"error": "handoff requires `data`: one sentence saying what the process is for and what the parent should do with its result."}
    session = process_registry.transfer_ownership(
        session_id, from_owner=str(task_id or ""), to_owner=parent_owner,
        to_task_id=_resolve_container_task_id(parent_owner),
        to_session_key=str(getattr(parent, "session_id", "") or ""), note=note)
    if session is None:
        return {"error": f"cannot hand off {session_id}: not a running process you own (already exited? read its result "
                         "with poll/log and report it instead)."}
    handed.append({"session_id": session.id, "command": session.command, "note": note})
    return {"status": "handed_off", "session_id": session.id, "command": session.command,
            "note": "Your parent now owns this process and will receive its completion; you will not. Mention the handoff "
                    "in your final answer."}


def _watch_process(session_id: str, args: dict, task_id: str, child: Any) -> dict:
    """Subagent-only ``handoff`` with ``resume_on_exit``: keep the process and have Hermes resume the subagent with
    its result when it exits. The same command handed off twice returns the first watch."""
    if child is None:
        return {"error": "resume_on_exit is only available to a running subagent; you are not one."}
    from tools.delegate_tool_config import _get_max_wait_hours
    from tools.delegate_tool_wait import WAIT_NOTE, watch
    from tools.process_registry import process_registry
    session = process_registry.get(session_id)
    if session is None or session.exited or session.owner_task_id != task_id:
        return {"error": f"cannot watch {session_id}: not a running process you own (already exited? read its result "
                         "with poll/log instead)."}
    session.awaited = True   # handed off to wait for its exit: a bounded job
    entry = watch(child, session, str(args.get("data") or "").strip(), _get_max_wait_hours())
    if entry.get("error"):
        return entry
    return {"status": "watching" if entry["created"] else "already_watched", "session_id": entry["session_id"],
            "command": entry["command"], "max_wait_hours": _get_max_wait_hours(), "note": WAIT_NOTE}


def wait_for_agent(args: dict, task_id: Optional[str]) -> dict:
    """Subagent-only ``wait_agent``: keep the subagent as waiting (not done) when it ends its turn, until an agent
    message from ``from_agent`` arrives or ``timeout`` seconds pass (``delegation.max_wait_hours`` at most)."""
    from tools.delegate_tool_config import _get_max_wait_hours
    from tools.delegate_tool_registry import _active_subagents, _active_subagents_lock
    from tools.delegate_tool_wait import AGENT_WAIT_NOTE, watch_agent
    with _active_subagents_lock:
        record = _active_subagents.get(str(task_id or ""))
    child = record.get("agent") if record else None
    if child is None:
        return {"error": "wait_agent is only available to a running subagent; you are not one."}
    limit = float(_get_max_wait_hours()) * 3600.0
    try:
        timeout = float(args.get("timeout") or limit)
    except (TypeError, ValueError):
        return {"error": "timeout must be a number of seconds."}
    timeout = min(max(timeout, 1.0), limit)
    entry = watch_agent(child, str(args.get("from_agent") or ""), str(args.get("data") or "").strip(), timeout)
    if entry.get("error"):
        return entry
    return {"status": "waiting_for_agent_message" if entry["created"] else "already_waiting",
            "waiting_for": entry["command"], "timeout_seconds": int(entry["deadline"] - time.time()),
            "note": AGENT_WAIT_NOTE}


def watch_released_wait(session_id: str, result: dict, task_id: Optional[str]) -> dict:
    """A released ``wait`` promises "you will be notified on exit", which holds only for a process of a top-level
    chat. A subagent's job is watched only through ``handoff`` with ``resume_on_exit``, so a subagent whose wait was
    released gets that watch here: the job it was waiting on is then watched when its turn ends, and the subagent is
    woken with the exit."""
    if not (isinstance(result, dict) and result.get("status") == "interrupted" and result.get("process_running")):
        return result
    released_by = result.pop("released_by", None)
    from tools.delegate_tool_registry import _active_subagents, _active_subagents_lock
    with _active_subagents_lock:
        record = _active_subagents.get(str(task_id or ""))
    child = record.get("agent") if record else None
    if child is None:
        return result
    watched = _watch_process(session_id, {"data": "released wait"}, str(task_id), child)
    if released_by:
        result["note"] = released_by + (" Check the process again with process_manage before you finish."
                                        if watched.get("error") else
                                        " Hermes watches the process for you: when you end your turn you are woken "
                                        "with its exit code and output.")
        return result
    if watched.get("error"):
        result["note"] = ("User sent a new message -- wait released; the process is still running. Respond to the "
                          "user now, and check the process again with process_manage before you finish.")
        return result
    result["note"] = ("User sent a new message -- wait released; the process is still running and Hermes watches it "
                      "for you. Respond to the user now; when you end your turn you are woken with its exit code "
                      "and output.")
    return result
