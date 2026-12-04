"""Prompts a restart handed to this gateway (``gateway.restart_turn_handoff_boundary``).

A turn parked on a clarify question or an approval card when the previous gateway exited is resumed here:
the tool call that raised the prompt runs again. Before that, the gateway registers the prompt again under
its old id (``add_clarify`` / ``add_approval``), so the card the user sees stays answerable, and an answer
given to the old gateway after the handoff is applied here once. When the resumed call raises the same
question or the same approval, it adopts that entry (``take_clarify`` / ``take_approval``) instead of
asking again: same prompt id, no second card, no second smart review, and an answer that came first is
read at once.

An adopted prompt is the resumed turn's own again (``adopted``, and the turn's ``on_adopt`` listener binds its
listed card to the running execution), so a restart that follows finds the turn parked on it and hands it over
at once, under the same id, however many restarts it waits through.
"""
from __future__ import annotations

import logging
import threading
from typing import Any, Optional

logger = logging.getLogger(__name__)

_lock = threading.Lock()
_clarify: dict[str, list[str]] = {}  # session key -> clarify ids waiting for their call
_approvals: dict[str, list[Any]] = {}  # session key -> approval entries waiting for their call
_adopted: dict[str, str] = {}  # prompt id -> session key: a handed-over prompt its resumed call waits on here
_listeners: dict[str, Any] = {}  # session key -> callback(kind, prompt_id) of the turn that runs there


def _norm_choices(choices) -> Optional[list[str]]:
    return [str(c) for c in choices] if choices else None


def add_clarify(session_key: str, clarify_id: str, question: str, choices=None, multi_select: bool = False, *,
                answer: Optional[str] = None, via: str = "") -> Any:
    """Register a handed-over question under its old id (idempotent); returns its clarify entry."""
    from tools import clarify_gateway as cg
    with _lock:
        known = clarify_id in (_clarify.get(session_key) or [])
    with cg._lock:
        entry = cg._entries.get(clarify_id)
    if known and entry is not None:
        return entry
    entry = cg.register(clarify_id, session_key, question, _norm_choices(choices), bool(multi_select))
    if answer is not None:
        cg.resolve_gateway_clarify(clarify_id, answer, via)
    with _lock:
        ids = _clarify.setdefault(session_key, [])
        if clarify_id not in ids:
            ids.append(clarify_id)
    return entry


def take_clarify(session_key: str, question: str, choices=None) -> Any:
    """The handed-over entry of this exact question, removed from the waiting list; None when there is none."""
    from tools import clarify_gateway as cg
    with _lock:
        ids = list(_clarify.get(session_key) or [])
    for cid in ids:
        with cg._lock:
            entry = cg._entries.get(cid)
        if entry is None:
            continue
        if entry.question == question and entry.choices == _norm_choices(choices):
            with _lock:
                waiting = _clarify.get(session_key) or []
                if cid in waiting:
                    waiting.remove(cid)
                if not waiting:
                    _clarify.pop(session_key, None)
            _note_adopted(session_key, "clarify", cid)
            return entry
    return None


def add_approval(session_key: str, data: dict, *, authority: Optional[dict] = None,
                 answer: Optional[str] = None) -> Any:
    """Register a handed-over approval under its old ``request_id`` (idempotent); returns its entry. With
    *answer* (given to the previous gateway after the handoff) it is decided already and not queued."""
    from tools import approval as _approval
    from tools.approval_gateway_wait import _ApprovalEntry
    request_id = data.get("request_id")
    with _lock:
        for entry in _approvals.get(session_key) or []:
            if entry.data.get("request_id") == request_id:
                return entry
    entry = _ApprovalEntry(data)
    entry.card_deny_only = False  # the previous gateway's card showed the whole command
    if authority:
        entry.authority = dict(authority)
    if answer is not None:
        entry.result = answer
        entry.event.set()
    else:
        with _approval._lock:
            _approval._gateway_queues.setdefault(session_key, []).append(entry)
    with _lock:
        _approvals.setdefault(session_key, []).append(entry)
    return entry


def _matches(entry: Any, command: str, pattern_keys) -> bool:
    return (entry.data.get("command") == command
            and list(entry.data.get("pattern_keys") or [entry.data.get("pattern_key", "")]) == list(pattern_keys or []))


def has_approvals(session_key: str) -> bool:
    """Whether a handed-over approval waits for its call in this session (cheap: no redaction needed)."""
    with _lock:
        return bool(_approvals.get(session_key))


def peek_approval(session_key: str, command: str, pattern_keys) -> Any:
    """The handed-over approval of this command (display form) and pattern keys, left waiting; or None."""
    with _lock:
        return next((e for e in _approvals.get(session_key) or [] if _matches(e, command, pattern_keys)), None)


def take_approval(session_key: str, approval_data: dict) -> Any:
    """The handed-over entry this approval request adopts (removed from the waiting list), or None."""
    keys = approval_data.get("pattern_keys") or [approval_data.get("pattern_key", "")]
    with _lock:
        waiting = _approvals.get(session_key) or []
        entry = next((e for e in waiting if _matches(e, approval_data.get("command", ""), keys)), None)
        if entry is not None:
            waiting.remove(entry)
            if not waiting:
                _approvals.pop(session_key, None)
    if entry is not None:
        _note_adopted(session_key, "approval", entry.data.get("request_id"))
    return entry


def on_adopt(session_key: str, callback) -> None:
    """The turn running on *session_key* hears ``callback(kind, prompt_id)`` when its call adopts a
    handed-over prompt."""
    with _lock:
        _listeners[session_key] = callback


def off_adopt(session_key: str, callback) -> None:
    """The turn that registered *callback* ended (a later turn's listener stays)."""
    with _lock:
        if _listeners.get(session_key) == callback:
            _listeners.pop(session_key, None)


def _note_adopted(session_key: str, kind: str, prompt_id) -> None:
    if not prompt_id:
        return
    with _lock:
        _adopted[str(prompt_id)] = session_key
        listener = _listeners.get(session_key)
    if listener is not None:
        try:
            listener(kind, str(prompt_id))
        except Exception:
            logger.warning("Could not bind adopted prompt %s to its turn", prompt_id, exc_info=True)


def adopted(prompt_id) -> bool:
    """Whether a resumed call here waits on this handed-over prompt (it is that turn's own, not a subagent's)."""
    with _lock:
        return str(prompt_id) in _adopted


def drop_unadopted(session_key: str, request_id) -> bool:
    """Withdraw a handed-over approval whose call never ran again here (the turn or subagent that owned it ended
    first): it leaves the waiting list and the gateway queue, so no card stays listed with nobody waiting on it. True
    when it dropped one."""
    from tools import approval as _approval
    with _lock:
        waiting = _approvals.get(session_key) or []
        entry = next((e for e in waiting if e.data.get("request_id") == request_id), None)
        if entry is None:
            return False
        waiting.remove(entry)
        if not waiting:
            _approvals.pop(session_key, None)
    _approval.withdraw_gateway_approval(session_key, request_id, "the subagent ended before it asked again")
    return True


def handed_here(prompt_id) -> bool:
    """Whether *prompt_id* is a prompt a restart handed to this process: still waiting for its call, or adopted."""
    pid = str(prompt_id)
    with _lock:
        if pid in _adopted or any(pid in ids for ids in _clarify.values()):
            return True
        return any(e.data.get("request_id") == pid for entries in _approvals.values() for e in entries)


def release(prompt_id) -> None:
    """The adopted prompt's wait ended."""
    with _lock:
        _adopted.pop(str(prompt_id), None)


def forget_session(session_key: str) -> None:
    """Drop what still waits for a session (its resumed turn ended without raising it)."""
    with _lock:
        _clarify.pop(session_key, None)
        _approvals.pop(session_key, None)
        for pid in [p for p, key in _adopted.items() if key == session_key]:
            _adopted.pop(pid, None)


def clear() -> None:
    with _lock:
        _clarify.clear()
        _approvals.clear()
        _adopted.clear()
        _listeners.clear()
