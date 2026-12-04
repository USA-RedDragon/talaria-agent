"""A subagent waits on a long background process and is woken with its result.

``process_manage(action='handoff', session_id=..., data=..., resume_on_exit=true)`` registers a process the subagent
started as a watch instead of giving it to the parent. When the subagent ends its turn with a watch open, its unit
does not finish: the processes keep running, the subagent shows as ``waiting`` (``delegate_task(action='list')``,
``subagent.list``), and when a watched process exits (or ``delegation.max_wait_hours`` pass) the subagent continues its
conversation with the exit code and output tail as the next user message. Only its real final result reaches the parent.
A subagent that ends its turn while a job of its own still runs, without a handoff, gets the same watch
(``_ChildRun.watch_running_jobs``): it never finishes while it waits on its own work.

A watch is recorded on the subagent's resume state, so a gateway restart hands the waiting subagent to the next gateway,
which reattaches the processes (checkpoint recovery) and goes on waiting.
"""

from __future__ import annotations

import threading
import time
from typing import Any, Callable, Optional

WAITS_ATTR = "_child_waits"
WAKE_ATTR = "_wake_messages"
WAKE_EVENT_ATTR = "_wake_event"
EXPIRED_ATTR = "_wait_expired"  # session ids whose wait limit passed: a turn end does not watch them again
_WAKE_LOCK = threading.Lock()
MAX_WAITS = 8
# A watched process's completion and a message both wake the wait at once (``_listen``); this pass only checks the
# wait limits and stall notices, which are minutes apart.
_POLL_SECONDS = 5.0
# A stop is a flag read, checked this often between passes.
_STOP_CHECK_SECONDS = 0.5
# Events that come together (a job's exit and a message about it) are taken in one wake.
_COALESCE_SECONDS = 0.25
_TOUCH_SECONDS = 30.0
_TAIL_CHARS = 2000

WAIT_NOTE = (
    "To wait for a long background job (hours), start it with terminal(background=true), then call "
    "process_manage(action='handoff', session_id=..., data='<what it is for>', resume_on_exit=true) and END YOUR TURN "
    "with a one-line status. Hermes keeps the process running and wakes you with its exit code and output tail when it "
    "exits (or after the wait limit); your parent sees you as waiting, not done, and gets your result only when you "
    "finish. Do not poll in a loop, do not quit while the job runs, and do not hand it to your parent. Handing off the "
    "same command twice returns the first watch."
)


def waits_of(child: Any) -> list[dict[str, Any]]:
    return vars(child).setdefault(WAITS_ATTR, [])


def watch(child: Any, session: Any, note: str, max_hours: float) -> dict[str, Any]:
    """Register ``session`` as a watch of ``child``; ``(entry, created)`` as a dict with ``created``."""
    waits = waits_of(child)
    for existing in waits:
        if existing["command"] == session.command or existing["session_id"] == session.id:
            return {**existing, "created": False}
    if len(waits) >= MAX_WAITS:
        return {"error": f"wait cap reached ({MAX_WAITS} watched processes per subagent); kill or wait on the rest."}
    now = time.time()
    entry = {"session_id": session.id, "command": session.command, "note": note, "since": now,
             "deadline": now + max(float(max_hours), 0.0) * 3600.0}
    waits.append(entry)
    return {**entry, "created": True}


def state_waits(child: Any) -> list[dict[str, Any]]:
    """The watches a restart handoff carries to the next gateway."""
    return [dict(w) for w in vars(child).get(WAITS_ATTR) or []]


def expired_ids(child: Any) -> set[str]:
    """The processes whose wait limit passed: the child was told they are no longer watched."""
    return set(vars(child).get(EXPIRED_ATTR) or ())


def restore(child: Any, waits: Any) -> None:
    if isinstance(waits, list):
        vars(child)[WAITS_ATTR] = [dict(w) for w in waits if isinstance(w, dict) and w.get("session_id")]


def _wake_event(child: Any) -> threading.Event:
    with _WAKE_LOCK:
        return vars(child).setdefault(WAKE_EVENT_ATTR, threading.Event())


def wake(child: Any, text: str) -> bool:
    """Hand ``text`` to a child that is waiting: it resumes at once with the text as its next input, and its watches
    stay armed. The caller holds the registry lock and has seen the child's status ``waiting``; ``await_exit`` takes
    the same lock to leave the wait, so a message is either read by this wait or left for the next tool result."""
    if not isinstance(text, str) or not text.strip():
        return False
    event = _wake_event(child)
    with _WAKE_LOCK:
        vars(child).setdefault(WAKE_ATTR, []).append(text.strip())
    event.set()
    return True


def nudge(child: Any) -> None:
    """Make a waiting child look at its stop flag now (Stop and Pause do not wait for the next poll)."""
    event = vars(child).get(WAKE_EVENT_ATTR)
    if event is not None:
        event.set()


def _elapsed(seconds: float) -> str:
    minutes = int(max(seconds, 0) // 60)
    return f"{minutes // 60}h {minutes % 60}m" if minutes >= 60 else f"{minutes}m"


def _still_running(waits: list[dict[str, Any]], now: float) -> str:
    lines = [f"`{str(w.get('command', ''))[:200]}` ({w['session_id']}), running for "
             f"{_elapsed(now - float(w.get('since') or now))}" for w in waits]
    if not lines:
        return ""
    return ("Your background job is still running and still watched: " + "; ".join(lines)
            + ". End your turn again to keep waiting.")


def _set_status(subagent_id: Optional[str], status: str, commands: list[str]) -> None:
    if not subagent_id:
        return
    from tools.delegate_tool_registry import _active_subagents, _active_subagents_lock
    with _active_subagents_lock:
        record = _active_subagents.get(subagent_id)
        if record is not None:
            record["status"] = status
            record["waiting_on"] = commands or None


def _session(sid: str) -> Any:
    from tools.process_registry import process_registry
    return process_registry.get(sid)


def _listen(waits: list, event: threading.Event) -> set:
    """Have each watched process's completion set *event*; returns the completion events listened to."""
    out = set()
    for entry in waits:
        done = getattr(_session(entry["session_id"]), "_completion_event", None)
        if done is not None and hasattr(done, "add_listener"):
            done.add_listener(event)
            out.add(done)
    return out


def _stall_text(session: Any) -> Optional[str]:
    """The wake text of a watched job that stalled, once per stall (tools/process_registry_stall.py)."""
    from tools.process_registry_stall import claim
    try:
        return claim(session)
    except Exception:
        return None


def _exited(session: Any) -> bool:
    return session is None or bool(getattr(session, "exited", False))


def _stop_fields(session: Any) -> dict[str, Any]:
    return {"session_id": getattr(session, "id", None), "completion_reason": getattr(session, "completion_reason", None),
            "termination_source": getattr(session, "termination_source", None)}


def _describe(entry: dict[str, Any], session: Any, timed_out: bool) -> str:
    from tools.process_registry import _output_tail, process_registry
    command = str(entry.get("command", ""))[:200]
    if timed_out:
        return (f"Wait limit reached for `{command}` ({entry['session_id']}): still running. It stays running and "
                "is no longer watched. Check it with process_manage (poll/log), kill it, or report it as still running.")
    if session is None:
        return (f"`{command}` ({entry['session_id']}) is gone: Hermes has no record of it (lost in a restart?). Its "
                "result is unknown; re-run it or report that.")
    process_registry.poll(session.id)  # marks the result read, so it is not reported again as unread
    tail = _output_tail(session, _TAIL_CHARS).strip()
    if getattr(session, "completion_reason", None) == "lost":
        return (f"`{command}` ({entry['session_id']}): Hermes lost contact with the machine that runs it, so "
                "whether it is still running and its result are unknown. Check it there (its log or output files), "
                f"re-run it, or report that.\nOutput so far:\n{tail or '(no output)'}")
    from tools.process_registry_notifications import is_hub_stop, stopped_text
    if is_hub_stop(_stop_fields(session)):
        ran = (float(getattr(session, "exited_at", 0) or 0) or time.time()) - float(getattr(session, "started_at", 0) or 0)
        return stopped_text(command, entry["session_id"], ran, tail)
    return (f"`{command}` ({entry['session_id']}) exited with code {session.exit_code} "
            f"({getattr(session, 'completion_reason', 'exited')}).\nOutput tail:\n{tail or '(no output)'}")


def await_exit(child: Any, subagent_id: Optional[str], stopped: Callable[[], bool]) -> Optional[str]:
    """Block until a watched process exits, its wait limit passes, or a message is sent to the subagent; the message
    that resumes the subagent, or None when the subagent was stopped first. A steer or agent message wakes it at once
    with that text (and a note that its jobs still run); the watches stay armed. The subagent shows as ``waiting``
    meanwhile and its activity clock keeps ticking so the stale monitor does not take it for wedged."""
    from tools.delegate_tool_registry import _active_subagents, _active_subagents_lock
    from tools import delegate_tool_subunits as subunits
    waits = waits_of(child)
    event = _wake_event(child)
    listened = _listen(waits, event)
    _set_status(subagent_id, "waiting", [w["command"][:120] for w in waits] + subunits.waiting_on(child))
    shown_units = len(subunits.running(child))
    last_touch = 0.0
    # A steer that arrived after the last tool result and before the wait began sits in the child's buffer.
    drain = getattr(child, "_drain_pending_steer", None)
    if callable(drain):
        try:
            early = drain()
        except Exception:
            early = None
        if isinstance(early, str) and early.strip():
            wake(child, early)
    try:
        while True:
            if stopped():
                return None
            now = time.time()
            ready = []
            stalled = []
            for entry in list(waits):
                session = _session(entry["session_id"])
                if _exited(session):
                    ready.append((entry, session, False))
                elif now >= entry.get("deadline", now + 1):
                    ready.append((entry, session, True))
                elif text := _stall_text(session):
                    stalled.append(text)
            # Leave the wait and take the messages in one step under the registry lock, which a steer holds when it
            # decides the child is still waiting: no message is left behind between the two.
            with _active_subagents_lock:
                with _WAKE_LOCK:
                    messages = list(vars(child).get(WAKE_ATTR) or [])
                    vars(child)[WAKE_ATTR] = []
                    event.clear()
                finished = subunits.take_ready(child)
                if ready or messages or finished or stalled:
                    record = _active_subagents.get(subagent_id) if subagent_id else None
                    if record is not None:
                        record["status"] = "running"
                        record["waiting_on"] = None
            if ready or messages or finished or stalled:
                for entry, _s, timed_out in ready:
                    waits.remove(entry)
                    if timed_out:
                        vars(child).setdefault(EXPIRED_ATTR, set()).add(entry["session_id"])
                parts = []
                if finished:
                    parts.append(subunits.completion_text(finished))
                if ready:
                    from tools.process_registry_notifications import is_hub_stop
                    all_stopped = all(item[1] is not None and is_hub_stop(_stop_fields(item[1])) for item in ready)
                    head = ("A process you were waiting on was stopped by the user. Continue your task without its "
                            "result, or report that it was stopped." if all_stopped
                            else "A process you were waiting on finished. Continue your task with its result.")
                    parts.append(head + "\n\n" + "\n\n".join(_describe(*item) for item in ready))
                if stalled:
                    parts.append("A background job you are waiting on looks stalled: " + " ".join(stalled))
                if messages:
                    body = "\n\n".join(messages)
                    parts.append(("Messages sent to you while you were waiting:\n\n" if ready or finished
                                  else "A message was sent to you while you were waiting"
                                       + (" on a background job" if waits else " on your subagents")
                                       + ". Read it and act on it.\n\n") + body)
                if waits:
                    parts.append(_still_running(waits, now) if (messages or stalled) and not ready
                                 else f"Still watching {len(waits)} other process(es); end your turn again to keep "
                                      "waiting.")
                if children := subunits.still_running_text(child):
                    parts.append(children)
                return "\n\n".join(parts)
            if len(subunits.running(child)) != shown_units:  # a child finished and was read elsewhere, or not
                shown_units = len(subunits.running(child))
                _set_status(subagent_id, "waiting", [w["command"][:120] for w in waits] + subunits.waiting_on(child))
            if now - last_touch >= _TOUCH_SECONDS:
                last_touch = now
                touch = getattr(child, "_touch_activity", None)
                if callable(touch):
                    try:
                        touch("waiting on a background process")
                    except Exception:
                        pass
            listened |= _listen(waits, event)
            slept = 0.0
            while slept < _POLL_SECONDS and not stopped():
                if event.wait(_STOP_CHECK_SECONDS):
                    time.sleep(_COALESCE_SECONDS)
                    break
                slept += _STOP_CHECK_SECONDS
    finally:
        for done in listened:
            done.remove_listener(event)
        _set_status(subagent_id, "running", [])
