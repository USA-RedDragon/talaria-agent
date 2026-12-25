"""A waiting subagent costs no CPU while it waits, and still wakes at once on its job's exit, a stop or a handoff.

After a restart carry a watched process could read as running while its completion event was already set. Every
pass re-armed the listener, the listener set the wake event again, and the wait re-ran its pass four times a second
for as long as it waited.
"""

import threading
import time

from tools import delegate_tool_wait as W
from tools.process_registry import _CompletionEvent


class _Session:
    def __init__(self):
        self.id = "proc_x"
        self.exited = False
        self.exit_code = 0
        self.completion_reason = "exited"
        self._completion_event = _CompletionEvent()


def _child(session_id="proc_x"):
    child = type("Child", (), {})()
    vars(child)[W.WAITS_ATTR] = [{"session_id": session_id, "command": "sleep", "deadline": time.time() + 600}]
    return child


def _stub(monkeypatch, session, lookups):
    def lookup(sid):
        lookups.append(sid)
        return session
    monkeypatch.setattr(W, "_session", lookup)
    monkeypatch.setattr(W, "_describe", lambda entry, s, timed_out: "done")
    monkeypatch.setattr(W, "_set_status", lambda *a, **k: None)
    monkeypatch.setattr(W, "_stall_text", lambda s: None)


def _run(child, stopped):
    out = {}

    def body():
        cpu = time.thread_time()
        out["result"] = W.await_exit(child, None, stopped)
        out["cpu"] = time.thread_time() - cpu
        out["ended"] = time.monotonic()
    thread = threading.Thread(target=body, daemon=True)
    thread.start()
    return thread, out


def test_a_completion_set_before_the_exit_shows_does_not_spin_the_wait(monkeypatch):
    session = _Session()
    session._completion_event.set()
    lookups: list = []
    _stub(monkeypatch, session, lookups)
    stop = threading.Event()
    child = _child()
    thread, out = _run(child, stop.is_set)
    time.sleep(3.0)
    passes = len(lookups)
    stop.set()
    W.nudge(child)
    thread.join(5)
    assert out["result"] is None
    assert passes <= 3, f"the wait re-ran its pass {passes} times in 3 s"
    assert out["cpu"] < 0.05


def test_an_idle_wait_costs_no_cpu_over_five_seconds(monkeypatch):
    lookups: list = []
    _stub(monkeypatch, _Session(), lookups)
    stop = threading.Event()
    child = _child()
    thread, out = _run(child, stop.is_set)
    time.sleep(5.0)
    stop.set()
    W.nudge(child)
    thread.join(5)
    assert out["cpu"] < 0.05
    assert len(lookups) <= 4


def test_the_exit_after_a_premature_completion_still_ends_the_wait(monkeypatch):
    session = _Session()
    session._completion_event.set()
    _stub(monkeypatch, session, [])
    child = _child()
    thread, out = _run(child, lambda: False)
    time.sleep(0.6)
    session.exited = True
    W.nudge(child)
    thread.join(3)
    assert out.get("result") and "done" in out["result"]


def test_a_stop_ends_the_wait_within_a_second(monkeypatch):
    _stub(monkeypatch, _Session(), [])
    flag = threading.Event()
    thread, out = _run(_child(), flag.is_set)
    time.sleep(0.3)
    flagged = time.monotonic()
    flag.set()
    thread.join(3)
    assert out["result"] is None and out["ended"] - flagged < 1.0


def test_a_restart_handoff_ends_the_wait_within_a_second(monkeypatch):
    _stub(monkeypatch, _Session(), [])
    child = _child()
    thread, out = _run(child, lambda: getattr(child, "_delegate_restart_handoff", False) is True)
    time.sleep(0.3)
    flagged = time.monotonic()
    child._delegate_restart_handoff = True
    thread.join(3)
    assert out["result"] is None and out["ended"] - flagged < 1.0


def test_a_message_wakes_the_wait_at_once(monkeypatch):
    _stub(monkeypatch, _Session(), [])
    child = _child()
    thread, out = _run(child, lambda: False)
    time.sleep(0.3)
    sent = time.monotonic()
    W.wake(child, "hello")
    thread.join(3)
    assert "hello" in out["result"] and out["ended"] - sent < 1.0
