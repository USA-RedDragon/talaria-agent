"""A subagent waiting on its background processes sleeps until one of them finishes, not in 0.5 s polls.

Every waiting subagent re-checked its watched processes twice a second; with fifteen subagents waiting at once that
was the gateway's largest steady CPU user. A process's completion now wakes the waiters at once, and the periodic
pass that remains (wait limits and stall notices, which are minutes apart) runs every ``_POLL_SECONDS``."""

import threading
import time

from tools import delegate_tool_wait as W
from tools.process_registry import _CompletionEvent


def test_a_completion_sets_every_listener():
    done = _CompletionEvent()
    a, b = threading.Event(), threading.Event()
    done.add_listener(a)
    done.add_listener(b)
    done.set()
    assert a.is_set() and b.is_set()


def test_a_listener_added_after_the_completion_is_set_at_once():
    done = _CompletionEvent()
    done.set()
    late = threading.Event()
    done.add_listener(late)
    assert late.is_set()


def test_a_removed_listener_is_not_set():
    done = _CompletionEvent()
    gone = threading.Event()
    done.add_listener(gone)
    done.remove_listener(gone)
    done.set()
    assert not gone.is_set()


def test_the_periodic_pass_is_seconds_apart():
    assert W._POLL_SECONDS >= 5.0


def test_await_exit_returns_soon_after_the_process_finishes(monkeypatch):
    class Session:
        id = "proc_x"
        exited = False
        exit_code = 0
        completion_reason = "exited"
        _completion_event = _CompletionEvent()

    session = Session()
    child = type("Child", (), {})()
    vars(child)[W.WAITS_ATTR] = [{"session_id": "proc_x", "command": "sleep", "deadline": time.time() + 600}]
    monkeypatch.setattr(W, "_session", lambda sid: session)
    monkeypatch.setattr(W, "_describe", lambda entry, s, timed_out: "done")
    monkeypatch.setattr(W, "_set_status", lambda *a, **k: None)
    monkeypatch.setattr(W, "_stall_text", lambda s: None)

    def finish():
        time.sleep(0.2)
        session.exited = True
        session._completion_event.set()
    threading.Thread(target=finish, daemon=True).start()
    started = time.monotonic()
    out = W.await_exit(child, None, lambda: False)
    assert out and "done" in out
    assert time.monotonic() - started < 1.5
