"""A subagent parked in ``await_exit`` wakes only for its event or the minutes-apart pass, not to re-read its stop flag.

The wait re-read its stop flag every 0.5 s. Each of those wakes then waited for the GIL behind the gateway's busy
threads, about 40 futex waits apiece, so 90 parked runner threads woke about 80 times a second each. A stop, a
redirect and a restart mark now wake the wait through the agent's interrupt waiters.
"""

import statistics
import threading
import time

import pytest

from agent.interrupt_control import InterruptControlMixin
from agent.turn_boundary_handoff import mark_restarting_child
from tools import delegate_tool_wait as W
from tools.process_registry import _CompletionEvent

pytestmark = pytest.mark.platforms("linux")

PARKED = 150


class _Agent(InterruptControlMixin):
    _executing_tools = False
    _interrupt_requested = False
    _pending_steer = None
    _pending_redirect = None
    api_mode = "chat_completions"

    def __init__(self):
        self.session_id = "parked"
        self._pending_steer_lock = threading.Lock()
        self._pending_redirect_lock = threading.Lock()
        self._tool_worker_threads = set()
        self._tool_worker_threads_lock = threading.Lock()
        self._execution_thread_id = None
        self._active_children = []
        self._active_children_lock = threading.Lock()
        self._hard_interrupt_requested = threading.Event()
        self.quiet_mode = True
        vars(self)[W.WAITS_ATTR] = [{"session_id": "proc_x", "command": "sleep", "deadline": time.time() + 600}]


class _Session:
    id = "proc_x"
    exited = False
    exit_code = 0
    completion_reason = "exited"

    def __init__(self):
        self._completion_event = _CompletionEvent()


@pytest.fixture
def stubbed(monkeypatch):
    session = _Session()
    monkeypatch.setattr(W, "_session", lambda sid: session)
    monkeypatch.setattr(W, "_describe", lambda entry, s, timed_out: "done")
    monkeypatch.setattr(W, "_set_status", lambda *a, **k: None)
    monkeypatch.setattr(W, "_stall_text", lambda s: None)
    return session


def _stopped(child):
    return lambda: (getattr(child, "_interrupt_requested", False) is True
                    or getattr(child, "_delegate_restart_handoff", False) is True)


def _park(child):
    out = {}

    def body():
        out["tid"] = threading.get_native_id()
        out["result"] = W.await_exit(child, None, _stopped(child))
        out["ended"] = time.monotonic()
    thread = threading.Thread(target=body, daemon=True)
    thread.start()
    return thread, out


def _voluntary(tid):
    try:
        with open(f"/proc/self/task/{tid}/status") as f:
            for line in f:
                if line.startswith("voluntary_ctxt_switches"):
                    return int(line.split()[1])
    except OSError:
        return None


def test_150_parked_waiters_sleep_between_passes(stubbed):
    children = [_Agent() for _ in range(PARKED)]
    parked = [_park(c) for c in children]
    try:
        time.sleep(1.0)
        before = {i: _voluntary(out["tid"]) for i, (_, out) in enumerate(parked)}
        started = time.monotonic()
        time.sleep(3.0)
        elapsed = time.monotonic() - started
        after = {i: _voluntary(out["tid"]) for i, (_, out) in enumerate(parked)}
    finally:
        for child in children:
            child.interrupt("done")
        for thread, _ in parked:
            thread.join(5)
    rates = [(after[i] - before[i]) / elapsed for i in before if before[i] is not None and after[i] is not None]
    assert len(rates) == PARKED
    assert statistics.median(rates) <= 0.5, f"parked waiters woke {statistics.median(rates):.1f}/s each"
    assert all(out["result"] is None for _, out in parked)


def test_an_interrupt_wakes_a_parked_wait_at_once(stubbed):
    child = _Agent()
    thread, out = _park(child)
    time.sleep(0.3)
    asked = time.monotonic()
    child.interrupt("stop")
    thread.join(3)
    assert out["result"] is None and out["ended"] - asked < 0.45


def test_a_redirect_wakes_a_parked_wait_at_once(stubbed):
    child = _Agent()
    child._model_request_active = threading.Event()
    child._model_request_active.set()
    thread, out = _park(child)
    time.sleep(0.3)
    asked = time.monotonic()
    assert child.redirect("instead")
    thread.join(3)
    assert out["result"] is None and out["ended"] - asked < 0.45


def test_a_restart_mark_wakes_a_parked_wait_at_once(stubbed):
    child = _Agent()
    thread, out = _park(child)
    time.sleep(0.3)
    asked = time.monotonic()
    mark_restarting_child(child)
    thread.join(3)
    assert out["result"] is None and out["ended"] - asked < 0.45


def test_a_completion_and_a_message_still_wake_a_parked_wait(stubbed):
    child = _Agent()
    thread, out = _park(child)
    time.sleep(0.3)
    sent = time.monotonic()
    W.wake(child, "hello")
    thread.join(3)
    assert "hello" in out["result"] and out["ended"] - sent < 0.45
    child = _Agent()
    thread, out = _park(child)
    time.sleep(0.3)
    stubbed.exited = True
    stubbed._completion_event.set()
    thread.join(3)
    assert out["result"].endswith("done")


def test_the_wait_leaves_no_interrupt_waiter_behind(stubbed):
    child = _Agent()
    thread, _ = _park(child)
    time.sleep(0.2)
    child.interrupt("stop")
    thread.join(3)
    assert not vars(child).get("_interrupt_waiters")
