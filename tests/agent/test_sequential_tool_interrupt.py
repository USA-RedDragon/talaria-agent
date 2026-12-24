"""Sequential tool execution must abandon the wait when the user interrupts.

Regression tests for the "interrupt doesn't end a running tool" class:
the sequential executor path previously ran the tool inline (when the
deadline was disabled) or waited in 5s slices without checking
``agent._interrupt_requested`` — a non-cooperative tool (e.g. a blocking
FAL ``handler.get()``) held the whole turn hostage until it returned.

Now the wait loop polls the interrupt flag every
``_SEQUENTIAL_INTERRUPT_POLL_SECONDS`` and, after a 3s cooperative grace,
synthesizes a cancelled tool result and abandons the worker.
"""

import threading
import time

import pytest

from agent import tool_executor
from agent.tool_executor import (
    _ManagedToolResult,
    _ToolCancelledResult,
    _run_sequential_tool_execution_middleware,
)

class _FakeAgent:
    def __init__(self):
        self._tool_worker_threads = set()
        self._tool_worker_threads_lock = threading.Lock()
        self._interrupt_requested = False
        self.activity = []

    def _touch_activity(self, msg):
        self.activity.append(msg)

@pytest.fixture()
def fake_agent():
    return _FakeAgent()

@pytest.fixture(autouse=True)
def _fast_polls(monkeypatch):
    # Keep the test fast: short poll slice, no config lookups.
    monkeypatch.setattr(tool_executor, "_SEQUENTIAL_INTERRUPT_POLL_SECONDS", 0.05)
    emitted = []
    monkeypatch.setattr(
        tool_executor,
        "_emit_terminal_post_tool_call",
        lambda agent, **kw: emitted.append(kw),
    )
    yield emitted

def test_interrupt_abandons_noncooperative_tool(monkeypatch, fake_agent, _fast_polls):
    """A blocking tool is abandoned within ~poll+grace once interrupted."""

    started = threading.Event()

    def _fake_middleware(agent_arg, **kwargs):
        started.set()
        time.sleep(30)  # non-cooperative: never checks is_interrupted()
        return _ManagedToolResult(
            result="late result", args={}, middleware_trace=[],
            blocked=False, dispatched=True,
        )

    monkeypatch.setattr(
        tool_executor, "_run_agent_tool_execution_middleware", _fake_middleware
    )
    monkeypatch.setattr(
        tool_executor, "_resolve_sequential_tool_timeout", lambda: None
    )

    def _interrupt_soon():
        started.wait(5)
        time.sleep(0.1)
        fake_agent._interrupt_requested = True

    threading.Thread(target=_interrupt_soon, daemon=True).start()

    t0 = time.monotonic()
    managed = _run_sequential_tool_execution_middleware(
        fake_agent,
        function_name="image_generate",
        function_args={"prompt": "x"},
        effective_task_id="t",
        tool_call_id="call_1",
        execute=lambda a: "unused",
    )
    elapsed = time.monotonic() - t0

    assert isinstance(managed.result, _ToolCancelledResult)
    assert "cancelled" in str(managed.result)
    # poll (0.05s) + interrupt delay (0.1s) + grace (3s) + slack — nowhere
    # near the 30s tool runtime.
    assert elapsed < 10.0
    # The executor emitted the terminal post_tool_call itself.
    assert any(kw.get("status") == "cancelled" for kw in _fast_polls)

def test_interrupt_prefers_real_result_from_cooperative_tool(
    monkeypatch, fake_agent, _fast_polls
):
    """A tool that finishes within the grace window returns its real result."""

    def _fake_middleware(agent_arg, **kwargs):
        # Cooperative-ish: returns quickly once running (well inside grace).
        time.sleep(0.3)
        return _ManagedToolResult(
            result="real result", args={}, middleware_trace=[],
            blocked=False, dispatched=True,
        )

    monkeypatch.setattr(
        tool_executor, "_run_agent_tool_execution_middleware", _fake_middleware
    )
    monkeypatch.setattr(
        tool_executor, "_resolve_sequential_tool_timeout", lambda: None
    )
    fake_agent._interrupt_requested = True  # interrupted before first poll

    managed = _run_sequential_tool_execution_middleware(
        fake_agent,
        function_name="web_search",
        function_args={},
        effective_task_id="t",
        tool_call_id="call_2",
        execute=lambda a: "unused",
    )

    assert managed.result == "real result"
    assert not isinstance(managed.result, _ToolCancelledResult)


def _run_call(agent, call_id, execute, task="t"):
    return _run_sequential_tool_execution_middleware(
        agent, function_name="web_search", function_args={}, effective_task_id=task,
        tool_call_id=call_id, execute=execute,
    )


def test_sequential_calls_reuse_a_clean_daemon_only_within_the_lane(monkeypatch, fake_agent):
    from contextvars import ContextVar
    from tools import interrupt, terminal_tool
    from tools.environments.base import get_activity_callback, set_activity_callback

    marker = ContextVar("marker", default=None)
    callback = object()
    fake_agent._tool_worker_call_ids = {}
    workers = []

    def dispatch(agent, *, tool_call_id, **kwargs):
        worker = threading.current_thread()
        workers.append(worker)
        assert worker.daemon and worker is not caller
        assert agent._tool_worker_threads == {worker.ident}
        assert agent._tool_worker_call_ids == {worker.ident: tool_call_id}
        seen = (marker.get(), terminal_tool._get_approval_callback(), get_activity_callback(),
                interrupt.is_interrupted(), interrupt.consume_yield(worker.ident))
        marker.set("worker")
        set_activity_callback(agent._touch_activity)
        interrupt.request_yield(worker.ident)
        interrupt.set_interrupt(True, reason="first")
        return seen

    monkeypatch.setattr(tool_executor, "_run_agent_tool_execution_middleware", dispatch)
    caller = threading.current_thread()
    previous = terminal_tool._get_approval_callback()
    token = marker.set("parent")
    try:
        terminal_tool.set_approval_callback(callback)
        assert _run_call(fake_agent, "one", None) == ("parent", callback, None, False, False)
        assert marker.get() == "parent"
        assert not fake_agent._tool_worker_threads and not fake_agent._tool_worker_call_ids
        terminal_tool.set_approval_callback(None)
        marker.set("next")
        assert _run_call(fake_agent, "two", None) == ("next", None, None, False, False)
        assert workers[1] is workers[0]
        _run_call(fake_agent, "three", None, task="different")
        assert workers[2] is not workers[1]
        other = _FakeAgent()
        other._tool_worker_call_ids = {}
        _run_call(other, "four", None, task="different")
        assert workers[3] is not workers[2]
        other._current_turn_id = "another-turn"
        _run_call(other, "five", None, task="different")
        assert workers[4] is not workers[3]
    finally:
        terminal_tool.set_approval_callback(previous)
        marker.reset(token)


def test_reused_worker_drops_late_tid_signals_before_registering(monkeypatch, fake_agent):
    from tools import interrupt

    def dispatch(agent, **kwargs):
        return threading.current_thread(), interrupt.is_interrupted(), interrupt.consume_yield(threading.get_ident())

    monkeypatch.setattr(tool_executor, "_run_agent_tool_execution_middleware", dispatch)
    first, _, _ = _run_call(fake_agent, "one", None)
    # A fanout can snapshot before deregistration but signal after cleanup.
    interrupt.set_interrupt(True, first.ident, reason="prior call")
    interrupt.request_yield(first.ident)
    try:
        assert _run_call(fake_agent, "two", None) == (first, False, False)
    finally:
        interrupt.set_interrupt(False, first.ident)


@pytest.mark.parametrize("signal", ["yield", "interrupt", "clear"])
@pytest.mark.parametrize("next_id", ["other", "same"])
def test_late_signal_cannot_cross_worker_registrations(monkeypatch, fake_agent, signal, next_id):
    """Pause after selection, immediately before the bit write. Even the call ID can repeat."""
    from agent import interrupt_control as control
    from tools import interrupt

    fake_agent._executing_tools = True
    fake_agent._tool_worker_call_ids = {}
    selected, resume = threading.Event(), threading.Event()
    send = control.InterruptControlMixin.request_tool_yield
    name = "_request_yield" if signal == "yield" else "_set_interrupt"
    deliver = getattr(control, name)
    results = []

    def delayed(*args, **kwargs):
        selected.set()
        assert resume.wait(5)
        return deliver(*args, **kwargs)

    def aim():
        if signal == "yield":
            results.append(send(fake_agent, "same"))
        else:
            results.append(control._ic_signal_tool_workers(fake_agent, signal == "interrupt"))

    sender = threading.Thread(target=aim, daemon=True)

    def dispatch(agent, **kwargs):
        worker = threading.current_thread()
        if not selected.is_set():
            sender.start()
            assert selected.wait(5)
            return worker
        if signal == "clear":
            interrupt.set_interrupt(True, reason="current")
        resume.set()
        sender.join(5)
        assert not sender.is_alive()
        assert not interrupt.consume_yield(worker.ident)
        assert interrupt.is_interrupted() == (signal == "clear")
        assert interrupt.get_interrupt_reason() == ("current" if signal == "clear" else None)
        return worker

    monkeypatch.setattr(control, name, delayed)
    monkeypatch.setattr(tool_executor, "_run_agent_tool_execution_middleware", dispatch)
    try:
        first = _run_call(fake_agent, "same", None)
        assert _run_call(fake_agent, next_id, None) is first
        assert results == ([0] if signal == "yield" else [None])
    finally:
        resume.set()
        sender.join(5)


def test_saved_deadline_target_expires_even_when_the_call_id_repeats(fake_agent):
    from tools import interrupt

    with tool_executor._registered_tool_worker(fake_agent, "same") as prior:
        saved = [prior]  # e.g. a prepared terminal slot's tids
    with tool_executor._registered_tool_worker(fake_agent, "same") as current:
        tool_executor._interrupt_worker_tids(fake_agent, saved)
        assert not interrupt.is_interrupted()
        tool_executor._interrupt_worker_tids(fake_agent, [current], reason="current")
        assert interrupt.get_interrupt_reason() == "current"
    assert not interrupt.is_interrupted()


def test_current_yield_excludes_child_without_nesting_tracker_locks(fake_agent):
    from contextlib import contextmanager
    from types import SimpleNamespace
    from agent.interrupt_control import InterruptControlMixin
    from tools import interrupt

    fake_agent._executing_tools = True
    fake_agent._tool_worker_call_ids = {}
    fake_agent._active_children_lock = threading.Lock()

    @contextmanager
    def child_lock():
        assert not fake_agent._tool_worker_threads_lock.locked()
        yield

    send = InterruptControlMixin.request_tool_yield
    with tool_executor._registered_tool_worker(fake_agent, "same") as tid:
        fake_agent._active_children = [SimpleNamespace(
            _execution_thread_id=threading.get_ident(), _tool_worker_threads=set(),
            _tool_worker_threads_lock=child_lock(),
        )]
        assert send(fake_agent, "same") == 0
        assert not interrupt.consume_yield(tid)
        fake_agent._active_children.clear()
        assert send(fake_agent, "same") == 1
        assert interrupt.consume_yield(tid)


def test_tool_daemon_exits_with_its_caller(monkeypatch, fake_agent):
    workers = []
    monkeypatch.setattr(tool_executor, "_run_agent_tool_execution_middleware",
                        lambda *a, **kw: threading.current_thread())
    caller = threading.Thread(target=lambda: workers.append(_run_call(fake_agent, "one", None)))
    caller.start()
    caller.join(5)
    assert not caller.is_alive()
    worker, = workers
    worker.join(2)
    assert not worker.is_alive()


def test_worker_with_an_async_tool_loop_is_not_reused(monkeypatch, fake_agent):
    import model_tools

    workers = []

    def dispatch(agent, **kwargs):
        workers.append(threading.current_thread())
        return model_tools._get_worker_loop()

    monkeypatch.setattr(tool_executor, "_run_agent_tool_execution_middleware", dispatch)
    first = _run_call(fake_agent, "one", None)
    second = _run_call(fake_agent, "two", None)
    try:
        # Running another tool on this loop could run pending callbacks with
        # the previous call's copied context and stale approval state.
        assert first is not second and workers[0] is not workers[1]
    finally:
        first.close()
        second.close()


def test_nested_and_overlapping_calls_do_not_queue_behind_an_active_worker(monkeypatch, fake_agent):
    from concurrent.futures import ThreadPoolExecutor

    ready = threading.Barrier(2, timeout=5)
    fake_agent._tool_worker_call_ids = {}

    def dispatch(agent, *, tool_call_id, **kwargs):
        here = threading.current_thread()
        if tool_call_id.startswith("outer"):
            nested = _run_call(agent, "inner" + tool_call_id[-1], None)
            return here, nested
        ready.wait()
        with agent._tool_worker_threads_lock:
            assert set(agent._tool_worker_call_ids.values()) == {"outer1", "inner1", "outer2", "inner2"}
        ready.wait()
        return here

    monkeypatch.setattr(tool_executor, "_run_agent_tool_execution_middleware", dispatch)
    monkeypatch.setattr(tool_executor, "_resolve_sequential_tool_timeout", lambda: 10.0)
    with ThreadPoolExecutor(max_workers=2) as pool:
        jobs = [pool.submit(_run_call, fake_agent, call_id, None) for call_id in ("outer1", "outer2")]
        assert len({thread for job in jobs for thread in job.result(timeout=15)}) == 4
    assert not fake_agent._tool_worker_threads and not fake_agent._tool_worker_call_ids


def test_reset_failure_retires_worker_without_losing_result(monkeypatch, fake_agent):
    from agent import sequential_tool_worker

    def failed_reset():
        raise RuntimeError("synthetic reset failure")

    monkeypatch.setattr(tool_executor, "_run_agent_tool_execution_middleware",
                        lambda *a, **kw: threading.current_thread())
    with monkeypatch.context() as m:
        m.setattr(sequential_tool_worker, "reset_reused_thread_state", failed_reset)
        worker = _run_call(fake_agent, "one", None)
    worker.join(2)
    assert not worker.is_alive()
    assert _run_call(fake_agent, "two", None) is not worker


def test_idle_expiry_restarts_on_demand(monkeypatch, fake_agent):
    from agent import sequential_tool_worker

    monkeypatch.setattr(sequential_tool_worker, "_IDLE_SECONDS", 0.02)
    monkeypatch.setattr(tool_executor, "_run_agent_tool_execution_middleware",
                        lambda *a, **kw: threading.current_thread())
    worker = _run_call(fake_agent, "one", None)
    worker.join(2)
    assert not worker.is_alive()
    assert _run_call(fake_agent, "two", None) is not worker


def test_worker_failure_propagates_and_clears_thread_scoped_state(monkeypatch, fake_agent):
    from tools import terminal_tool_sudo as sudo

    workers = []

    def fail(agent, **kwargs):
        workers.append(threading.current_thread())
        with sudo._sudo_password_cache_lock:
            sudo._sudo_password_cache[f"thread:{threading.get_ident()}"] = "synthetic"
        raise SystemExit(13)

    monkeypatch.setattr(tool_executor, "_run_agent_tool_execution_middleware", fail)
    with pytest.raises(SystemExit) as raised:
        _run_call(fake_agent, "failure", None)
    assert raised.value.code == 13
    worker, = workers
    worker.join(2)
    assert not worker.is_alive() and not fake_agent._tool_worker_threads
    with sudo._sudo_password_cache_lock:
        assert sudo._sudo_password_cache.pop(f"thread:{worker.ident}", None) is None
