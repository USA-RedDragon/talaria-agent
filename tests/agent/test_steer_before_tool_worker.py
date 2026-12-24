"""A steer that lands after the model asked for a tool but before that tool's worker starts still releases the
tool's wait, once; a steer that can wait, a drained or withdrawn steer, and a Stop do not."""
import threading
import time

import pytest

from agent.authorship import typed
from tests.agent.test_steer import _bare_agent
from tools.process_registry import ProcessRegistry


@pytest.fixture
def registry(tmp_path, monkeypatch):
    monkeypatch.setenv("HERMES_HOME", str(tmp_path / ".hermes"))
    return ProcessRegistry()


def _between_model_and_tools(agent):
    agent._executing_tools = False
    agent._tool_worker_threads = set()
    agent._tool_worker_threads_lock = threading.Lock()
    agent._tool_worker_call_ids = {}
    agent._hard_interrupt_requested = threading.Event()
    return agent


def _wait_in_new_worker(agent, registry, sid, call_id="call-1"):
    from agent.tool_executor import _registered_tool_worker

    out = {}

    def worker():
        agent._executing_tools = True
        with _registered_tool_worker(agent, call_id):
            t0 = time.monotonic()
            out["result"] = registry.wait(sid, timeout=30)
            out["seconds"] = time.monotonic() - t0

    thread = threading.Thread(target=worker)
    thread.start()
    return thread, out


def test_a_steer_before_the_tool_worker_starts_releases_its_wait(registry):
    agent = _between_model_and_tools(_bare_agent())
    session = registry.spawn_local("sleep 60", cwd="/tmp", task_id="t-early1")
    try:
        assert agent.steer("change course", ticket="adm-1", authorship=typed())
        thread, out = _wait_in_new_worker(agent, registry, session.id)
        thread.join(5)
        assert not thread.is_alive()
        assert out["seconds"] < 2.5 and out["result"]["status"] == "interrupted"
        assert registry.poll(session.id)["status"] == "running"
        assert agent._drain_pending_steer() == "change course"
    finally:
        registry.kill_process(session.id)


def test_the_early_yield_is_taken_once(registry):
    agent = _between_model_and_tools(_bare_agent())
    first = registry.spawn_local("sleep 60", cwd="/tmp", task_id="t-early2a")
    second = registry.spawn_local("sleep 60", cwd="/tmp", task_id="t-early2b")
    try:
        assert agent.steer("one", ticket="adm-1") and agent.steer("two", ticket="adm-2")
        thread, _ = _wait_in_new_worker(agent, registry, first.id)
        thread.join(5)
        assert not thread.is_alive()
        thread, _ = _wait_in_new_worker(agent, registry, second.id, "call-2")
        thread.join(1.5)
        assert thread.is_alive()
        assert agent._drain_pending_steer() == "one\ntwo"
    finally:
        registry.kill_process(first.id)
        registry.kill_process(second.id)
        thread.join(5)


@pytest.mark.parametrize("settle", ["yield_tools_false", "drained", "withdrawn", "stopped"])
def test_no_early_yield_without_a_live_steer_that_asked_for_one(registry, settle):
    agent = _between_model_and_tools(_bare_agent())
    session = registry.spawn_local("sleep 60", cwd="/tmp", task_id=f"t-early3-{settle}")
    try:
        if settle == "yield_tools_false":
            assert agent.steer("later", yield_tools=False)
        else:
            assert agent.steer("now", ticket="adm-1")
            if settle == "drained":
                assert agent._drain_pending_steer() == "now"
            elif settle == "withdrawn":
                agent.withdraw_steer("adm-1")
            else:
                agent._hard_interrupt_requested.set()
                agent.clear_interrupt(hard_cancel=True)
        thread, _ = _wait_in_new_worker(agent, registry, session.id)
        thread.join(1.5)
        assert thread.is_alive()
    finally:
        registry.kill_process(session.id)
        thread.join(5)


def test_a_parent_steer_owed_to_its_worker_does_not_release_a_child_on_that_thread(registry):
    from agent.tool_executor import _registered_tool_worker

    parent = _between_model_and_tools(_bare_agent())
    child = _between_model_and_tools(_bare_agent())
    session = registry.spawn_local("sleep 60", cwd="/tmp", task_id="t-early4")
    out = {}

    def delegate_worker():
        parent._executing_tools = True
        with _registered_tool_worker(parent, "delegate"):
            child._executing_tools = True
            with _registered_tool_worker(child, "child-call"):
                out["result"] = registry.wait(session.id, timeout=30)

    try:
        assert parent.steer("for the parent", ticket="adm-1")
        thread = threading.Thread(target=delegate_worker)
        thread.start()
        thread.join(1.5)
        assert thread.is_alive()
        assert parent._drain_pending_steer() == "for the parent"
    finally:
        registry.kill_process(session.id)
        thread.join(5)
