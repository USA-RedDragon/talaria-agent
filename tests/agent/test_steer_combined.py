"""A user message during a wait releases it and reaches the model; steers that arrive together are one block;
a Stop takes back every steer no drain read."""
import threading
import time

import pytest

from agent.authorship import typed
from agent.prompt_builder import steer_user_rows
from tests.agent.test_steer import _bare_agent
from tools.process_registry import ProcessRegistry


@pytest.fixture
def registry(tmp_path, monkeypatch):
    monkeypatch.setenv("HERMES_HOME", str(tmp_path / ".hermes"))
    return ProcessRegistry()


def _running_tools(agent):
    agent._executing_tools = True
    agent._tool_worker_threads = set()
    agent._tool_worker_threads_lock = threading.Lock()
    agent._tool_worker_call_ids = {}
    agent._hard_interrupt_requested = threading.Event()
    return agent


def _wait_in_tool_worker(agent, registry, sid):
    from agent.tool_executor import _registered_tool_worker

    out, started = {}, threading.Event()

    def worker():
        with _registered_tool_worker(agent, "call-1"):
            started.set()
            t0 = time.monotonic()
            out["result"] = registry.wait(sid, timeout=30)
            out["seconds"] = time.monotonic() - t0

    thread = threading.Thread(target=worker)
    thread.start()
    assert started.wait(5)
    time.sleep(0.3)
    return thread, out


@pytest.mark.parametrize("notify", [True, False])
def test_a_steer_during_a_process_wait_releases_it_and_the_message_reaches_the_next_step(registry, notify):
    agent = _running_tools(_bare_agent())
    session = registry.spawn_local("sleep 60", cwd="/tmp", task_id="t-steerwait")
    session.notify_on_complete = notify
    thread, out = _wait_in_tool_worker(agent, registry, session.id)
    try:
        assert agent.steer("stop, do the other thing", ticket="adm-1", authorship=typed())
        thread.join(5)
        assert not thread.is_alive()
        assert out["seconds"] < 2.5
        result = out["result"]
        assert result["status"] == "interrupted" and result["process_running"] is True
        assert "user sent you a new message" in result["note"] and "wait was released" in result["note"]
        assert ("you are notified when it exits" in result["note"]) is notify
        assert registry.poll(session.id)["status"] == "running"

        from agent.agent_runtime_helpers import apply_pending_steer_to_tool_results

        messages = [{"role": "assistant", "content": "", "tool_calls": []}, {"role": "tool", "content": "x"}]
        apply_pending_steer_to_tool_results(agent, messages, 1)
        assert messages[-1]["role"] == "user" and "stop, do the other thing" in messages[-1]["content"]
    finally:
        registry.kill_process(session.id)
        thread.join(5)


def test_a_steer_that_can_wait_for_its_tool_does_not_release_the_wait(registry):
    agent = _running_tools(_bare_agent())
    session = registry.spawn_local("sleep 60", cwd="/tmp", task_id="t-steerwait2")
    thread, _out = _wait_in_tool_worker(agent, registry, session.id)
    try:
        assert agent.steer("later", yield_tools=False)
        thread.join(1.5)
        assert thread.is_alive()
    finally:
        registry.kill_process(session.id)
        thread.join(5)


def test_a_wait_on_a_deadline_worker_is_released_through_the_tool_worker_it_acts_for(registry):
    from tools.interrupt import acting_for_tid, request_yield

    session = registry.spawn_local("sleep 60", cwd="/tmp", task_id="t-steerwait3")
    out, tid = {}, {}

    def worker():
        tid["id"] = threading.current_thread().ident

        def deadline_worker():
            acting_for_tid.set(tid["id"])
            out["r"] = registry.wait(session.id, timeout=30)

        inner = threading.Thread(target=deadline_worker)
        inner.start()
        inner.join()

    thread = threading.Thread(target=worker)
    thread.start()
    try:
        time.sleep(0.5)
        request_yield(tid["id"])
        thread.join(5)
        assert not thread.is_alive() and out["r"]["status"] == "interrupted"
    finally:
        registry.kill_process(session.id)


def test_three_steers_are_one_row_in_order_each_with_its_time_and_submission_id():
    agent = _bare_agent()
    for i, text in enumerate(["alpha", "beta\nwith a second line", "gamma"], 1):
        assert agent.steer(text, ticket=f"adm-{i}", authorship=typed(), submission_id=f"sub-{i}")
    drained = agent._drain_pending_steer()
    rows = steer_user_rows(agent, drained)
    assert len(rows) == 1
    content = rows[0]["content"]
    assert content.count("OUT-OF-BAND USER MESSAGE") == 2
    positions = [content.index(t) for t in ("Message 1 of 3 at", "alpha", "Message 2 of 3 at", "beta\nwith a second line",
                                              "Message 3 of 3 at", "gamma")]
    assert positions == sorted(positions)
    meta = rows[0]["display_metadata"]
    assert [p["submission_id"] for p in meta["steer_parts"]] == ["sub-1", "sub-2", "sub-3"]
    assert [p["ticket"] for p in meta["steer_parts"]] == ["adm-1", "adm-2", "adm-3"]
    assert [p["text"] for p in meta["steer_parts"]] == ["alpha", "beta\nwith a second line", "gamma"]
    assert all(isinstance(p["at"], float) and p["authorship"] == {"by": "user"} for p in meta["steer_parts"])
    assert meta["authorship"] == {"by": "user", "typed_text": "alpha\nbeta\nwith a second line\ngamma"}


def test_one_steer_keeps_its_plain_marker():
    agent = _bare_agent()
    agent.steer("only", authorship=typed())
    [row] = steer_user_rows(agent, agent._drain_pending_steer())
    assert "Message 1" not in row["content"] and "only" in row["content"]
    assert "steer_parts" not in row["display_metadata"]


def test_a_stop_takes_back_every_unread_steer_and_none_is_delivered_later():
    agent = _running_tools(_bare_agent())
    agent._execution_thread_id = None
    agent.steer("one", ticket="adm-1", authorship=typed(), submission_id="sub-1")
    agent.steer("two", authorship=typed())
    agent.hard_interrupt()
    assert agent._drain_pending_steer() is None and agent._drain_leftover_steer() is None
    taken = agent.take_withdrawn_steers()
    assert [(t["ticket"], t["submission_id"], t["text"]) for t in taken] == [("adm-1", "sub-1", "one"), (None, None, "two")]
    assert agent.take_withdrawn_steers() == []
    assert agent.withdraw_steer("adm-1") is True
    assert agent.steer("after the stop") is False
    agent.clear_interrupt(hard_cancel=True)
    assert agent.steer("next turn") is True
