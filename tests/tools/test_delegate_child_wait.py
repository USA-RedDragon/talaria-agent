"""A subagent ends its turn waiting on a background process and is woken with its result.

A real background delegate_task dispatch (async-delegation registry, process registry, restart handoff) with a fake
child agent in place of the model.
"""

import json
import queue
import threading
import time
from unittest.mock import MagicMock

import pytest

from tests.waiting import wait_until
from tools import async_delegation as ad
from tools import delegate_tool_handoff as handoff
from tools import delegate_tool_wait as wait
from tools.delegate_tool_registry import _active_subagents, _active_subagents_lock, _list_payload
from tools.process_registry import _handle_process, process_registry

PARENT = "parent-sid"
ROUTE_KEY = "agent:main:telegram:dm:alice"
BASE_URL = "http://ollama.example.com/v1"


@pytest.fixture(autouse=True)
def _clean_state():
    ad._reset_for_tests()
    _drain()
    yield
    ad._reset_for_tests()
    _drain()
    with _active_subagents_lock:
        _active_subagents.clear()


def _drain() -> list:
    items = []
    while True:
        try:
            items.append(process_registry.completion_queue.get_nowait())
        except queue.Empty:
            return items


def _completions(delegation_id=None) -> list:
    return [e for e in _drain() if isinstance(e, dict) and e.get("type") == "async_delegation"
            and (delegation_id is None or e.get("delegation_id") == delegation_id)]


class _Parent:
    def __init__(self, session_id=PARENT):
        self.session_id, self._delegate_depth = session_id, 0
        self._interrupt_requested, self._active_children, self._active_children_lock = False, [], None
        self._session_db = self.persistence = None
        self.model, self.provider, self.base_url, self.api_key, self.api_mode = "m", "custom", BASE_URL, "local", None
        self.enabled_toolsets = ["terminal"]


def _fake_child():
    """A child agent whose conversation answers at once."""
    child = MagicMock()
    for name, value in (("_delegate_restart_handoff", False), ("_delegate_live_writer", None),
                        ("_live_transcript_path", None), ("_delegate_output_schema", None), ("_delegate_images", []),
                        ("_credential_pool", None), ("session_id", "child-0"), ("model", "m"),
                        ("_delegate_depth", 1), ("_parent_session_id", PARENT), ("_interrupt_requested", False),
                        ("_delegate_resume", None), ("_delegate_continue_history", None), ("max_iterations", 50),
                        ("provider", None), ("base_url", None), ("api_mode", None), ("api_key", None),
                        ("enabled_toolsets", ["terminal"]), ("disabled_toolsets", []), ("_delegate_role", "leaf")):
        setattr(child, name, value)
    child.get_activity_summary.return_value = {"current_tool": None}
    child.conversations = []
    child.run_conversation.side_effect = lambda **kw: child.conversations.append(kw) or {
        "final_response": "Second round done.", "completed": True, "interrupted": False, "api_calls": 2, "messages": []}
    return child


@pytest.fixture
def seams(monkeypatch):
    """A background spawn that builds ``child`` instead of a model-backed agent."""
    from gateway.session_context import set_session_vars
    built = {}
    creds = {"model": "m", "provider": None, "base_url": BASE_URL, "api_key": None, "api_mode": None,
             "command": None, "args": None}
    monkeypatch.setattr("tools.delegate_tool_config._load_config", lambda: {"restart_handoff": True})
    monkeypatch.setattr("tools.delegate_tool_routes._resolve_delegation_credentials", lambda *a, **k: creds)
    monkeypatch.setattr("tools.delegate_tool_dispatch._resolve_async_wake_sid", lambda *a, **k: "")
    monkeypatch.setattr("hermes_cli.runtime_provider.resolve_runtime_provider",
                        lambda **kw: {"base_url": BASE_URL, "api_key": "local", "provider": "custom"})
    set_session_vars(platform="telegram", chat_id="alice", session_key=ROUTE_KEY, session_id=PARENT,
                     async_delivery=True)

    import run_agent

    class _Built(run_agent.AIAgent):  # the class's static helpers stay; construction hands back the stand-in
        def __new__(cls, *a, **kw):
            queue = built["children"]
            agent = queue.pop(0) if len(queue) > 1 else queue[0]
            use.built.append(kw)
            return agent
    monkeypatch.setattr("run_agent.AIAgent", _Built)

    def use(*children):
        """The agents the next builds return, in order (the last one repeats). ``use.built`` lists every build."""
        built["children"] = list(children)
    use.built = []
    yield use
    import gateway.session_context as sc
    for var in sc._VAR_MAP.values():
        var.set(sc._UNSET)


def _call(parent, message) -> dict:
    from tools.delegate_tool import delegate_task
    handle = json.loads(delegate_task(goal=message, background=True, parent_agent=parent))
    assert handle.get("status") == "dispatched", handle
    return handle


def _sid():
    with _active_subagents_lock:
        return next(iter(_active_subagents), None)


def _handoff(session_id, data="build", task_id=None):
    return json.loads(_handle_process(
        {"action": "handoff", "session_id": session_id, "data": data, "resume_on_exit": True}, task_id=task_id or _sid()))


def _waiting_child(command, handoffs=1, second=None):
    """A child whose first round starts ``command`` and hands it off (``handoffs`` times), then ends its turn."""
    child = _fake_child()
    seen = {"handoffs": [], "listed": None}

    def converse(**kwargs):
        child.conversations.append(kwargs)
        if len(child.conversations) == 1:
            sid = _sid()
            session = process_registry.spawn_local(command, task_id=sid, owner_task_id=sid)
            seen["session"] = session
            for _ in range(handoffs):
                seen["handoffs"].append(_handoff(session.id))
            return {"final_response": "waiting for the build", "completed": True, "interrupted": False,
                    "api_calls": 1, "messages": [{"role": "user", "content": "go"},
                                                 {"role": "assistant", "content": "waiting for the build"}]}
        return {"final_response": second or "Build finished: done", "completed": True, "interrupted": False,
                "api_calls": 2, "messages": []}

    child.run_conversation.side_effect = converse
    child.seen = seen
    return child


def test_child_ends_its_turn_waiting_is_resumed_with_the_result_and_reports_once(seams):
    child = _waiting_child("sleep 5; echo done")
    seams(child)
    handle = _call(_Parent(), "build it and wait")
    run_id = handle["delegation_id"]

    wait_until(lambda: len(child.conversations) == 1 and child.seen["handoffs"], what="the first round")
    # While the job runs the child is waiting, not done, and nothing reaches the parent.
    wait_until(lambda: any(r.get("status") == "waiting" for r in _active_subagents.values()), what="waiting status")
    listed = _list_payload(_Parent())
    assert listed["subagents"][0]["status"] == "waiting" and "sleep 5" in listed["subagents"][0]["waiting_on"][0]
    assert _completions(run_id) == []
    assert child.seen["handoffs"][0]["status"] == "watching"

    event = wait_until(lambda: _completions(run_id), timeout=30, what="the child's final result")[0]
    second = child.conversations[1]
    assert "done" in second["user_message"] and "exited with code 0" in second["user_message"]
    assert second["conversation_history"][-1]["content"] == "waiting for the build"
    assert [r["summary"] for r in event["results"]] == ["Build finished: done"]
    time.sleep(0.5)
    assert _completions(run_id) == []  # delivered once


def test_handing_off_the_same_command_again_returns_the_first_watch(seams):
    child = _waiting_child("sleep 2; echo done", handoffs=2)
    seams(child)
    handle = _call(_Parent(), "go")
    wait_until(lambda: len(child.seen["handoffs"]) == 2, what="both handoffs")
    first, again = child.seen["handoffs"]
    assert first["status"] == "watching" and again["status"] == "already_watched"
    assert first["session_id"] == again["session_id"]
    assert len(wait.waits_of(child)) <= 1
    wait_until(lambda: _completions(handle["delegation_id"]), timeout=30, what="completion")


def test_a_second_session_with_the_same_command_is_deduped():
    child = _fake_child()
    one = process_registry.spawn_local("sleep 3", task_id="sa-x", owner_task_id="sa-x")
    two = process_registry.spawn_local("sleep 3", task_id="sa-x", owner_task_id="sa-x")
    try:
        a = wait.watch(child, one, "x", 24)
        b = wait.watch(child, two, "x", 24)
        assert a["created"] and not b["created"] and b["session_id"] == one.id
        assert len(wait.waits_of(child)) == 1
    finally:
        process_registry.kill_process(one.id)
        process_registry.kill_process(two.id)


def test_wait_limit_resumes_with_a_timeout_notice():
    child = _fake_child()
    session = process_registry.spawn_local("sleep 30", task_id="sa-x", owner_task_id="sa-x")
    try:
        wait.watch(child, session, "x", 0.0)  # the limit has passed at once
        message = wait.await_exit(child, None, lambda: False)
        assert "Wait limit reached" in message and "still running" in message
        assert wait.waits_of(child) == []
    finally:
        process_registry.kill_process(session.id)


def test_stopping_a_waiting_child_ends_the_wait():
    child = _fake_child()
    session = process_registry.spawn_local("sleep 30", task_id="sa-x", owner_task_id="sa-x")
    try:
        wait.watch(child, session, "x", 24)
        stop = threading.Timer(0.3, lambda: None)
        flag = {"stop": False}
        threading.Timer(0.3, lambda: flag.update(stop=True)).start()
        assert wait.await_exit(child, None, lambda: flag["stop"]) is None
    finally:
        process_registry.kill_process(session.id)


def test_restart_rearms_a_waiting_child(seams):
    child = _waiting_child("sleep 8; echo rearmed")
    seams(child)
    handle = _call(_Parent(), "go")
    run_id = handle["delegation_id"]
    wait_until(lambda: any(r.get("status") == "waiting" for r in _active_subagents.values()), what="waiting")

    # The child's stored session, which the next gateway rebuilds it from (the fake child writes none).
    from hermes_constants import get_hermes_home
    from persistence_assembly import open_persistence, profile_scope
    from tests.fixtures.storage_seed import seed_messages, seed_session
    with open_persistence(profile_scope(home=get_hermes_home())) as store:
        seed_session(store, "child-0", "subagent")
        seed_messages(store, "child-0", {"role": "user", "content": "go"},
                      {"role": "assistant", "content": "waiting for the build"})
    # The old gateway stops the waiting child at a clean point; the unit and the process outlive it.
    assert ad.hand_off_for_restart(2.0, 8.0) == 1
    assert _completions(run_id) == []
    row = json.loads(_row(run_id))
    waits = row["children"]["0"]["waits"]
    assert len(waits) == 1 and "sleep 8" in waits[0]["command"]
    session = child.seen["session"]
    assert not session.exited  # the job kept running

    # The next gateway rebuilds the child; it goes on waiting instead of starting a conversation.
    ad._reset_for_tests()
    with _active_subagents_lock:
        _active_subagents.clear()
    second = _fake_child()
    seams(second)
    assert ad.adopt_handed_off_delegations(handoff._resume_unit) == 1
    event = wait_until(lambda: _completions(run_id), timeout=30, what="the re-armed child's result")[0]
    assert len(second.conversations) == 1, json.dumps(event, default=str)[:3000]  # one round only: the wake-up with the result
    assert "rearmed" in second.conversations[0]["user_message"]
    assert event["status"] == "completed"


def _row(delegation_id):
    import sqlite3
    from hermes_constants import get_hermes_home
    conn = sqlite3.connect(get_hermes_home() / "state.db")
    try:
        task = conn.execute("SELECT task_json FROM async_delegations WHERE delegation_id=?", (delegation_id,)).fetchone()[0]
        return json.dumps(json.loads(task)["handoff"])
    finally:
        conn.close()


def test_the_child_prompt_and_tool_notes_name_the_wait():
    from tools.delegate_tool_progress import _build_child_system_prompt
    from tools.process_registry import PROCESS_SCHEMA
    from tools.terminal_tool_background import _SUBAGENT_NOTIFY_NOTE
    assert "resume_on_exit=true" in _build_child_system_prompt()
    assert "resume_on_exit" in _SUBAGENT_NOTIFY_NOTE
    assert "resume_on_exit" in PROCESS_SCHEMA["parameters"]["properties"]
