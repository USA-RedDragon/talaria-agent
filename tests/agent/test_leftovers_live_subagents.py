"""The end-of-task gate never lists what a still-running subagent created, however the subagent runs: in the
background (async delegation), or stopped for a gateway restart and resumed by the next gateway. Only the real
final answer of a parent with no live subagent lists a finished subagent's kept paths."""

from __future__ import annotations

from types import SimpleNamespace

import pytest

from agent.turn_stop_gates import apply_stop_gates
from tools import created_paths as cp
from tools import delegate_tool_registry as reg
from tools.delegate_tool_child_run import _SchemaOutcome, _build_result_entry, _subagent_record


def _agent(subagent_id=None, turn="turn-1"):
    return SimpleNamespace(
        session_id="S-1", _inherited_conversation_id="chat-1", _subagent_id=subagent_id, _parent_subagent_id=None,
        _current_task_id="t-" + (subagent_id or "root"), _current_turn_id=turn, _delegate_goal="Prove more",
        _interim_content_was_streamed=lambda _text: False, _emit_interim_assistant_message=lambda _msg: None,
        _flush_messages_to_session_db=lambda *_a: None)


def _stop(agent, messages):
    return apply_stop_gates(agent, {"role": "assistant", "content": "done"}, final_response="done",
                            messages=messages, conversation_history=[], pending_verification_response=None,
                            pending_verification_response_previewed=False)


@pytest.fixture()
def work(tmp_path, monkeypatch):
    from tools.terminal_tool_lifecycle import cleanup_all_environments
    monkeypatch.setenv("HERMES_HOME", str(tmp_path / "hermes"))
    monkeypatch.setenv("HERMES_VERIFY_ON_STOP", "0")
    monkeypatch.setenv("HERMES_LEFTOVERS_ON_STOP", "1")
    monkeypatch.setenv("TERMINAL_ENV", "local")
    with reg._active_subagents_lock:
        reg._active_subagents.clear()
    root = tmp_path / "home" / ".cache"
    root.mkdir(parents=True)
    cleanup_all_environments()
    yield root
    cleanup_all_environments()
    with reg._active_subagents_lock:
        reg._active_subagents.clear()


def _start(child, parent):
    """What ``_run_single_child`` does when a child starts: it joins the live registry."""
    from tools.delegate_tool_child_run import _register_child
    _register_child(child, parent, "Prove more", owner_session_id=None, owner_transport=None,
                    owner_session_record=None)


def _end(child, *, handed_off=False):
    """What ``_run_single_child`` does when a child's run ends: a result entry, then it leaves the registry."""
    child._delegate_restart_handoff = handed_off
    result = {"final_response": "" if handed_off else "all done", "completed": True, "handed_off": handed_off,
              "interrupted": False, "api_calls": 3, "messages": []}
    entry = _build_result_entry(child, result, 0, 1.0, _SchemaOutcome(None, None, [], 0))
    reg._unregister_subagent(child._subagent_id, agent=child)
    return entry


def test_a_background_subagent_that_is_running_is_not_listed_until_it_finishes(work):
    parent, kid = _agent(), _agent("sa-0-b7970b2c")
    _start(kid, parent)
    (work / "hx-provemore").mkdir()
    cp.record(kid, [{"path": str(work / "hx-provemore"), "dir": True}], "terminal", "mkdir hx-provemore")

    messages = [{"role": "user", "content": "go"}]
    assert not _stop(parent, messages).continue_turn and len(messages) == 1

    entry = _end(kid)
    assert entry["status"] == "completed"
    parent._current_turn_id = "turn-2"
    cp.decide(kid, [str(work / "hx-provemore")], "keep", "the proof the user asked for")
    messages = []
    assert _stop(parent, messages).continue_turn
    assert f"{work / 'hx-provemore'}/" in messages[-1]["content"]


def test_a_subagent_carried_over_a_restart_is_not_finished_and_is_not_listed(work):
    parent, kid = _agent(), _agent("sa-0-b5c06035")
    _start(kid, parent)
    (work / "hx-ptrace-spike").mkdir()
    cp.record(kid, [{"path": str(work / "hx-ptrace-spike"), "dir": True}], "terminal", "mkdir hx-ptrace-spike")

    entry = _end(kid, handed_off=True)  # stopped at its step boundary for a restart; not yet resumed
    assert entry["exit_reason"] == "handed_off"
    assert "sa-0-b5c06035" not in (cp.load("chat-1").get("finished") or [])
    messages = [{"role": "user", "content": "go"}]
    assert not _stop(parent, messages).continue_turn and len(messages) == 1


def test_a_resumed_subagent_is_running_again_and_a_stale_finish_is_withdrawn(work):
    parent, kid = _agent(), _agent("sa-0-resumed")
    _start(kid, parent)
    (work / "hx-r").mkdir()
    cp.record(kid, [{"path": str(work / "hx-r"), "dir": True}], "terminal", "mkdir hx-r")
    _end(kid)
    assert "sa-0-resumed" in cp.load("chat-1")["finished"]

    _start(kid, parent)  # resumed with its context (delegate_task action=resume, or a restart)
    assert "sa-0-resumed" not in cp.load("chat-1")["finished"]
    # in the gap before the registry shows it again, the saved tree still says it runs
    reg._unregister_subagent("sa-0-resumed", agent=kid)
    assert not cp.pending(parent)


def test_the_registry_record_is_what_the_gate_reads(work):
    parent, kid = _agent(), _agent("sa-0-record")
    record = _subagent_record(kid, parent, "Prove more", owner_session_id=None, owner_transport=None,
                              owner_session_record=None)
    assert record["subagent_id"] == "sa-0-record" and record["status"] == "running"
    assert cp.creator_id(kid) == record["subagent_id"]


def test_a_live_background_delegation_of_the_chat_ends_no_turn_with_a_list(work):
    """The async registry knows a top-level chat's delegation while its child is queued, being carried over a
    restart, or not yet registered again; the chat's turn end is not its finish then."""
    from tools import async_delegation as ad
    parent, kid = _agent(), _agent("sa-0-async")
    (work / "hx-async").mkdir()
    cp.record(kid, [{"path": str(work / "hx-async"), "dir": True}], "terminal", "mkdir hx-async")
    cp.mark_finished(kid)  # a stale finish: the gate must still see the delegation as live
    cp.decide(kid, [str(work / "hx-async")], "keep", "the proof the user asked for")
    record = {"delegation_id": "deleg_test0001", "status": "running", "session_key": "chat-1",
              "parent_session_id": "S-1", "goals": ["Prove more"]}
    with ad._records_lock:
        ad._records["deleg_test0001"] = record
    try:
        messages = [{"role": "user", "content": "go"}]
        assert not _stop(parent, messages).continue_turn and len(messages) == 1
    finally:
        with ad._records_lock:
            ad._records.pop("deleg_test0001", None)
    parent._current_turn_id = "turn-2"
    messages = []
    assert _stop(parent, messages).continue_turn
    assert f"{work / 'hx-async'}/" in messages[-1]["content"]
