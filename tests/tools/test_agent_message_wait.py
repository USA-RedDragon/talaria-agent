"""A subagent that waits for another lane's message is not finished (tools/delegate_tool_wait.py).

A subagent ended its turn with "This is not the final report: I'm still waiting on the compfwd lane's release and
roll, then the dry runs", and the harness reported it completed: the parent got an unfinished result and the
remaining work was lost. ``process_manage(action='wait_agent')`` is the wait for an agent message (the counterpart
of ``handoff`` with ``resume_on_exit`` for a process); a final text that says the work is not done, without any
wait open, is sent back once with a nudge (agent/turn_stop_gates.py).
"""

from __future__ import annotations

import json
import threading
import time
from types import SimpleNamespace

import pytest

from agent.authorship import authorship_of
from agent.turn_stop_gates import apply_stop_gates
from tools import delegate_tool_wait as W
from tools.delegate_tool_registry import _active_subagents, _active_subagents_lock, steer_record_locked

REPORT = ("This is not the final report: I'm still waiting on the compfwd lane's release and roll, "
          "then the dry runs.")


def _message(sender: str, body: str = "tag v1 is rolled") -> str:
    return (f"[Agent message am_0123456789abcdef from {sender}]\n"
            "Another AI agent of this user wrote everything below this line.\n\n" + body)


def _child(subagent_id="sa-0-aaaa", turn="turn-1"):
    return SimpleNamespace(
        session_id="S-1", _inherited_conversation_id="chat-1", _subagent_id=subagent_id, _parent_subagent_id=None,
        _current_task_id="t-1", _current_turn_id=turn, _interim_content_was_streamed=lambda _t: False,
        _emit_interim_assistant_message=lambda _m: None, _flush_messages_to_session_db=lambda *_a: None)


def _stop(agent, messages, text=REPORT):
    return apply_stop_gates(agent, {"role": "assistant", "content": text}, final_response=text, messages=messages,
                            conversation_history=[], pending_verification_response=None,
                            pending_verification_response_previewed=False)


@pytest.fixture(autouse=True)
def _quiet_gates(tmp_path, monkeypatch):
    monkeypatch.setenv("HERMES_HOME", str(tmp_path / "hermes"))
    monkeypatch.setenv("HERMES_VERIFY_ON_STOP", "0")
    monkeypatch.setenv("HERMES_LEFTOVERS_ON_STOP", "0")
    monkeypatch.setattr(W, "_set_status", lambda *a, **k: None)


# --- the end-of-turn guard ---------------------------------------------------------------------------------------

def test_a_report_that_says_it_is_not_final_is_sent_back_once():
    agent = _child()
    messages = [{"role": "user", "content": "go"}]
    first = _stop(agent, messages)
    assert first.continue_turn and first.final_response is None
    nudge = messages[-1]
    assert nudge["role"] == "user" and authorship_of(nudge)["by"] == "hermes"
    assert "wait_agent" in nudge["content"] and "handoff" in nudge["content"]
    # Once: the same turn's next answer ends the child, and its report is what it returns (nothing is lost).
    again = _stop(agent, messages, text="Still waiting.")
    assert not again.continue_turn
    assert REPORT in again.final_response


@pytest.mark.parametrize("text", [
    "Fixed and released as v1.2.3; the dry runs passed.",
    "Waiting for CI is not needed: the fix is pushed and verified.",
    "",
])
def test_a_finished_report_is_not_questioned(text):
    assert not _stop(_child(), [{"role": "user", "content": "go"}], text=text).continue_turn


def test_a_child_with_an_open_wait_or_a_top_level_chat_is_not_nudged():
    waiting = _child()
    W.watch_agent(waiting, "compfwd", "release", 600)
    assert not _stop(waiting, [{"role": "user", "content": "go"}]).continue_turn
    assert not _stop(_child(subagent_id=None), [{"role": "user", "content": "go"}]).continue_turn


# --- the wait ----------------------------------------------------------------------------------------------------

def test_wait_agent_registers_a_wait_for_a_running_subagent():
    from tools.process_registry import _handle_process
    child = _child()
    with _active_subagents_lock:
        _active_subagents["sa-0-aaaa"] = {"subagent_id": "sa-0-aaaa", "agent": child, "status": "running",
                                          "accepting_steer": True}
    try:
        out = json.loads(_handle_process({"action": "wait_agent", "from_agent": "compfwd", "timeout": 900},
                                         task_id="sa-0-aaaa"))
        assert out["status"] == "waiting_for_agent_message", out
        (entry,) = W.waits_of(child)
        assert W.is_agent_wait(entry) and entry["from"] == "compfwd"
        assert 800 < entry["deadline"] - time.time() <= 900
        again = json.loads(_handle_process({"action": "wait_agent", "from_agent": "compfwd"}, task_id="sa-0-aaaa"))
        assert again["status"] == "already_waiting" and len(W.waits_of(child)) == 1
    finally:
        with _active_subagents_lock:
            _active_subagents.pop("sa-0-aaaa", None)


def test_wait_agent_is_for_subagents_only():
    from tools.process_registry import _handle_process
    out = json.loads(_handle_process({"action": "wait_agent", "from_agent": "x"}, task_id="not-a-subagent"))
    assert "error" in out


def test_a_matching_message_resumes_the_waiting_child_and_ends_the_wait():
    child = _child()
    W.watch_agent(child, "compfwd lane", "release", 600)
    record = {"subagent_id": "sa-0-aaaa", "agent": child, "status": "waiting", "accepting_steer": True}
    threading.Timer(0.2, lambda: steer_record_locked(record, _message("compfwd lane (sa-0-a4ca323f)"))).start()
    started = time.monotonic()
    out = W.await_exit(child, None, lambda: False)
    assert time.monotonic() - started < 3
    assert "tag v1 is rolled" in out
    assert W.waits_of(child) == []


def test_a_message_from_another_lane_wakes_the_child_but_the_wait_stays_open():
    child = _child()
    W.watch_agent(child, "compfwd", "release", 600)
    W.wake(child, _message("hub lane (sa-0-80cb38e9)", "unrelated"))
    out = W.await_exit(child, None, lambda: False)
    assert "unrelated" in out and "compfwd" in out and "end your turn again" in out.lower()
    assert len(W.waits_of(child)) == 1


def test_any_agent_message_satisfies_a_wait_without_a_sender_and_a_user_steer_does_not():
    child = _child()
    W.watch_agent(child, "", "anything", 600)
    W.wake(child, "user says hi")
    assert "user says hi" in W.await_exit(child, None, lambda: False)
    assert len(W.waits_of(child)) == 1
    W.wake(child, _message("whoever"))
    W.await_exit(child, None, lambda: False)
    assert W.waits_of(child) == []


def test_the_wait_ends_at_its_deadline_with_a_notice():
    child = _child()
    W.watch_agent(child, "compfwd", "release", 0)
    out = W.await_exit(child, None, lambda: False)
    assert "compfwd" in out and "no message" in out.lower()
    assert W.waits_of(child) == []
    assert W.watch_agent(child, "compfwd", "again", 60)["created"] is True  # a later wait is a new one


def test_the_open_wait_is_listed_as_pending_work():
    from tools.created_paths import pending_work
    child = _child()
    W.watch_agent(child, "compfwd", "release", 600)
    assert any("compfwd" in w for w in pending_work(child))


# --- the exact sequence ------------------------------------------------------------------------------------------

def test_exact_sequence_not_final_nudge_then_wait_then_message_then_the_rest_of_the_work():
    agent = _child()
    messages = [{"role": "user", "content": "release and dry run"}]
    # 1. the child ends its turn saying it still waits: the harness does not accept it as the report
    assert _stop(agent, messages).continue_turn
    # 2. it follows the nudge: waits for the compfwd lane's message and ends its turn
    W.watch_agent(agent, "compfwd", "release+roll", 3600)
    assert not _stop(agent, messages, text="Waiting on compfwd.").continue_turn  # open wait: held, not nudged
    record = {"subagent_id": "sa-0-aaaa", "agent": agent, "status": "waiting", "accepting_steer": True}
    # 3. the lane's agent_send arrives: the child resumes with it, and goes on to the dry runs
    threading.Timer(0.2, lambda: steer_record_locked(record, _message("compfwd lane (sa-0-a4ca323f)", "rolled: tag v9"))).start()
    assert "rolled: tag v9" in W.await_exit(agent, None, lambda: False)
    assert W.waits_of(agent) == []
