"""A restart never re-wakes a subagent whose stored turn already ended with its final answer."""

import json
import threading

import pytest

from tools import async_delegation as ad
from tools import delegate_tool_handoff as handoff
from tests.fixtures.legacy_seed import append_message, create_session, end_session, get_session
from tests.tools.test_delegation_restart_handoff import (
    PARENT, _clean_state, _resume_unit, _session_db, _stored_child, resume_seams,
)

__all__ = ["_clean_state", "resume_seams"]


def _answered(db, text="All done: the fix is pushed."):
    create_session(db, session_id=PARENT, source="telegram")
    create_session(db, session_id="child-1", source="subagent", parent_session_id=PARENT,
                      model_config={"_delegate_from": PARENT, "_subagent_id": "sa-1-abcd"})
    append_message(db, "child-1", "user", content="task 1")
    calls = [{"id": "call_a", "type": "function", "function": {"name": "read_file", "arguments": "{}"}}]
    append_message(db, "child-1", "assistant", content="", tool_calls=calls)
    append_message(db, "child-1", "tool", content="file text", tool_name="read_file", tool_call_id="call_a")
    append_message(db, "child-1", "assistant", content=text)
    end_session(db, "child-1", "agent_close")


def _built_children(monkeypatch):
    built = []
    real = handoff._ResumedUnit._build

    def spy(self, index, spec, parent, db):
        built.append(index)
        return real(self, index, spec, parent, db)

    monkeypatch.setattr(handoff._ResumedUnit, "_build", spy)
    return built


def test_a_child_that_gave_its_final_answer_is_not_resumed(resume_seams, monkeypatch):
    db = _session_db()
    _answered(db)
    built = _built_children(monkeypatch)
    result = handoff._ResumedUnit(_resume_unit()).run()
    assert built == []
    entry = next(r for r in result["results"] if r["task_index"] == 1)
    assert entry["status"] == "completed" and entry["summary"] == "All done: the fix is pushed."
    assert get_session(db, "child-1")["ended_at"] is not None


def test_a_child_cut_mid_turn_still_resumes(resume_seams, monkeypatch):
    db = _session_db()
    _stored_child(db, cut=True)
    built = _built_children(monkeypatch)
    handoff._ResumedUnit(_resume_unit()).run()
    assert built == [1]


def test_a_child_waiting_on_a_handed_off_process_still_resumes(resume_seams, monkeypatch):
    db = _session_db()
    _answered(db, "Waiting on the build.")
    raw = _resume_unit()
    raw["handoff"]["children"]["1"]["waits"] = [{"session_id": "proc_1", "command": "make", "note": "build",
                                                  "since": 1.0, "deadline": 2.0}]
    built = _built_children(monkeypatch)
    handoff._ResumedUnit(raw).run()
    assert built == [1]


def test_a_second_handoff_drops_the_records_the_first_one_left_on_a_child():
    from tests.tools.test_delegation_restart_handoff import _dispatch, _row
    stop = threading.Event()
    first = {"units": [{"delegation_id": "deleg_nested", "task_indexes": [0], "done": False}], "waiting": True,
             "waits": [{"session_id": "proc_1", "command": "make"}]}
    states = iter([first, {"cwd": "/work/one"}])

    def handoff_fn(deadline, state):
        state["1"] = dict(next(states))
        stop.set()

    def runner():
        stop.wait(10)
        return {"results": [{"task_index": i, "status": "interrupted", "summary": None} for i in range(3)]}

    delegation_id = _dispatch(runner, handoff_fn)
    assert ad.hand_off_for_restart(2.0, 8.0) == 1
    child = json.loads(_row(delegation_id)["task_json"])["handoff"]["children"]["1"]
    assert child["units"] and child["waiting"] is True and child["waits"]

    stop.clear()
    assert ad._persist_handoff(delegation_id, [], [1], {"1": next(states)}) is True
    child = json.loads(_row(delegation_id)["task_json"])["handoff"]["children"]["1"]
    assert child["cwd"] == "/work/one"
    assert not child.get("units") and not child.get("waiting") and not child.get("waits")


def test_a_child_whose_turn_a_restart_closed_with_a_notice_still_resumes(resume_seams, monkeypatch):
    from agent.turn_failure_copy import FAILED_TURN_NOTICE
    db = _session_db()
    _answered(db, FAILED_TURN_NOTICE)
    built = _built_children(monkeypatch)
    handoff._ResumedUnit(_resume_unit()).run()
    assert built == [1]


@pytest.mark.parametrize("elapsed", ["0.0s", "0.6s", "123.4s"])
def test_a_stored_interrupt_notice_of_any_elapsed_time_still_resumes(resume_seams, monkeypatch, elapsed):
    from agent.conversation_loop import INTERRUPT_WAITING_FOR_MODEL_PREFIX
    from agent.message_sanitization import close_interrupted_tool_sequence
    db = _session_db()
    create_session(db, session_id=PARENT, source="telegram")
    create_session(db, session_id="child-1", source="subagent", parent_session_id=PARENT,
                   model_config={"_delegate_from": PARENT, "_subagent_id": "sa-1-abcd"})
    append_message(db, "child-1", "user", content="task 1")
    calls = [{"id": "call_a", "type": "function", "function": {"name": "read_file", "arguments": "{}"}}]
    append_message(db, "child-1", "assistant", content="", tool_calls=calls)
    append_message(db, "child-1", "tool", content="file text", tool_name="read_file", tool_call_id="call_a")
    # the closing row exactly as the finalizer writes it for a call cut by the restart
    msgs = [{"role": "tool", "content": "file text"}]
    close_interrupted_tool_sequence(msgs, f"{INTERRUPT_WAITING_FOR_MODEL_PREFIX}{elapsed} elapsed).", stopped=True)
    append_message(db, "child-1", "assistant", content=msgs[-1]["content"],
                   display_metadata=msgs[-1].get("display_metadata"))
    end_session(db, "child-1", "agent_close")
    built = _built_children(monkeypatch)
    handoff._ResumedUnit(_resume_unit()).run()
    assert built == [1]


def test_a_streamed_partial_cut_by_the_restart_still_resumes(resume_seams, monkeypatch):
    db = _session_db()
    create_session(db, session_id=PARENT, source="telegram")
    create_session(db, session_id="child-1", source="subagent", parent_session_id=PARENT,
                   model_config={"_delegate_from": PARENT, "_subagent_id": "sa-1-abcd"})
    append_message(db, "child-1", "user", content="task 1")
    # turn_api_call.handle_api_interrupt: the streamed text so far, marked interrupted
    append_message(db, "child-1", "assistant", content="I will now check the", display_metadata={"interrupted": True})
    end_session(db, "child-1", "agent_close")
    built = _built_children(monkeypatch)
    handoff._ResumedUnit(_resume_unit()).run()
    assert built == [1]
