"""Only an explicit receipt from the owning parent clears the reminder."""
import json
from types import SimpleNamespace

from run_agent import AIAgent
from tools.delegate_tool import DELEGATE_TASK_SCHEMA


class Inbox:
    def __init__(self):
        self.rows = {"parent": {"receipt1": SimpleNamespace(
            receipt_id="receipt1", delegation_id="deleg_ab12-2", state="completed",
            result={"results": [{"task_index": 1, "subagent_id": "sa-1-green", "status": "completed",
                                 "summary": "checked output"}]})}}

    def pending_delegation_results(self, *, parent_session_id, limit):
        return list(self.rows.get(parent_session_id, {}).values())[:limit]

    def ack_delegation_result(self, *, parent_session_id, receipt_id):
        return self.rows.get(parent_session_id, {}).pop(receipt_id, None) is not None


def call(parent, action, **kwargs):
    return json.loads(AIAgent._dispatch_delegate_task(parent, dict(action=action, **kwargs)))


def test_only_explicit_ack_from_the_owner_clears_the_reminder():
    props = DELEGATE_TASK_SCHEMA["parameters"]["properties"]
    assert {"inbox", "ack"} <= set(props["action"]["enum"])
    from tools.delegation_inbox import pending_reminder

    store = SimpleNamespace(coordination=Inbox())
    parent = SimpleNamespace(session_id="parent", persistence=store)
    other = SimpleNamespace(session_id="other", persistence=store)
    before = pending_reminder(parent)
    assert "sa-1-green" in before and "receipt1" in before and "checked output" in before
    assert not pending_reminder(other)
    assert call(other, "ack", receipt_ids=["receipt1"])["acknowledged"] == []
    assert call(parent, "inbox")["pending"][0]["receipt_id"] == "receipt1"
    assert pending_reminder(parent) == before
    assert call(parent, "ack", receipt_ids=["receipt1"])["acknowledged"] == ["receipt1"]
    assert not pending_reminder(parent)

def test_nested_receipt_survives_delivery_and_gateway_carry_without_second_wake():
    from tools import delegate_tool_subunits as units
    from tools.delegation_inbox import pending_reminder

    parent = SimpleNamespace(_delegate_depth=1, session_id="nested")
    unit = units.Unit("deleg_abc", ["read"], [0], ["sa-0-old"], None, "leaf", None, None, [])
    units._add(parent, unit)
    unit.result = {"results": [{"task_index": 0, "subagent_id": "sa-0-old", "status": "error", "error": "failed"}]}
    unit.done.set()
    assert units.take_ready(parent) == [unit]
    assert "sa-0-old" in pending_reminder(parent)
    receipt = call(parent, "inbox")["pending"][0]["receipt_id"]
    restored = type("Parent", (), {"_delegate_depth": 1, "session_id": "nested"})()
    units.restore(restored, json.loads(json.dumps(units.hand_off(parent))))
    units.start_restored(restored)
    assert not units.take_ready(restored)
    assert receipt in pending_reminder(restored)
    assert call(restored, "ack", receipt_ids=[receipt])["acknowledged"] == [receipt]
    assert not pending_reminder(restored)
    assert not units.hand_off(restored)

def test_stop_rechecks_unseen_results_without_spinning_or_overriding_interrupt():
    from agent.turn_stop_gates import apply_stop_gates
    from tools.delegation_inbox import pending_reminder

    parent = SimpleNamespace(session_id="parent", persistence=SimpleNamespace(coordination=Inbox()),
                             _current_turn_id="turn", _interim_content_was_streamed=lambda *_: False,
                             _emit_interim_assistant_message=lambda *_: None,
                             _flush_messages_to_session_db=lambda *_: None,
                             tools=[{"type": "function", "function": DELEGATE_TASK_SCHEMA}])
    messages = []

    def stop():
        return apply_stop_gates(parent, {"role": "assistant", "content": "done"}, final_response="done",
                                messages=messages, conversation_history=[], pending_verification_response=None,
                                pending_verification_response_previewed=False).continue_turn

    assert stop()
    assert "receipt1" not in str(messages)
    assert not stop()
    assert "receipt1" in pending_reminder(parent)
    parent._current_turn_id = "next"
    parent._interrupt_requested = True
    assert not stop()
    parent._interrupt_requested = False
    assert stop()
    parent.tools = []
    assert not pending_reminder(parent)
    parent.tools = [{"type": "function", "function": DELEGATE_TASK_SCHEMA}]
    call(parent, "ack", receipt_ids=["receipt1"])
    parent._current_turn_id = "last"
    assert not stop()

def test_overflow_group_paging_and_invalid_ack_are_lossless():
    from tools.delegation_inbox import pending_reminder

    inbox = Inbox()
    rows = inbox.rows["parent"]
    first = rows["receipt1"]
    first.result["results"][0]["summary"] = "long " * 4000
    first.result["results"].append({"task_index": 2, "status": "error", "error": "recheck output"})
    for i in range(2, 52):
        key = f"receipt{i}"
        rows[key] = SimpleNamespace(receipt_id=key, delegation_id=f"deleg_{i}", state="error",
                                    result={"error": "failed before start"})
    parent = SimpleNamespace(session_id="parent", persistence=SimpleNamespace(coordination=inbox))
    note = pending_reminder(parent)
    assert len(note) <= 3000 and "receipt1" in note and "receipt51" not in note
    page = call(parent, "inbox", receipt_ids=["receipt1"])
    assert page["next_after"]
    tail = call(parent, "inbox", receipt_ids=["receipt1"], after=page["next_after"])
    assert tail["next_after"] is None and "recheck output" in tail["result_text"]
    for bad in ([], ["receipt1", 2], "receipt1", ["receipt1"] * 11, None):
        assert "error" in call(parent, "ack", receipt_ids=bad)
    assert len(rows) == 51
    seen = []
    while rows:
        chunk = call(parent, "inbox")
        keys = [r["receipt_id"] for r in chunk["pending"]]
        assert keys and chunk["has_more"] == (len(rows) > 10)
        assert call(parent, "ack", receipt_ids=keys)["acknowledged"] == keys
        seen.extend(keys)
    assert seen == [f"receipt{i}" for i in range(1, 52)]
    assert not pending_reminder(parent)


def test_failed_preview_does_not_hide_other_results():
    from tools.delegation_inbox import pending_reminder

    inbox = Inbox()
    inbox.rows["parent"]["receipt1"].result = {"results": [None], "error": "runner crashed"}
    parent = SimpleNamespace(session_id="parent", persistence=SimpleNamespace(coordination=inbox))
    assert "runner crashed" in pending_reminder(parent)
    assert call(parent, "inbox")["pending"][0]["receipt_id"] == "receipt1"

def test_quiet_completion_gets_one_more_request_not_an_implicit_ack():
    from tests.agent.test_empty_retry_machinery_budget import _agent, _recover
    from tools.delegation_inbox import pending_reminder

    parent = _agent()
    parent.session_id = "parent"
    parent._interrupt_requested = False
    parent.tools = [{"type": "function", "function": DELEGATE_TASK_SCHEMA}]
    parent.persistence = SimpleNamespace(coordination=Inbox())
    messages = [{"role": "user", "display_kind": "async_delegation_complete", "content": "completed"}]
    assert _recover(parent, messages).action == "continue"
    assert len(messages) == 1
    assert _recover(parent, messages).action == "break"
    assert "receipt1" in pending_reminder(parent)
