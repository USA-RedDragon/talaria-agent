from types import SimpleNamespace
from unittest.mock import patch

from agent import compaction_workstate as ws
from agent import compaction_workstate_parts as parts
from session_rules.authorship import SUBAGENT_RESULT, injected
from tools.process_registry_notifications import _format_async_delegation


def completion(i):
    text = _format_async_delegation({
        "delegation_id": f"deleg_12345678-{i+1}", "goals": ["read the brief " * 35] * 40,
        "results": [{"task_index": i, "status": "completed", "subagent_id": f"sa-{i}",
                     "summary": f"Verified tree-{i:02d} at commit-{i:02d}\nchecks passed"}],
    })
    return {"role": "user", "content": text, "display_metadata": {"authorship": injected(SUBAGENT_RESULT)}}


def test_burst_survives_two_handoffs_without_repeating_the_briefs():
    agent = SimpleNamespace(session_id="parent")
    live = [{"subagent_id": f"sa-live-{i:02d}", "goal": "test " * 200} for i in range(20)]
    msgs = [completion(i) for i in range(40)]
    with patch.object(ws, "_running_processes", return_value=[]), patch.object(ws, "_open_subagents", return_value=live):
        first = ws.build(agent, msgs)
        second = ws.build(agent, [{"role": "user", "content": first}, msgs[-1]])
    for block in (first, second):
        for i in range(20):
            assert block.count(f"sa-live-{i:02d}") == 1
        for i in range(40):
            assert block.count(f"tree-{i:02d}") == 1
        assert "read the brief" not in block
        assert len(block) < 12000


def test_handoff_is_not_a_plan_or_a_question():
    prior = "[CONTEXT COMPACTION — REFERENCE ONLY]\nPlan:\n1. one\n2. two\n3. three\nShould I proceed?"
    summary = {"role": "assistant", "content": prior, "_compressed_summary": True}
    assert parts.from_messages([summary]) == parts.Parts()
    assert ws._last_agent_message([summary]) == ""


def test_separate_delegations_in_one_delivery_keep_both_transcript_keys():
    first, second = completion(0), completion(1)
    first["content"] = ("[IMPORTANT: 2 background subagent delegations completed for this session.]\n"
                        + first["content"] + "\n" + second["content"].replace("deleg_12345678", "deleg_98765432"))
    got = parts.from_messages([first]).results
    assert len(got) == 2
    assert "deleg_12345678 task_index=0 completed: Verified tree-00" in got[0]
    assert "deleg_98765432 task_index=1 completed: Verified tree-01" in got[1]


def test_completion_connects_back_to_the_todo_owner():
    got = parts.from_messages([completion(6)]).results[0]
    assert "sa-6" in got and "task_index=6" in got and "commit-06" in got


def test_handoff_reads_current_work_only_from_owned_workers():
    from tools import delegate_tool_registry as registry
    from tools.todo_tool import TodoStore

    store = TodoStore()
    store.write([{"id": "verify", "content": "Verify tree at abc123", "status": "in_progress"}])
    agent = SimpleNamespace(session_id="parent", persistence=None)
    with patch.dict(registry._active_subagents, {}, clear=True):
        for i in range(21):
            registry._register_subagent({"subagent_id": f"sa-live-{i:02d}", "goal": "Start",
                                         "agent": SimpleNamespace(_todo_store=store),
                                         "owner_agent_session_id": "parent" if i < 20 else "other"})
        compressed = [{"role": "assistant", "content": "Handoff", "_compressed_summary": True}]
        ws.fold(agent, compressed, [completion(4)])
        block = compressed[-1]["content"]
        assert block.count("Verify tree at abc123") == 20
        assert "sa-live-20" not in block
        assert "commit-04" in block
