"""gateway.restart_turn_handoff_boundary, agent side: a turn asked to hand off stops at its next step boundary
(nothing cut, nothing written that is not a finished step) and the next gateway's agent resumes it from the
durable transcript: no second user row, no synthetic text, no repeated model call or tool run."""
import json
import tempfile
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import MagicMock, patch

import pytest

from agent import turn_boundary_handoff as boundary
from run_agent import AIAgent
from tests.fixtures.storage_read import conversation
from tests.fixtures.legacy_seed import create_session, owner_store


@pytest.fixture(autouse=True)
def _quiet(monkeypatch):
    monkeypatch.setattr("agent.title_generator.maybe_auto_title", lambda *args, **kwargs: None)


def _tool_defs(*names):
    return [{"type": "function", "function": {"name": n, "description": n, "parameters": {"type": "object", "properties": {}}}}
            for n in names]


def _agent(db, session_id):
    home = Path(tempfile.mkdtemp(prefix="hermes-test-home-"))
    (home / "logs").mkdir(parents=True, exist_ok=True)
    with (patch("model_tools.get_tool_definitions", return_value=_tool_defs("web_search")),
          patch("model_tools.check_toolset_requirements", return_value={}),
          patch("agent.process_bootstrap.OpenAI"),
          patch("run_agent._hermes_home", home),
          patch("agent.model_metadata.fetch_model_metadata", return_value={})):
        agent = AIAgent(api_key="test-key", base_url="https://openrouter.ai/api/v1", quiet_mode=True,
                        skip_context_files=True, skip_memory=True)
    agent.client = MagicMock()
    agent._cached_system_prompt = "You are helpful."
    agent._use_prompt_caching = False
    agent.compression_enabled = False
    agent.save_trajectories = False
    agent._session_db = agent.persistence = db
    agent._session_db_created = True
    agent.session_id = session_id
    agent._last_flushed_db_idx = 0
    agent._flushed_db_message_ids = set()
    agent._flushed_db_message_session_id = None
    agent._persist_disabled = False
    return agent


def _call(call_id="c1"):
    return SimpleNamespace(id=call_id, type="function", function=SimpleNamespace(name="web_search", arguments="{}"))


def _response(content="", tool_calls=None):
    msg = SimpleNamespace(content=content, tool_calls=tool_calls)
    return SimpleNamespace(choices=[SimpleNamespace(message=msg, finish_reason="tool_calls" if tool_calls else "stop")],
                           model="test/model", usage=None)


def _db(tmp_path, session_id="s1"):
    db = owner_store(tmp_path)
    create_session(db, session_id=session_id, source="tui", model="test/model")
    return db


def _rows(tmp_path, session_id="s1"):
    db = owner_store(tmp_path)
    try:
        return conversation(db, session_id)
    finally:
        db.close()


def _run(agent, text, history=None):
    with (patch.object(agent, "_persist_session"), patch.object(agent, "_save_trajectory"),
          patch.object(agent, "_cleanup_task_resources")):
        return agent.run_conversation(text, conversation_history=history)


def _resume(tmp_path, final="done"):
    """The next gateway: a fresh agent on the same store resumes the handed-off turn."""
    db = owner_store(tmp_path)
    agent = _agent(db, "s1")
    agent.client.chat.completions.create.side_effect = [_response(final)]
    history = conversation(db, "s1")
    text = boundary.adopt_turn(history, agent)
    return agent, _run(agent, text, history), db


def _assert_one_clean_turn(rows):
    assert [r["role"] for r in rows].count("user") == 1
    blob = json.dumps(rows)
    assert "Hermes restarted" not in blob and "Gateway restarting" not in blob
    assert not any(r.get("display_kind") == "failed_turn" for r in rows)


def test_boundary_after_the_model_call_runs_the_tools_once_on_the_next_gateway(tmp_path):
    db = _db(tmp_path)
    agent = _agent(db, "s1")
    tools = []

    def model(**kwargs):
        boundary.request(agent)  # the restart asks while the call streams
        return _response("Searching now.", [_call()])

    agent.client.chat.completions.create.side_effect = model
    with patch("model_tools.handle_function_call", side_effect=lambda *a, **k: tools.append(1) or "result-1"):
        result = _run(agent, "search something")
        assert result["handed_off"] is True and result["final_response"] == ""
        assert result["failed"] is False and result["interrupted"] is False
        assert tools == []  # the tool round had not started: it runs on the next gateway
        assert agent.client.chat.completions.create.call_count == 1
        assert [r["role"] for r in _rows(tmp_path)] == ["user", "assistant"]

        resumed, final, _ = _resume(tmp_path)
    assert final["final_response"] == "done" and not final.get("handed_off")
    assert tools == [1]  # exactly once, across both gateways
    assert resumed.client.chat.completions.create.call_count == 1  # no model call to decide what to redo
    sent = resumed.client.chat.completions.create.call_args.kwargs["messages"]
    assert [m["role"] for m in sent if m["role"] != "system"] == ["user", "assistant", "tool"]
    rows = _rows(tmp_path)
    assert [r["role"] for r in rows] == ["user", "assistant", "tool", "assistant"]
    assert rows[2]["tool_call_id"] == "c1" and "result-1" in rows[2]["content"]
    _assert_one_clean_turn(rows)


def test_boundary_after_a_tool_round_keeps_its_result_and_calls_the_model_once(tmp_path):
    db = _db(tmp_path)
    agent = _agent(db, "s1")
    tools = []

    def tool(*args, **kwargs):
        boundary.request(agent)  # the restart asks while the tool runs: the tool finishes
        tools.append(1)
        return "result-1"

    agent.client.chat.completions.create.side_effect = [_response("", [_call()])]
    with patch("model_tools.handle_function_call", side_effect=tool):
        result = _run(agent, "search something")
        assert result["handed_off"] is True
        assert tools == [1]
        assert agent.client.chat.completions.create.call_count == 1  # stopped before the next model call
        assert [r["role"] for r in _rows(tmp_path)] == ["user", "assistant", "tool"], _rows(tmp_path)
        resumed, final, _ = _resume(tmp_path)
    assert final["final_response"] == "done"
    assert tools == [1]  # the finished tool is not run again
    assert resumed.client.chat.completions.create.call_count == 1
    rows = _rows(tmp_path)
    assert [r["role"] for r in rows] == ["user", "assistant", "tool", "assistant"]
    _assert_one_clean_turn(rows)


def test_withdrawn_prompt_leaves_its_call_unexecuted_and_unwritten(tmp_path):
    db = _db(tmp_path)
    agent = _agent(db, "s1")

    def parked(*args, **kwargs):
        boundary.withdraw(agent)  # the gateway hands the parked turn off; the prompt's wait ends
        return "BLOCKED: cancelled"

    agent.client.chat.completions.create.side_effect = [_response("", [_call()])]
    with patch("model_tools.handle_function_call", side_effect=parked):
        result = _run(agent, "search something")
    assert result["handed_off"] is True and result["final_response"] == ""
    assert [r["role"] for r in _rows(tmp_path)] == ["user", "assistant"]
    assert not boundary.withdrawn(agent) and not boundary.requested(agent)  # the cached agent is clean again
    with patch("model_tools.handle_function_call", return_value="answered") as run:
        _, final, _ = _resume(tmp_path)
    assert run.call_count == 1 and final["final_response"] == "done"
    _assert_one_clean_turn(_rows(tmp_path))


def test_without_a_request_the_turn_is_unchanged(tmp_path):
    db = _db(tmp_path)
    agent = _agent(db, "s1")
    agent.client.chat.completions.create.side_effect = [_response("", [_call()]), _response("done")]
    with patch("model_tools.handle_function_call", return_value="result-1") as run:
        result = _run(agent, "search something")
    assert result["final_response"] == "done" and "handed_off" not in result
    assert run.call_count == 1
    assert [r["role"] for r in _rows(tmp_path)] == ["user", "assistant", "tool", "assistant"]


def test_a_cancelled_request_does_not_stop_the_turn(tmp_path):
    db = _db(tmp_path)
    agent = _agent(db, "s1")
    boundary.request(agent)
    boundary.cancel(agent)
    agent.client.chat.completions.create.side_effect = [_response("done")]
    assert _run(agent, "hi")["final_response"] == "done"


def test_pending_tool_calls_names_only_unanswered_calls():
    rows = [{"role": "user", "content": "x"},
            {"role": "assistant", "content": "", "tool_calls": [{"id": "a", "function": {"name": "t", "arguments": "{}"}},
                                                                {"id": "b", "function": {"name": "t", "arguments": "{}"}}]},
            {"role": "tool", "tool_call_id": "a", "content": "ok"}]
    row, calls = boundary.pending_tool_calls(rows)
    assert row is rows[1] and [c["id"] for c in calls] == ["b"]
    rows.append({"role": "tool", "tool_call_id": "b", "content": "ok"})
    assert boundary.pending_tool_calls(rows) == (None, [])
