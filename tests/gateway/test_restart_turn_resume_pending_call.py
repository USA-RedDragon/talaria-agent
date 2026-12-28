"""gateway.restart_turn_handoff_boundary, resume through the gateway's own history load: the next gateway runs
the tool call(s) the handed-off turn's last assistant row left without a result (the call that raised a parked
clarify or approval, or a tool round that had not started), exactly once and under the original tool_use id. It
makes no model call to decide what to redo and writes no second assistant row.

The transcript goes through the same path a claimed resume takes on the next owner: ``load_transcript`` rows,
``TurnRunner._load_turn_history`` (``_build_gateway_agent_history``, then ``adopt_turn``), then the agent's
conversation loop. The replay cleanup there treats an unanswered tail as a crash orphan (dropped when read-only,
answered with an "effect UNKNOWN" notice otherwise); for a handed-off turn that tail is the step to run."""
import json
import tempfile
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import MagicMock, patch

import pytest

from gateway import turn_boundary
from gateway.run_turn_runner import TurnRunner
from gateway.session_transcript import SessionTranscriptMixin
from run_agent import AIAgent
from tests.fixtures.storage_read import conversation
from tests.fixtures.legacy_seed import append_message, create_session, owner_store


@pytest.fixture(autouse=True)
def _quiet(monkeypatch):
    monkeypatch.setattr("agent.title_generator.maybe_auto_title", lambda *args, **kwargs: None)


def _tool_defs(*names):
    return [{"type": "function", "function": {"name": n, "description": n, "parameters": {"type": "object", "properties": {}}}}
            for n in names]


def _agent(db, session_id, tools):
    home = Path(tempfile.mkdtemp(prefix="hermes-test-home-"))
    (home / "logs").mkdir(parents=True, exist_ok=True)
    with (patch("model_tools.get_tool_definitions", return_value=_tool_defs(*tools)),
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


def _response(content="", tool_calls=None):
    msg = SimpleNamespace(content=content, tool_calls=tool_calls)
    return SimpleNamespace(choices=[SimpleNamespace(message=msg, finish_reason="tool_calls" if tool_calls else "stop")],
                           model="test/model", usage=None)


def _handed_off_transcript(tmp_path, name, args):
    """What the old owner leaves: the turn's user row and its durable assistant row with a tool call that has
    no result (a withdrawn clarify/approval, or a boundary before the tool round)."""
    db = owner_store(tmp_path)
    create_session(db, session_id="s1", source="api_server", model="test/model")
    append_message(db, "s1", "user", "do the thing")
    append_message(db, "s1", "assistant", "", tool_calls=[
        {"id": "toolu_orig", "type": "function", "function": {"name": name, "arguments": json.dumps(args)}}])
    return db


def _resume_through_gateway(db, agent):
    """The next owner's claimed resume: transcript load, the turn runner's history phase, the loop."""
    store = SimpleNamespace(_db_for_session_id=lambda sid: db, _persistence_for_session_id=lambda sid: db, _follow_reroutes=lambda sid: sid)
    token = turn_boundary.resume_turn.set({"prompts": []})  # the claim of a handed-off admission
    try:
        ctx = SimpleNamespace(history=SessionTranscriptMixin.load_transcript(store, "s1"),
                              channel_prompt=None, user_config={}, session_key="k1", session_id="s1")
        fake = SimpleNamespace(_ctx=ctx, _runner=SimpleNamespace())
        history, _, _ = TurnRunner._load_turn_history(fake, agent, False)
    finally:
        turn_boundary.resume_turn.reset(token)
    with (patch.object(agent, "_persist_session"), patch.object(agent, "_save_trajectory"),
          patch.object(agent, "_cleanup_task_resources")):
        return agent.run_conversation("do the thing", conversation_history=history)


@pytest.mark.parametrize("name,args", [
    ("clarify", {"questions": [{"question": "Pick a color", "choices": ["blue", "green"]}]}),  # parked clarify
    ("terminal", {"command": "rm -rf build"}),  # parked approval card
    ("web_search", {"query": "x"}),  # boundary after the model call, read-only tool
])
def test_resume_runs_the_stored_call_not_a_new_model_call(tmp_path, name, args):
    db = _handed_off_transcript(tmp_path, name, args)
    agent = _agent(db, "s1", [name])
    agent.client.chat.completions.create.side_effect = [_response("done")]
    ran = []

    def tool(function_name, function_args, *a, **k):
        ran.append((function_name, function_args, k.get("tool_call_id")))
        return "green" if function_name == "clarify" else "ok"

    def clarify(questions, callback=None, messages=None):  # the agent runs clarify inline, with its own callback
        ran.append(("clarify", {"questions": questions}, None))
        return "green"

    with patch("model_tools.handle_function_call", side_effect=tool), \
         patch("tools.clarify_tool.clarify_tool", side_effect=clarify):
        result = _resume_through_gateway(db, agent)

    assert result["final_response"] == "done"
    assert [(n, a) for n, a, _ in ran] == [(name, args)]  # the stored call, exactly once
    assert agent.client.chat.completions.create.call_count == 1  # only the call after its result
    sent = agent.client.chat.completions.create.call_args.kwargs["messages"]
    assert [m["role"] for m in sent if m["role"] != "system"] == ["user", "assistant", "tool"]
    assert "Orphan recovery" not in json.dumps(sent)
    rows = conversation(db, "s1")
    assert [r["role"] for r in rows] == ["user", "assistant", "tool", "assistant"]
    assert rows[1]["tool_calls"][0]["id"] == "toolu_orig"  # no second assistant row with a new tool_use
    assert rows[2]["tool_call_id"] == "toolu_orig"
    assert "Orphan recovery" not in rows[2]["content"]


def test_resume_keeps_a_steer_adjacent_to_the_admission_separate(tmp_path):
    from agent.authorship import typed
    from agent.prompt_builder import steer_user_row

    db = owner_store(tmp_path)
    create_session(db, session_id="s1", source="api_server", model="test/model")
    append_message(db, "s1", "user", "do the thing", display_metadata={"authorship": typed()})
    live = steer_user_row("> Which one?\n\nThe second.", typed())
    append_message(db, "s1", **live)
    agent = _agent(db, "s1", ["web_search"])
    agent.client.chat.completions.create.side_effect = [_response("done")]
    result = _resume_through_gateway(db, agent)
    assert result["final_response"] == "done"
    sent = agent.client.chat.completions.create.call_args.kwargs["messages"]
    assert "\n\n".join(m["content"] for m in sent if m["role"] == "user") == "do the thing\n\n" + live["content"]
    assert [m["role"] for m in conversation(db, "s1")] == ["user", "user", "assistant"]


def test_resume_retains_live_steers_without_changing_the_historical_prefix():
    from agent.authorship import AGENT_MESSAGE, injected, typed, user_row
    from agent.prompt_builder import steer_user_row
    from gateway.run import _build_gateway_agent_history

    previous = steer_user_row("previous guidance", typed())
    previous["timestamp"] = 1700000000
    prefix = [previous, {"role": "assistant", "content": "Done."}]
    live = steer_user_row("> Try again?\n\nYes.", typed())
    live["timestamp"] = 1700000100
    peer = steer_user_row("peer update", injected(AGENT_MESSAGE))
    history = prefix + [user_row("new ask", typed()), live, peer]
    normal, _ = _build_gateway_agent_history(prefix, inject_timestamps=True)
    resumed, _ = _build_gateway_agent_history(history, inject_timestamps=True, keep_turn_tail=True)
    assert resumed[:len(prefix)] == normal
    for actual, original in zip(resumed[-2:], [live, peer], strict=True):
        assert actual["content"] == original["content"]
        assert actual["display_metadata"] == original["display_metadata"]
        assert actual["display_kind"] == "steer"


def test_a_normal_turn_still_cleans_a_crash_orphan(tmp_path):
    """Not a resume: the dangling tail of a crashed turn is still answered as an orphan (unchanged)."""
    from gateway.run import _build_gateway_agent_history
    db = _handed_off_transcript(tmp_path, "terminal", {"command": "ls"})
    store = SimpleNamespace(_db_for_session_id=lambda sid: db, _persistence_for_session_id=lambda sid: db, _follow_reroutes=lambda sid: sid)
    loaded = SessionTranscriptMixin.load_transcript(store, "s1")
    assert [m["role"] for m in loaded] == ["user"]  # the load's alternation repair drops the dangling call
    rows = conversation(db, "s1")
    assert [m["role"] for m in _build_gateway_agent_history(rows)[0]] == ["user", "assistant", "tool"]
    assert "Orphan recovery" in _build_gateway_agent_history(rows)[0][-1]["content"]
