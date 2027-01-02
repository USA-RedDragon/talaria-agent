"""gateway.restart_turn_handoff_boundary, agent side: a turn asked to hand off stops at its next step boundary
(nothing cut, nothing written that is not a finished step) and the next gateway's agent resumes it from the
durable transcript: no second user row, no synthetic text, no repeated model call or tool run."""
import json
import tempfile
import threading
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import MagicMock, patch

import pytest

from agent import turn_boundary_handoff as boundary
from gateway.session_context import scoped_current_session_id
from run_agent import AIAgent
from tests.fixtures.storage_read import conversation
from tests.fixtures.legacy_seed import create_session, owner_store


@pytest.fixture(autouse=True)
def _isolate_agent(monkeypatch):
    monkeypatch.setattr("agent.title_generator.maybe_auto_title", lambda *args, **kwargs: None)
    with scoped_current_session_id():
        yield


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


def _carry_child(agent):
    agent._delegate_restart_handoff = True
    boundary.request(agent, tool_round=False)


def _carry_blocked_digests(root):
    import time

    from agent import turn_context
    from tests.fixtures.storage_seed import seed_messages

    db = _db(root)
    seed_messages(db, "s1", *[
        {"role": role, "content": f"{i} {role}"} for i in range(10) for role in ("user", "assistant")
    ])
    agent = _agent(db, "s1")
    agent.platform = "subagent"
    agent.compression_enabled = agent.compression_in_place = agent._compression_feasibility_checked = True
    compressor = agent.context_compressor
    compressor.bind_session_state(db, "s1", persistence=db)

    def carry():
        print("digests ready", flush=True)
        _carry_child(agent)

    both_started = threading.Barrier(2, action=carry, timeout=5)

    def blocked(*args, **kwargs):
        both_started.wait()
        threading.Event().wait(60)
        raise AssertionError("predecessor waited for a digest")

    def summarize(*args, **kwargs):
        return compressor._digest_summary_parts(["a", "b"], ["1", "2"], 2000, False, time.monotonic())

    with (patch.object(turn_context, "_preflight_request_tokens", return_value=10_000_000),
          patch.object(turn_context, "_should_run_preflight_estimate", return_value=True),
          patch.object(compressor, "should_defer_preflight_to_real_usage", return_value=False),
          patch.object(compressor, "compress", summarize), patch.object(compressor, "_call_summary_llm", blocked)):
        result = _run(agent, "search something", _rows(root))
    assert result["handed_off"] and not result["failed"]
    assert agent._handoff_compaction_tokens == 10_000_000
    agent.client.chat.completions.create.assert_not_called()
    print("handed off", flush=True)


def test_carried_child_process_exits_with_blocked_digests(tmp_path):
    import subprocess
    import sys

    script = ("from pathlib import Path; import sys; "
              "from tests.agent.test_turn_boundary_handoff import _carry_blocked_digests; "
              "_carry_blocked_digests(Path(sys.argv[1]))")
    ready = threading.Event()
    output = []

    def read(stream):
        for line in stream:
            output.append(line)
            if b"digests ready" in line:
                ready.set()
        ready.set()

    with subprocess.Popen([sys.executable, "-c", script, str(tmp_path)], stdout=subprocess.PIPE,
                          stderr=subprocess.STDOUT) as child:
        reader = threading.Thread(target=read, args=(child.stdout,), daemon=True)
        reader.start()
        try:
            assert ready.wait(60), "child did not reach the digest barrier"
            child.wait(timeout=12)
        except subprocess.TimeoutExpired:
            pytest.fail(f"process stuck after boundary: {b'handed off' in b''.join(output)}")
        finally:
            child.kill()
            reader.join(timeout=5)
    log = b''.join(output)
    assert child.returncode == 0 and b"digests ready" in log and b"handed off" in log, log
    rows = _rows(tmp_path)
    assert len(rows) == 21 and rows[-1]["content"] == "search something"


def test_child_ttfb_on_last_attempt_replays_on_successor(tmp_path, monkeypatch):
    agent = _agent(_db(tmp_path), "s1")
    agent._api_max_retries = 1
    agent._auto_recovery_cycles = 0
    agent.api_mode, agent.platform, agent.model = "codex_responses", "subagent", "gpt-6.3-astra"
    monkeypatch.setenv("HERMES_CODEX_TTFB_TIMEOUT_SECONDS", "0.4")
    monkeypatch.setattr(agent, "_create_request_openai_client", lambda **kw: MagicMock())
    release = threading.Event()
    kills = []

    def stall(*args, **kwargs):
        release.wait(5)
        raise TimeoutError("no first event")

    def abort(client, *, reason):
        # The watchdog wins the race with the restart poll on the final attempt.
        kills.append(reason)
        _carry_child(agent)
        release.set()

    monkeypatch.setattr(agent, "_run_codex_stream", stall)
    monkeypatch.setattr(agent, "_abort_request_openai_client", abort)
    result = _run(agent, "search something")
    assert kills == ["codex_ttfb_kill"]
    assert result.get("handed_off") and not result.get("failed"), result
    from tools import async_delegation as ad
    from tools.delegate_tool_child_run import _build_result_entry, _SchemaOutcome
    entry = _build_result_entry(agent, result, 0, 1.0, _SchemaOutcome(None, None, [], 0))
    assert (entry["status"], entry["exit_reason"]) == ("interrupted", "handed_off")
    record = {"delegation_id": "deleg_stall", "task_indexes": [0], "_handoff_boundary": True}
    with patch.object(ad, "_persist_handoff", return_value=True) as persist:
        assert ad._hand_off_unit(record, {"results": [entry]})
    persist.assert_called_once_with("deleg_stall", [], [0], {})  # resume, not a kept failure
    assert [r["role"] for r in _rows(tmp_path)] == ["user"]
    resumed, final, _ = _resume(tmp_path)
    assert final["final_response"] == "done"
    assert resumed.client.chat.completions.create.call_count == 1
    _assert_one_clean_turn(_rows(tmp_path))


def test_child_in_flight_aborts_only_its_request_before_ttfb(tmp_path, monkeypatch):
    agent = _agent(_db(tmp_path), "s1")
    agent.api_mode = "codex_responses"
    agent.model = "gpt-6.3-astra"
    agent.platform = "subagent"
    agent._api_max_retries = 1
    agent._auto_recovery_cycles = 0
    shared = agent.client
    request = MagicMock()
    aborted = threading.Event()
    monkeypatch.setattr(agent, "_create_request_openai_client", lambda **kw: request)

    def stall(*args, **kwargs):
        _carry_child(agent)
        aborted.wait(3)
        raise TimeoutError("no first event")

    def abort(client, *, reason):
        assert client is request
        aborted.set()

    monkeypatch.setattr(agent, "_run_codex_stream", stall)
    monkeypatch.setattr(agent, "_abort_request_openai_client", abort)
    result = _run(agent, "search something")
    assert aborted.is_set() and result.get("handed_off"), result
    assert agent.client is shared and not shared.close.called
    assert agent._active_codex_stream_request_token is None
    assert [r["role"] for r in _rows(tmp_path)] == ["user"]
    assert _resume(tmp_path)[1]["final_response"] == "done"


@pytest.mark.parametrize("streaming", [False, True])
def test_child_inline_request_cancelled_during_carry(tmp_path, monkeypatch, streaming):
    agent = _agent(_db(tmp_path), "s1")
    agent.platform = "subagent"
    agent._api_max_retries = 1
    agent._auto_recovery_cycles = 0
    request = MagicMock()
    aborted = threading.Event()
    monkeypatch.setattr(agent, "_create_request_openai_client", lambda **kw: request)
    monkeypatch.setattr(agent, "_abort_request_openai_client", lambda client, **kw: aborted.set())
    monkeypatch.setattr(agent, "_has_stream_consumers", lambda: streaming)

    def model(**kwargs):
        _carry_child(agent)
        aborted.wait(2)
        raise TimeoutError("no first event")

    request.chat.completions.create.side_effect = model
    result = _run(agent, "search something")
    assert aborted.is_set() and result.get("handed_off"), result
    assert request.chat.completions.create.call_count == 1


def test_carried_child_stops_consuming_reasoning_on_the_next_chunk(tmp_path, monkeypatch):
    agent = _agent(_db(tmp_path), "s1")
    agent.platform = "subagent"
    request = MagicMock()
    monkeypatch.setattr(agent, "_create_request_openai_client", lambda **kw: request)
    monkeypatch.setattr(agent, "_has_stream_consumers", lambda: True)
    seen = []
    monkeypatch.setattr(agent, "_fire_reasoning_delta", seen.append)

    def chunks(**kwargs):
        assert kwargs["stream"]
        for n in range(5):
            if n == 1:
                _carry_child(agent)
            delta = SimpleNamespace(reasoning_content=str(n), content=None, tool_calls=None)
            yield SimpleNamespace(choices=[SimpleNamespace(delta=delta, finish_reason=None)], model="test/model")
        raise TimeoutError("provider did not finish")

    request.chat.completions.create.side_effect = chunks
    result = _run(agent, "search something")
    assert seen == ["0"]  # no more callback/redaction work on the abandoned request
    assert result.get("handed_off"), result
    assert request.chat.completions.create.call_count == 1
    assert [r["role"] for r in _rows(tmp_path)] == ["user"]


def test_child_permanent_failure_during_carry_still_fails(tmp_path):
    agent = _agent(_db(tmp_path), "s1")

    def model(**kwargs):
        _carry_child(agent)
        exc = ValueError("invalid_request_error: unsupported parameter 'invalid_option'")
        exc.status_code = 400
        raise exc

    agent.client.chat.completions.create.side_effect = model
    result = _run(agent, "search something")
    assert result.get("failed") and not result.get("handed_off"), result
    assert "invalid_option" in result["error"]
    assert agent.client.chat.completions.create.call_count == 1


def test_carry_during_backoff_hands_off_before_another_attempt(tmp_path, monkeypatch):
    agent = _agent(_db(tmp_path), "s1")
    agent.client.chat.completions.create.side_effect = TimeoutError("timed out")
    waits = []

    def backoff(*args, **kwargs):
        _carry_child(agent)
        return 1

    monkeypatch.setattr("agent.turn_api_error.compute_error_backoff", backoff)
    from agent import turn_recovery
    clock = MagicMock(wraps=turn_recovery.time)
    clock.sleep.side_effect = waits.append
    clock.time.side_effect = iter([0, 0.1, 1.1])
    monkeypatch.setattr(turn_recovery, "time", clock)
    result = _run(agent, "search something")
    assert not waits and result.get("handed_off"), result
    assert agent.client.chat.completions.create.call_count == 1


def test_gateway_release_alone_does_not_disable_retries(tmp_path, monkeypatch):
    monkeypatch.setattr("gateway.turn_carry._released", True)
    agent = _agent(_db(tmp_path), "s1")
    agent.client.chat.completions.create.side_effect = [TimeoutError("timeout"), _response("done")]
    result = _run(agent, "search something")
    assert result["final_response"] == "done"
    assert agent.client.chat.completions.create.call_count == 2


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


def test_only_steers_after_compaction_do_not_replace_a_prior_turn(caplog):
    from agent.authorship import AGENT_MESSAGE, injected, typed, user_row
    from agent.prompt_builder import steer_user_row
    from agent.turn_context import _stage_turn_user_message

    earlier = user_row("earlier turn", typed())
    summary = {"role": "assistant", "content": "summary", "_compressed_summary": True}
    steer = steer_user_row("> Keep the file?\n\nYes.", typed())
    notice = steer_user_row("reported by a peer", injected(AGENT_MESSAGE))
    history = [earlier, summary, steer, notice]
    agent = SimpleNamespace()
    expected = steer["content"]
    with caplog.at_level("INFO", logger=boundary.__name__):
        assert boundary.adopt_turn(history, agent) == expected
    assert caplog.messages == ["Restaged handed-off turn with 2 preserved mid-turn steer(s)"]
    assert history == [earlier, summary]
    assert agent._resume_turn_rows == [notice]
    staged, _ = _stage_turn_user_message(agent, "admission", None, None, None, "notice", {})
    assert staged["content"] == expected
    assert staged["display_kind"] == "steer"
    assert staged["display_metadata"]["authorship"]["by"] == "user"


def test_pending_tool_calls_names_only_unanswered_calls():
    rows = [{"role": "user", "content": "x"},
            {"role": "assistant", "content": "", "tool_calls": [{"id": "a", "function": {"name": "t", "arguments": "{}"}},
                                                                {"id": "b", "function": {"name": "t", "arguments": "{}"}}]},
            {"role": "tool", "tool_call_id": "a", "content": "ok"}]
    row, calls = boundary.pending_tool_calls(rows)
    assert row is rows[1] and [c["id"] for c in calls] == ["b"]
    rows.append({"role": "tool", "tool_call_id": "b", "content": "ok"})
    assert boundary.pending_tool_calls(rows) == (None, [])
