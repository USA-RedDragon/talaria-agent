"""A compaction that meets a zero-downtime restart is neither lost nor done twice.

A restart hands every running turn to the next gateway: ``gateway.restart_turn_handoff_boundary`` asks the
turn to stop at its next step boundary and the next gateway resumes it from the stored transcript
(``agent.turn_boundary_handoff``); ``gateway.restart_turn_handoff`` stops it the way Stop does and the next
gateway queues a continuation turn (``gateway.turn_handoff``). Here the turn compacts at its start (the
chat is over its trigger) and the restart arrives while the summary call is in flight, or just after the
compaction committed. Then a fresh agent on the same store (the next gateway) takes the turn over.

Afterwards the chat must hold exactly one compaction (one active summary row, the summarizer's work not
repeated), keep its one id, and keep the user's message of the interrupted turn exactly once.
Real AIAgent and real sqlite store; the model and the summarizer are mocked at their client boundary.
Synthetic data only.
"""

from __future__ import annotations

import json
from types import SimpleNamespace
from unittest.mock import MagicMock, patch

import pytest

from agent import turn_boundary_handoff as boundary
from agent.context_compressor import COMPRESSED_SUMMARY_METADATA_KEY
from gateway import turn_handoff
from tests.agent import test_seamless_compaction as sc
from tests.fixtures.legacy_seed import append_message, create_session, owner_store
from tests.fixtures.storage_holder import raw_holder
from tests.fixtures.storage_read import conversation, transcript_rows

SID = sc.SID
ASK = "Now diff the CSV output against the golden files."


@pytest.fixture(autouse=True)
def _quiet(monkeypatch, tmp_path):
    monkeypatch.setattr("agent.title_generator.maybe_auto_title", lambda *a, **k: None)
    monkeypatch.setattr(sc.dl, "archive_dir", lambda *a, **k: tmp_path / "ledger-archive")


@pytest.fixture
def window():
    with patch("agent.context_compressor.get_model_context_length", return_value=200_000), \
         patch("agent.model_metadata.get_model_context_length", return_value=200_000):
        yield


@pytest.fixture
def db(tmp_path):
    database = owner_store(tmp_path)
    create_session(database, SID, "cli", model="test/model")
    for m in sc._long_task():
        append_message(database, SID, m["role"], m.get("content"), tool_calls=m.get("tool_calls"),
                       tool_call_id=m.get("tool_call_id"),
                       display_metadata={"authorship": {"by": "user"}} if m["role"] == "user" else None)
    yield database
    database.close()


def _tool_defs():
    return [{"type": "function", "function": {"name": "web_search", "description": "search",
                                              "parameters": {"type": "object", "properties": {}}}}]


def _gateway_agent(db):
    """The agent one gateway builds for the chat's turn (``sc._agent`` with one tool registered)."""
    import os
    from run_agent import AIAgent

    with patch.dict(os.environ, {"OPENROUTER_API_KEY": "test-key"}), \
         patch("hermes_cli.config.load_config_readonly", return_value=json.loads(json.dumps(sc.CONFIG))), \
         patch("model_tools.get_tool_definitions", return_value=_tool_defs()), \
         patch("model_tools.check_toolset_requirements", return_value={}), \
         patch("agent.process_bootstrap.OpenAI"):
        agent = AIAgent(api_key="test-key", base_url="https://openrouter.ai/api/v1", model="test/model",
                        quiet_mode=True, persistence=db, session_id=SID, skip_context_files=True, skip_memory=True)
    agent.compression_in_place = True
    agent.client = MagicMock()
    agent.save_trajectories = False
    return agent


def _response(content="", tool_calls=None, prompt_tokens=10):
    """A model reply; ``prompt_tokens`` is the real usage the next step's compaction trigger reads."""
    msg = SimpleNamespace(content=content, tool_calls=tool_calls)
    return SimpleNamespace(choices=[SimpleNamespace(message=msg, finish_reason="tool_calls" if tool_calls else "stop")],
                           model="test/model", usage=SimpleNamespace(prompt_tokens=prompt_tokens, completion_tokens=5,
                                                                     total_tokens=prompt_tokens + 5))


OVER = 150_000  # real usage past the 200K window's trigger: the next step compacts first


def _call():
    return SimpleNamespace(id="c1", type="function", function=SimpleNamespace(name="web_search", arguments="{}"))


def _run(agent, text, history, **kwargs):
    with patch.object(agent, "_persist_session"), patch.object(agent, "_save_trajectory"), \
         patch.object(agent, "_cleanup_task_resources"), \
         patch("model_tools.handle_function_call", return_value="search result"):
        return agent.run_conversation(text, conversation_history=history, **kwargs)


def _summaries(db):
    return [r for r in transcript_rows(db, SID) if r.get(COMPRESSED_SUMMARY_METADATA_KEY) and r.get("active", 1)]


def _assert_consistent(db, summarizer, *agents):
    for agent in agents:
        assert agent.session_id == SID
    with raw_holder(db)._read_ctx() as conn:
        assert [r[0] for r in conn.execute("SELECT id FROM sessions")] == [SID]
    assert db.lineage.tip(SID) == SID
    assert summarizer.call_count == 1, f"the summary ran {summarizer.call_count} times"
    assert len(_summaries(db)) == 1, [str(r.get("content"))[:60] for r in _summaries(db)]
    replay = conversation(db, SID)
    asks = [m for m in replay if m.get("role") == "user" and ASK in json.dumps(m.get("content"))]
    assert len(asks) == 1, f"the interrupted turn's message is stored {len(asks)} times"


def _summarizer(on_call=None):
    def _summary(**kwargs):
        if on_call is not None:
            on_call()
        return sc._summary_response()
    return patch("agent.context_compressor.call_llm", side_effect=_summary)


# --------------------------------------------------------------------------- boundary handoff


@pytest.mark.parametrize("mark_first,trigger", [(True, "tool"), (False, "tool"), (True, "413"), (True, "tier")])
def test_carried_child_restarts_uncommitted_summary(db, window, monkeypatch, mark_first, trigger):
    import threading
    from concurrent.futures import ThreadPoolExecutor

    from agent import conversation_compression as cc
    from tools.delegate_tool_handoff import RESUME_MESSAGE, _child_state, _ResumedUnit

    first = _gateway_agent(db)
    first.platform = "subagent"
    if trigger == "tool":
        response = _response("Searching now.", [_call()], prompt_tokens=OVER)
    elif trigger == "413":
        response = Exception("Request entity too large")
        response.status_code = 413
    else:
        response = Exception("Extra usage is required for long context requests.")
        response.status_code = 429
    first.client.chat.completions.create.side_effect = [response]
    started, release = threading.Event(), threading.Event()
    workers = []
    pool = cc._get_compress_timeout_executor()
    submit = pool.submit

    def capture(*args, **kwargs):
        worker = submit(*args, **kwargs)
        workers.append(worker)
        return worker

    monkeypatch.setattr(pool, "submit", capture)

    def slow():
        started.set()
        assert release.wait(30)

    def stored():
        return json.dumps(transcript_rows(db, SID)).encode()

    with ThreadPoolExecutor(1) as turns, _summarizer(slow) as old:
        turn = turns.submit(_run, first, ASK, conversation(db, SID))
        try:
            assert started.wait(10)
            before = stored()
            if mark_first:
                boundary.mark_restarting_child(first)
            boundary.request(first, tool_round=False)
            if not mark_first:
                boundary.mark_restarting_child(first)
            assert turn.result(timeout=2)["handed_off"]
            assert not workers[0].done()
            assert not db.coordination.get_compression_lock_holder(session_id=SID)
            if trigger == "tool":
                assert stored() == before
            else:
                rows = transcript_rows(db, SID)
                assert json.dumps(rows[:-1]).encode() == before
                assert rows[-1]["role"] == "user" and rows[-1]["content"] == ASK
            second = _gateway_agent(db)
            second.platform = "subagent"
            second.client.chat.completions.create.side_effect = [_response("Done.")]
            state = json.loads(json.dumps(_child_state(first)))
            history = conversation(db, SID)
            unit = _ResumedUnit({"handoff": {}, "kept": {}, "delegation_id": "test"})
            unit._carry_progress(second, state, history)
            with _summarizer() as fresh:
                final = _run(second, RESUME_MESSAGE, history)
            assert "compaction_tokens" not in _child_state(second)
            assert final["final_response"] == "Done."
            _assert_consistent(db, fresh, first, second)
            committed = stored()
            rollback = MagicMock(wraps=cc._rollback_durable_cooldown)
            monkeypatch.setattr(cc, "_rollback_durable_cooldown", rollback)
        finally:
            release.set()
            for worker in workers:
                worker.result(timeout=5)
        assert stored() == committed
        rollback.assert_not_called()
        old.assert_called_once()
        assert first.client.chat.completions.create.call_count == second.client.chat.completions.create.call_count == 1


def test_carried_child_joins_an_admitted_commit(db, window, monkeypatch):
    import threading

    from agent import conversation_compression as cc
    from tools.delegate_tool_handoff import _child_state

    child = _gateway_agent(db)
    child.platform = "subagent"
    child.client.chat.completions.create.side_effect = [_response("Searching now.", [_call()], prompt_tokens=OVER)]
    joining = threading.Event()
    begin = cc.CompressionCommitFence.begin_commit
    wait = cc._await_in_flight_commit

    def admit(fence, *args, **kwargs):
        assert begin(fence, *args, **kwargs)
        boundary.mark_restarting_child(child)
        boundary.request(child, tool_round=False)
        assert joining.wait(3)
        return True

    def join(*args, **kwargs):
        joining.set()
        return wait(*args, **kwargs)

    monkeypatch.setattr(cc.CompressionCommitFence, "begin_commit", admit)
    monkeypatch.setattr(cc, "_await_in_flight_commit", join)
    with _summarizer() as summary:
        result = _run(child, ASK, conversation(db, SID))
    assert joining.is_set() and result["handed_off"]
    assert "compaction_tokens" not in _child_state(child)
    _assert_consistent(db, summary, child)


@pytest.mark.parametrize("when", ["summary-in-flight", "after-commit"])
def test_boundary_handoff_around_a_compaction_resumes_on_the_compacted_chat(db, window, when):
    """``restart_turn_handoff_boundary``: the restart asks while the summary is being written, or while the
    first model call after the committed compaction streams. The turn hands off at its next boundary and
    the next gateway's agent resumes it on the compacted transcript, with no second compaction."""
    first = _gateway_agent(db)
    model_calls = []

    def model(**kwargs):
        # Call 1 reports real usage over the trigger; the step after its tool round compacts, then call 2.
        model_calls.append(kwargs["messages"])
        if when == "after-commit" and len(model_calls) == 2:
            boundary.request(first)
        return _response("Searching now.", [_call()], prompt_tokens=OVER)

    first.client.chat.completions.create.side_effect = model
    with _summarizer(on_call=(lambda: boundary.request(first)) if when == "summary-in-flight" else None) as summ:
        result = _run(first, ASK, conversation(db, SID))
        assert result.get("handed_off") is True, result.get("turn_exit_reason")
        assert len(_summaries(db)) == 1, "the compaction the old gateway finished must be committed"

        second = _gateway_agent(db)
        second.client.chat.completions.create.side_effect = [_response("Diffed; all match.")]
        history = conversation(db, SID)
        text = boundary.adopt_turn(history, second)
        assert text is not None and ASK in json.dumps(text)
        final = _run(second, text, history)

    assert final["final_response"] == "Diffed; all match.", final.get("turn_exit_reason")
    _assert_consistent(db, summ, first, second)
    sent = json.dumps(second.client.chat.completions.create.call_args.kwargs["messages"])
    assert sent.count("[CONTEXT COMPACTION") == 1 and sent.count(ASK) == 1


# --------------------------------------------------------------------------- stop-and-continue handoff


@pytest.mark.parametrize("when", ["summary-in-flight", "after-commit"])
def test_stop_handoff_around_a_compaction_continues_on_the_compacted_chat(db, window, when):
    """``restart_turn_handoff``: the restart stops the turn the way Stop does (an interrupt) and the next
    gateway queues one continuation turn. A summary in flight is interrupt-protected and commits once."""
    first = _gateway_agent(db)

    def stop():
        first.interrupt("Gateway restarting")

    calls = []

    def model(**kwargs):
        calls.append(1)
        if when == "after-commit" and len(calls) == 2:
            stop()
        return _response("Searching now.", [_call()], prompt_tokens=OVER)

    first.client.chat.completions.create.side_effect = model
    with _summarizer(on_call=stop if when == "summary-in-flight" else None) as summ:
        _run(first, ASK, conversation(db, SID))
        assert len(_summaries(db)) == 1, "the compaction the old gateway finished must be committed"

        second = _gateway_agent(db)
        second.client.chat.completions.create.side_effect = [_response("Continuing the diff.")]
        final = _run(second, turn_handoff.CONTINUATION_TEXT, conversation(db, SID))

    assert final["final_response"] == "Continuing the diff.", final.get("turn_exit_reason")
    _assert_consistent(db, summ, first, second)
    sent = json.dumps(second.client.chat.completions.create.call_args.kwargs["messages"])
    assert sent.count("[CONTEXT COMPACTION") == 1 and sent.count(ASK) == 1


@pytest.mark.parametrize("compact", [False, True])
@pytest.mark.parametrize("steer", [False, True])
def test_gateway_reclaims_original_input_after_acknowledging_quote(db, window, compact, steer):
    from agent import decision_ledger
    from agent.authorship import typed
    from agent.conversation_compression_scaffolding import user_authored_parts
    from gateway.run import _build_gateway_agent_history
    from persistence.conversation.messages import ConversationRequest

    quote = "> Reject a damaged icon?\n\nThat's probably most appropriate.\n\n> Keep the log?\n\nYes."
    admission = ASK if steer else quote
    acknowledgement = "I recorded the decision to reject damaged icons."
    first = _gateway_agent(db)
    calls = []

    def model(**kwargs):
        calls.append(kwargs["messages"])
        if steer and len(calls) == 1:
            first.steer(quote, authorship=typed())
            return _response("Checking the inputs.", [_call()], prompt_tokens=OVER if compact else 10)
        if not steer and compact and len(calls) == 1:
            return _response("Checking the inputs.", [_call()], prompt_tokens=OVER)
        boundary.request(first)
        call = _call()
        call.id = "record"
        return _response(acknowledgement, [call])

    first.client.chat.completions.create.side_effect = model
    with _summarizer():
        result = _run(first, admission, conversation(db, SID), user_authorship=typed())
        assert result.get("handed_off")
        assert len(_summaries(db)) == int(compact)
        assert any(quote in m["content"] for m in calls[-1] if m["role"] == "user")
        stored = conversation(db, SID, ConversationRequest(repair_alternation=True, keep_turn_tail=True))
        assert any(quote in user_authored_parts(m) for m in stored)
        history, _ = _build_gateway_agent_history(stored, keep_turn_tail=True, inject_timestamps=True)
        second = _gateway_agent(db)
        boundary.adopt_turn(history, second)
        second.client.chat.completions.create.side_effect = [_response("Checked.")]
        final = _run(second, admission, history, user_authorship=typed())

    assert final["final_response"] == "Checked."
    sent = second.client.chat.completions.create.call_args.kwargs["messages"]
    assert any(m.get("content") == acknowledgement for m in sent)
    assert sum(m["content"].count(quote) for m in sent if m["role"] == "user") == 1
    rows = final["messages"]
    assert sum(quote in user_authored_parts(m) for m in rows) == 1
    if steer:
        ledger = decision_ledger.capture(decision_ledger.Ledger(), rows, 0, len(rows))
        assert [entry.text for entry in ledger.entries if entry.kind == "USER" and quote in entry.text] == [quote]
        assert sum(m["content"].count(admission) for m in sent if m["role"] == "user") == 1


def test_positive_control_a_second_compaction_on_the_next_gateway_is_caught(db, window):
    """The checks can go red: if the next gateway compacted the handed-off chat again, they fail."""
    first = _gateway_agent(db)
    first.client.chat.completions.create.side_effect = [_response("Searching now.", [_call()], prompt_tokens=OVER)] * 2
    with _summarizer(on_call=lambda: boundary.request(first)) as summ:
        _run(first, ASK, conversation(db, SID))
        second = _gateway_agent(db)
        second._compress_context(conversation(db, SID), None, approx_tokens=OVER, task_id="t")
    with pytest.raises(AssertionError):
        _assert_consistent(db, summ, first, second)
