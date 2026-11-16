"""Server-side tool calls a provider ran inside its request (web search) become tool cards and stored
display records, and are never run or replayed by Hermes."""

import json
from types import SimpleNamespace
from unittest.mock import MagicMock, patch

from agent.server_tool_events import SERVER_TOOLS, display_rows

RESULT = json.dumps({"success": True, "data": {"web": [{"title": "Release notes", "url": "https://example.com/r"}]}})


def _chunk(content=None, finish_reason=None, events=None):
    delta = SimpleNamespace(content=content, tool_calls=None, reasoning_content=None, reasoning=None)
    if events is not None:
        delta.server_tool_events = events
    return SimpleNamespace(choices=[SimpleNamespace(index=0, delta=delta, finish_reason=finish_reason)],
                           model="test-model", usage=None)


def _agent():
    from run_agent import AIAgent
    agent = AIAgent(api_key="test-key", base_url="https://openrouter.ai/api/v1", model="test/model",
                    quiet_mode=True, skip_context_files=True, skip_memory=True)
    agent.api_mode = "chat_completions"
    agent._interrupt_requested = False
    return agent


@patch("run_agent.AIAgent._create_request_openai_client")
@patch("run_agent.AIAgent._close_request_openai_client")
def test_streamed_server_search_is_a_card_and_a_stored_record_not_a_tool_call(_mock_close, mock_create):
    chunks = [
        _chunk(events=[{"phase": "start", "id": "srvtoolu_1", "name": "web_search", "args": {"query": "hermes release"}}]),
        _chunk(events=[{"phase": "complete", "id": "srvtoolu_1", "name": "web_search", "result": RESULT, "is_error": False}]),
        _chunk(content="It is v1.2.", finish_reason="stop"),
    ]
    client = MagicMock()
    client.chat.completions.create.return_value = iter(chunks)
    mock_create.return_value = client
    agent = _agent()
    agent.stream_delta_callback = lambda text: None
    started, completed, progress = [], [], []
    agent.tool_start_callback = lambda *a: started.append(a)
    agent.tool_complete_callback = lambda *a: completed.append(a)
    agent.tool_progress_callback = lambda event, *a, **kw: progress.append(event)

    response = agent._interruptible_streaming_api_call({})

    msg = response.choices[0].message
    assert msg.content == "It is v1.2."
    assert not msg.tool_calls
    assert response.choices[0].finish_reason == "stop"
    assert started == [("srvtoolu_1", "web_search", {"query": "hermes release"})]
    assert completed == [("srvtoolu_1", "web_search", {"query": "hermes release"}, RESULT)]
    assert progress == ["tool.started", "tool.completed"]
    stored = agent._build_assistant_message(msg, "stop")
    assert stored["display_metadata"][SERVER_TOOLS] == [
        {"id": "srvtoolu_1", "name": "web_search", "args": {"query": "hermes release"}, "result": RESULT, "is_error": False}]
    assert "tool_calls" not in stored or not stored["tool_calls"]
    # The records belong to that one reply.
    assert SERVER_TOOLS not in (agent._build_assistant_message(msg, "stop").get("display_metadata") or {})


def test_display_metadata_never_reaches_the_wire():
    from agent.message_metadata import PERSISTENCE_ONLY_MESSAGE_FIELDS
    assert "display_metadata" in PERSISTENCE_ONLY_MESSAGE_FIELDS


def test_transcript_shows_each_search_as_a_web_search_card_before_the_reply():
    from tui_gateway import server
    history = [
        {"role": "user", "content": "What is new?"},
        {"role": "assistant", "content": "It is v1.2.", "timestamp": 10.0, "display_metadata": {SERVER_TOOLS: [
            {"id": "srvtoolu_1", "name": "web_search", "args": {"query": "hermes release"}, "result": RESULT,
             "is_error": False}]}},
    ]
    shown = server._history_to_messages(history)
    assert [m["role"] for m in shown] == ["user", "tool", "assistant"]
    card = shown[1]
    assert card["name"] == "web_search" and card["tool_call_id"] == "srvtoolu_1"
    assert card["args"] == {"query": "hermes release"} and card["content"] == RESULT
    assert shown[2]["text"] == "It is v1.2."


def test_a_search_answered_in_a_later_reply_shows_once_with_its_result():
    first = {"role": "assistant", "content": "", "tool_calls": [{"id": "call_1", "type": "function",
             "function": {"name": "terminal", "arguments": "{}"}}],
             "display_metadata": {SERVER_TOOLS: [{"id": "srvtoolu_2", "name": "web_search", "args": {"query": "q"}}]}}
    later = {"role": "assistant", "content": "Done.",
             "display_metadata": {SERVER_TOOLS: [{"id": "srvtoolu_2", "name": "web_search", "result": RESULT,
                                                  "is_error": False}]}}
    rows = display_rows([first, {"role": "tool", "tool_call_id": "call_1", "content": "ok"}, later])
    assert list(rows) == [0]
    assert rows[0][0]["content"] == RESULT and rows[0][0]["args"] == {"query": "q"}


@patch("run_agent.AIAgent._create_request_openai_client")
@patch("run_agent.AIAgent._close_request_openai_client")
def test_a_turn_with_a_server_search_runs_no_tool_and_asks_no_approval(_mock_close, mock_create):
    """The search ran on the provider's side and only read the web: nothing reaches Hermes' tool executor, so
    neither the approval guard nor the smart approval reviewer sees it."""
    chunks = [
        _chunk(events=[{"phase": "start", "id": "srvtoolu_1", "name": "web_search", "args": {"query": "q"}}]),
        _chunk(events=[{"phase": "complete", "id": "srvtoolu_1", "name": "web_search", "result": RESULT}]),
        _chunk(content="Answer.", finish_reason="stop"),
    ]
    client = MagicMock()
    client.chat.completions.create.side_effect = lambda *a, **kw: iter(chunks)
    mock_create.return_value = client
    agent = _agent()
    agent.client = client
    agent.stream_delta_callback = lambda text: None
    refuse = MagicMock(side_effect=AssertionError("no tool may run"))
    with (
        patch("agent.tool_executor.execute_tool_calls_concurrent", refuse),
        patch("agent.tool_executor.execute_tool_calls_sequential", refuse),
        patch("tools.approval.check_all_command_guards", refuse),
        patch.object(agent, "_persist_session"),
        patch.object(agent, "_save_trajectory"),
        patch.object(agent, "_cleanup_task_resources"),
    ):
        result = agent.run_conversation("what is new?")
    assert result["final_response"] == "Answer."
    refuse.assert_not_called()
    stored = [m for m in result["messages"] if m.get("role") == "assistant"]
    assert stored[-1]["display_metadata"][SERVER_TOOLS][0]["id"] == "srvtoolu_1"
    assert not any(m.get("role") == "tool" for m in result["messages"])


def test_a_search_deferred_past_a_client_tool_call_and_never_answered_closes_as_not_run():
    """Seen live: a search started next to a client tool call got no result; the next reply searched again."""
    from agent.server_tool_events import NOT_RUN, ServerToolEvents
    agent = SimpleNamespace(tool_progress_callback=None, tool_start_callback=None, completed=[])
    agent.tool_complete_callback = lambda *a: agent.completed.append(a)
    first = ServerToolEvents(agent)
    first.feed(SimpleNamespace(server_tool_events=[{"phase": "start", "id": "srvtoolu_a", "name": "web_search",
                                                    "args": {"query": "q"}}]))
    assert first.take(client_tool_calls=True) == [{"id": "srvtoolu_a", "name": "web_search", "args": {"query": "q"}}]
    assert agent.completed == []
    second = ServerToolEvents(agent)
    second.feed(SimpleNamespace(server_tool_events=[
        {"phase": "start", "id": "srvtoolu_b", "name": "web_search", "args": {"query": "q"}},
        {"phase": "complete", "id": "srvtoolu_b", "name": "web_search", "result": RESULT}]))
    records = second.take()
    assert agent.completed == [("srvtoolu_b", "web_search", {"query": "q"}, RESULT),
                               ("srvtoolu_a", "web_search", {"query": "q"}, NOT_RUN)]
    assert {r["id"]: r["result"] for r in records} == {"srvtoolu_b": RESULT, "srvtoolu_a": NOT_RUN}
    assert agent._server_tool_pending == {}
    # The transcript shows the first search once, where it started, as not run.
    rows = display_rows([{"role": "assistant", "content": "", "display_metadata": {SERVER_TOOLS: first.records and
                          [{"id": "srvtoolu_a", "name": "web_search", "args": {"query": "q"}}]}},
                         {"role": "assistant", "content": "Done.", "display_metadata": {SERVER_TOOLS: records}}])
    assert [(i, [r["tool_call_id"] for r in v]) for i, v in rows.items()] == [(0, ["srvtoolu_a"]), (1, ["srvtoolu_b"])]
    assert rows[0][0]["content"] == NOT_RUN
