"""Delegation receipts are late model input, not user messages or tool output."""

from copy import deepcopy
import sys
from types import ModuleType, SimpleNamespace
from unittest.mock import MagicMock, patch

import pytest

from run_agent import AIAgent
from tests.agent.test_run_agent import _mock_response

REMINDER = "[Hermes delegation inbox] Acknowledge receipt dr-test once reviewed."
TOOL = {"type": "function", "function": {
    "name": "web_search", "description": "a fixture tool",
    "parameters": {"type": "object", "properties": {}},
}}


@pytest.fixture
def inbox(monkeypatch):
    module = ModuleType("tools.delegation_inbox")
    module.pending_reminder = MagicMock(return_value=REMINDER)
    monkeypatch.setitem(sys.modules, module.__name__, module)
    return module.pending_reminder


@pytest.fixture
def agent(monkeypatch):
    from agent import conversation_loop as loop

    with (
        patch("model_tools.get_tool_definitions", return_value=[TOOL]),
        patch("model_tools.check_toolset_requirements", return_value={}),
        patch("agent.process_bootstrap.OpenAI"),
        patch("agent.model_metadata.get_model_context_length", return_value=256_000),
        patch("agent.context_compressor.get_model_context_length", return_value=256_000),
    ):
        a = AIAgent(api_key="fixture-key-1234567890", base_url="https://openrouter.ai/api/v1",
                    model="test/model", quiet_mode=True, skip_context_files=True, skip_memory=True)
    a.client = MagicMock()
    a._cached_system_prompt = "You are helpful."
    a._disable_streaming = True
    a.tool_delay = 0
    a.save_trajectories = False
    a.compression_enabled = False
    for name in ("_flush_messages_to_session_db", "_persist_session", "_cleanup_task_resources"):
        monkeypatch.setattr(a, name, MagicMock())
    # Keep the fixture offline and distinct from ancillary review/goal gates.
    monkeypatch.setenv("HERMES_VERIFY_ON_STOP", "0")
    monkeypatch.setenv("HERMES_LEFTOVERS_ON_STOP", "0")
    monkeypatch.setattr(loop, "_should_skip_model_call_for_reference_handoff", lambda *_: False)
    return a


def _tool_call(cid):
    return _mock_response(content=None, finish_reason="tool_calls", tool_calls=[
        SimpleNamespace(id=cid, type="function", function=SimpleNamespace(name="web_search", arguments="{}"))
    ])


def test_sdk_gets_one_fresh_tail_after_all_tool_results_until_ack(agent, inbox, monkeypatch):
    tool_output = "large result " * 1000
    sent = []
    tool_calls = iter(("call_1", "call_2"))

    def execute(_assistant_message, messages, *_args):
        cid = next(tool_calls)
        messages.append({"role": "tool", "name": "web_search", "tool_call_id": cid, "content": tool_output})
        if cid == "call_2":
            inbox.return_value = ""  # the second tool round acknowledges the receipt

    def sdk_request(**kwargs):
        sent.append(deepcopy(kwargs["messages"]))
        if len(sent) <= 2:
            return _tool_call(f"call_{len(sent)}")
        return _mock_response(content="done", finish_reason="stop")

    monkeypatch.setattr(agent, "_execute_tool_calls", execute)
    agent.client.chat.completions.create.side_effect = sdk_request
    result = agent.run_conversation(
        "typed request", conversation_history=[],
        persist_user_display_metadata={"authorship": {"by": "user", "kind": "typed"}},
    )

    assert result["final_response"] == "done"
    assert len(sent) == 3
    assert sent[0][-1] == {"role": "user", "content": "typed request\n\n" + REMINDER}
    assert sent[1][-1] == {"role": "user", "content": REMINDER}
    assert sent[1][-2]["tool_call_id"] == "call_1"
    assert tool_output.strip() in str(sent[1][-2]["content"])
    assert REMINDER not in str(sent[1][:-1])
    assert REMINDER not in str(sent[2])
    assert sent[2][-1]["tool_call_id"] == "call_2"
    assert REMINDER not in str(result["messages"])
    assert REMINDER not in str(agent._persist_session.call_args_list)
    authored = [m for m in result["messages"] if m["role"] == "user"]
    assert len(authored) == 1
    assert authored[0]["content"] == "typed request"
    assert authored[0]["display_metadata"]["authorship"]["by"] == "user"
    assert all(call.args == (agent,) for call in inbox.call_args_list)


def test_reminder_is_counted_once_in_request_pressure_and_gone_after_ack(agent, inbox, monkeypatch):
    from agent import conversation_loop as loop
    from agent.model_metadata import estimate_tokens_rough
    from agent.usage_anchor import anchored_context_tokens

    observations = []
    responses = [_tool_call("call_1"), _tool_call("call_2"), _mock_response(content="done")]
    expected_tail = estimate_tokens_rough(REMINDER) + 4  # text plus envelope overhead
    tool_count = 0

    def inspect_pressure(_agent, pressure):
        observations.append(pressure)

    def execute(_assistant_message, messages, *_args):
        nonlocal tool_count
        tool_count += 1
        messages.append({"role": "tool", "name": "web_search", "tool_call_id": f"call_{tool_count}",
                         "content": "tool result"})
        anchor = agent._usage_anchor
        # The anchor records the provider's entire prompt, including one reminder.
        # Capture the exact projected total for the next request before an ack changes it.
        observations.append(anchored_context_tokens(messages, anchor))
        if tool_count == 2:
            inbox.return_value = ""

    for response in responses[:2]:
        response.usage = SimpleNamespace(prompt_tokens=500 + expected_tail, completion_tokens=20, total_tokens=520 + expected_tail)
    monkeypatch.setattr(loop, "_midturn_request_pressure_tokens", lambda *_: 100)
    monkeypatch.setattr(loop, "_ollama_context_limit_error", inspect_pressure)
    monkeypatch.setattr(agent, "_execute_tool_calls", execute)
    agent.client.chat.completions.create.side_effect = responses
    assert agent.run_conversation("task")['final_response'] == "done"

    initial, before_second, second, before_third, third = observations
    assert initial == 100 + expected_tail
    assert second == before_second  # do not add a second copy to provider-observed tokens
    assert third == before_third - expected_tail  # old receipt tokens are no longer in the wire


def test_reminder_is_not_summarized_and_is_resupplied_after_compaction(agent, inbox, monkeypatch):
    from agent import conversation_loop as loop

    compressor = agent.context_compressor
    agent.compression_enabled = True
    compressor.threshold_tokens = 100
    compressor.last_prompt_tokens = -1  # no usage: let the next pre-API gate compact the full request
    monkeypatch.setattr(compressor, "should_compress_preflight", lambda *_: False)
    monkeypatch.setattr(compressor, "should_defer_preflight_to_real_usage", lambda *_: False)
    monkeypatch.setattr(compressor, "get_active_compression_failure_cooldown", lambda: None)
    monkeypatch.setattr(compressor, "should_compress", lambda n: n >= 100)
    snapshots = []

    def compress(messages, *_args, **_kwargs):
        snapshots.append(deepcopy(messages))
        return list(messages[2:]), "compressed prompt"

    def pressure(_agent, messages, *_args):
        return 120 if not snapshots and any(m.get("role") == "tool" for m in messages) else 20

    def execute(_assistant_message, messages, *_args):
        messages.append({"role": "tool", "name": "web_search", "tool_call_id": "call_1", "content": "tool result"})

    monkeypatch.setattr(agent, "_compress_context", compress)
    monkeypatch.setattr(agent, "_execute_tool_calls", execute)
    monkeypatch.setattr("agent.turn_context.estimate_request_tokens_rough", lambda *_a, **_k: 20)
    monkeypatch.setattr(loop, "_midturn_request_pressure_tokens", pressure)
    sdk = agent.client.chat.completions.create
    sdk.side_effect = [_tool_call("call_1"), _mock_response(content="done")]
    history = [
        {"role": "user" if idx % 2 == 0 else "assistant", "content": f"history {idx}"}
        for idx in range(30)
    ]
    result = agent.run_conversation("typed request", conversation_history=history)

    assert result["final_response"] == "done"
    assert len(snapshots) == 1
    assert REMINDER not in str(snapshots[0])
    assert REMINDER not in str(result["messages"])
    first, after = [call.kwargs["messages"] for call in sdk.call_args_list]
    assert REMINDER in first[-1]["content"]
    assert after[-1]["content"] == REMINDER
    assert after[-2]["tool_call_id"] == "call_1"
    assert "history 0" not in str(after)


def test_user_stop_skips_follow_up_inference_even_with_pending_receipt(agent, inbox, monkeypatch):
    sdk = agent.client.chat.completions.create
    sdk.side_effect = [_tool_call("call_1"), _mock_response(content="unexpected follow-up")]

    def execute(_assistant_message, messages, *_args):
        messages.append({"role": "tool", "name": "web_search", "tool_call_id": "call_1", "content": "tool result"})
        agent.interrupt()

    monkeypatch.setattr(agent, "_execute_tool_calls", execute)
    result = agent.run_conversation("typed request")

    assert result["interrupted"]
    assert sdk.call_count == 1
    assert REMINDER in sdk.call_args.kwargs["messages"][-1]["content"]
    assert REMINDER not in str(result["messages"])


def test_native_anthropic_http_tail_preserves_tool_order_and_explicit_cache(agent, inbox, monkeypatch):
    import json

    import anthropic
    import httpx

    agent.provider = "anthropic"
    agent.api_mode = "anthropic_messages"
    agent.model = "claude-sonnet-5"
    agent.base_url = agent._anthropic_base_url = "https://api.anthropic.com"
    agent.max_tokens = 1024
    agent._use_prompt_caching = True
    agent._use_native_cache_layout = True
    wire, warming = [], []

    def reply(request):
        wire.append(json.loads(request.content))
        if len(wire) == 1:
            content = [{"type": "tool_use", "id": cid, "name": "web_search", "input": {"query": cid}}
                       for cid in ("toolu_a", "toolu_b")]
            stop = "tool_use"
        else:
            content, stop = [{"type": "text", "text": "done"}], "end_turn"
        return httpx.Response(200, json={
            "id": f"msg_{len(wire)}", "type": "message", "role": "assistant", "model": agent.model,
            "content": content, "stop_reason": stop, "stop_sequence": None,
            "usage": {"input_tokens": 200, "output_tokens": 30},
        })

    def execute(_assistant_message, messages, *_args):
        for cid in ("toolu_a", "toolu_b"):
            messages.append({"role": "tool", "name": "web_search", "tool_call_id": cid,
                             "content": f"large output from {cid}"})

    def warm(_agent, kwargs, *_args):
        warming.append(deepcopy(kwargs))

    monkeypatch.setattr(agent, "_execute_tool_calls", execute)
    monkeypatch.setattr("agent.turn_api_request.start_in_flight_prompt_cache_warming", warm)
    monkeypatch.setattr("agent.turn_response_check.start_prompt_cache_warming", warm)
    with anthropic.Anthropic(api_key="fixture", base_url=agent.base_url,
                             http_client=httpx.Client(transport=httpx.MockTransport(reply))) as client:
        monkeypatch.setattr(agent, "_create_request_anthropic_client", lambda **_kw: client)
        monkeypatch.setattr(agent, "_close_request_anthropic_client", lambda *_a, **_kw: None)
        result = agent.run_conversation("typed request")

    assert result["final_response"] == "done"
    assert len(wire) == 2 and len(warming) == 4
    tail = wire[1]["messages"][-1]["content"]
    assert [block["type"] for block in tail] == ["tool_result", "tool_result", "text"]
    assert [block["tool_use_id"] for block in tail[:-1]] == ["toolu_a", "toolu_b"]
    assert tail[-1] == {"type": "text", "text": REMINDER}
    assert "cache_control" in str(wire[1])
    assert REMINDER not in str(warming)
    assert REMINDER not in str(result["messages"])
    # Removing just the request suffix restores the exact cached messages and tool blocks.
    tail.pop()
    assert wire[1]["messages"] == warming[2]["messages"]
    assert wire[1]["system"] == warming[2]["system"]
    assert wire[1]["tools"] == warming[2]["tools"]


def test_retry_reloads_inbox_without_reusing_the_previous_request_tail(agent, inbox, monkeypatch):
    import httpx
    import openai

    sdk = agent.client.chat.completions.create
    sent = []
    delivered_late = REMINDER.replace("dr-test", "dr-new")

    def reply(**kwargs):
        sent.append(deepcopy(kwargs["messages"]))
        if len(sent) == 1:
            inbox.return_value = delivered_late
            request = httpx.Request("POST", "https://api.example.test/v1/chat/completions")
            response = httpx.Response(503, request=request)
            raise openai.InternalServerError("fixture provider unavailable", response=response, body=None)
        return _mock_response(content="done")

    monkeypatch.setattr("agent.turn_api_error.interruptible_backoff_sleep", lambda *_a, **_kw: None)
    sdk.side_effect = reply
    result = agent.run_conversation("typed request")

    assert result["final_response"] == "done"
    assert len(sent) == 2
    assert sent[0][-1]["content"] == "typed request\n\n" + REMINDER
    assert sent[1][-1]["content"] == "typed request\n\n" + delivered_late
    assert REMINDER not in str(sent[1])


def test_persistent_moa_receipt_reaches_acting_aggregator_without_changing_prepared_messages(agent, inbox, monkeypatch):
    from agent import moa_loop

    agent.provider = "moa"
    completion = moa_loop.MoAChatCompletions.__new__(moa_loop.MoAChatCompletions)
    completion._pending_trace = None
    completion._agent = agent
    prepared_requests, aggregator_requests = [], []

    def prepare(messages):
        request = {"messages": messages, "guidance": None, "aggregator_temperature": None,
                   "aggregator": {"provider": "anthropic", "model": "claude-sonnet-5"}}
        prepared_requests.append(request)
        return request

    def reply(**kwargs):
        aggregator_requests.append(deepcopy(kwargs))
        return _mock_response(content="done")

    completion.prepare = prepare
    agent.client = SimpleNamespace(chat=SimpleNamespace(completions=completion))
    monkeypatch.setattr(moa_loop, "_slot_runtime", lambda _slot: {
        "provider": "anthropic", "model": "claude-sonnet-5", "base_url": "https://api.anthropic.com",
        "api_mode": "anthropic_messages",
    })
    monkeypatch.setattr(moa_loop, "call_llm", reply)
    result = agent.run_conversation("typed request")

    assert result["final_response"] == "done"
    sent, = aggregator_requests
    assert "cache_control" in str(sent)
    assert REMINDER in str(sent["messages"][-1]["content"])
    assert REMINDER not in str(prepared_requests)
    assert REMINDER not in str(result["messages"])


@pytest.mark.parametrize("mode", ["bedrock_converse", "codex_responses"])
def test_native_request_keeps_completed_calls_and_reminder_in_wire_order(agent, inbox, monkeypatch, mode):
    from agent.turn_api_call import perform_api_call
    from agent.turn_retry_state import TurnRetryState

    agent.api_mode = mode
    if mode == "bedrock_converse":
        agent.provider = "bedrock"
        agent.model = "us.anthropic.claude-sonnet-4-6-v1:0"
        client = MagicMock()
        monkeypatch.setattr("agent.bedrock_adapter._get_bedrock_runtime_client", lambda *_: client)
        sdk = client.converse
        sdk.return_value = {
            "output": {"message": {"role": "assistant", "content": [{"text": "done"}]}},
            "stopReason": "end_turn", "usage": {"inputTokens": 40, "outputTokens": 10, "totalTokens": 50},
        }
    else:
        agent.provider = "openai-codex"
        agent.model = "gpt-5.6-sol"
        agent.base_url = "https://chatgpt.com/backend-api/codex"
        sdk = agent.client.responses.create
        sdk.return_value = iter([SimpleNamespace(
            type="response.completed", response=SimpleNamespace(id="resp_1", status="completed", output=[], usage=None),
        )])

    messages = [
        {"role": "system", "content": "system"}, {"role": "user", "content": "typed request"},
        {"role": "assistant", "content": "", "tool_calls": [{
            "id": "call_1", "type": "function", "function": {"name": "web_search", "arguments": "{}"},
        }]},
        {"role": "tool", "name": "web_search", "tool_call_id": "call_1", "content": "large tool result"},
    ]
    base = agent._build_api_kwargs(messages)
    before = deepcopy(base)
    verdict = perform_api_call(
        agent, api_kwargs=base, _original_api_kwargs=base, _llm_middleware_trace=[], _moa_prepared_request=None,
        _retry=TurnRetryState(), thinking_spinner=None, retry_count=0, api_call_count=2,
        api_request_id="t:api:2", effective_task_id="task", turn_id="t", interrupted=False,
    )

    assert verdict.action == "fallthrough"
    assert verdict.delegation_reminder_tokens > 0
    assert base == before
    body = sdk.call_args.kwargs
    if mode == "bedrock_converse":
        content = body["messages"][-1]["content"]
        assert content[:-1] == before["messages"][-1]["content"]
        assert content[0]["toolResult"]["toolUseId"] == "call_1"
        assert content[-1] == {"text": REMINDER}
    else:
        items = body.get("input") or body["extra_body"]["input"]
        assert items[-2] == {"type": "function_call_output", "call_id": "call_1", "output": "large tool result"}
        assert items[-1] == {"type": "message", "role": "user", "content": [{"type": "input_text", "text": REMINDER}]}


def test_streaming_chat_request_gets_tail_but_stream_callback_does_not(agent, inbox):
    from tests.agent.test_run_agent import _make_chunk

    agent._disable_streaming = False
    agent.stream_delta_callback = MagicMock()
    sdk = agent.client.chat.completions.create
    sdk.return_value = iter([_make_chunk(content="done"), _make_chunk(finish_reason="stop")])

    result = agent.run_conversation("typed request")

    assert result["final_response"] == "done"
    assert sdk.call_args.kwargs["stream"] is True
    assert sdk.call_args.kwargs["messages"][-1]["content"] == "typed request\n\n" + REMINDER
    agent.stream_delta_callback.assert_any_call("done")
    assert REMINDER not in str(agent.stream_delta_callback.call_args_list)
