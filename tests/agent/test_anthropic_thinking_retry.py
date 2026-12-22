import json

import httpx
import pytest

from agent.anthropic_adapter import build_anthropic_kwargs, create_anthropic_message

anthropic = pytest.importorskip("anthropic")

MODEL = "claude-opus-5"
MESSAGES = [{"role": "user", "content": "hi"}]
MESSAGE = {"id": "msg_test", "type": "message", "role": "assistant", "model": MODEL,
           "content": [{"type": "text", "text": "hello"}], "stop_reason": "end_turn",
           "stop_sequence": None, "usage": {"input_tokens": 1, "output_tokens": 1}}


def _client(host, requests, error="Thinking cannot be disabled for this model", status=400):
    def respond(request):
        payload = json.loads(request.content)
        requests.append(payload)
        if payload.get("thinking") == {"type": "disabled"}:
            return httpx.Response(status, json={"type": "error", "error": {
                "type": "invalid_request_error", "message": error,
            }})
        if not payload.get("stream"):
            return httpx.Response(200, json=MESSAGE)
        events = [
            {"type": "message_start", "message": {**MESSAGE, "content": [], "stop_reason": None}},
            {"type": "content_block_start", "index": 0, "content_block": MESSAGE["content"][0]},
            {"type": "content_block_stop", "index": 0},
            {"type": "message_delta", "delta": {"stop_reason": "end_turn"}, "usage": {"output_tokens": 1}},
            {"type": "message_stop"},
        ]
        body = "".join(f"event: {event['type']}\ndata: {json.dumps(event)}\n\n" for event in events)
        return httpx.Response(200, text=body, headers={"content-type": "text/event-stream"})

    return anthropic.Anthropic(api_key="fixture", base_url=f"https://{host}.invalid",
                               max_retries=0, http_client=httpx.Client(transport=httpx.MockTransport(respond)))


def _kwargs(base_url=None, model=MODEL):
    return build_anthropic_kwargs(model, MESSAGES, None, 16, {"enabled": False}, base_url=base_url)


@pytest.mark.parametrize("prefer_stream", [False, True])
def test_anthropic_disabled_400_retries_once_and_learns(prefer_stream):
    requests = []
    host = f"thinking-retry-{prefer_stream}"
    with _client(host, requests) as client:
        original = _kwargs(str(client.base_url))
        assert create_anthropic_message(client, original, prefer_stream=prefer_stream).content[0].text == "hello"
        assert create_anthropic_message(client, original, prefer_stream=prefer_stream).content[0].text == "hello"
        assert _kwargs(str(client.base_url).rstrip("/")).get("thinking") is None
        assert _kwargs(str(client.base_url), "claude-sonnet-5")["thinking"] == {"type": "disabled"}
        assert _kwargs("https://different-endpoint.invalid")["thinking"] == {"type": "disabled"}
    assert [p.get("thinking") for p in requests] == [{"type": "disabled"}, None, None]
    assert [p.get("output_config") for p in requests] == [None, {"effort": "low"}, {"effort": "low"}]
    assert all(p["model"] == MODEL and p["messages"] == MESSAGES for p in requests)


@pytest.mark.parametrize(("status", "error"), [(400, "max_tokens is invalid"), (403, "Thinking cannot be disabled")])
def test_anthropic_unrelated_error_never_retries_or_learns(status, error):
    requests = []
    with _client(f"thinking-retry-negative-{status}", requests, error, status) as client:
        with pytest.raises(anthropic.APIStatusError) as exc:
            create_anthropic_message(client, _kwargs(str(client.base_url)), prefer_stream=False)
        assert exc.value.status_code == status
        assert _kwargs(str(client.base_url))["thinking"] == {"type": "disabled"}
    assert len(requests) == 1


def test_anthropic_main_stream_retries_disabled_400_before_events(monkeypatch):
    from run_agent import AIAgent

    requests = []
    with _client("thinking-retry-main", requests) as client:
        agent = AIAgent(api_key="fixture", base_url="https://api.anthropic.com", model=MODEL,
                        quiet_mode=True, skip_context_files=True, skip_memory=True)
        agent.api_mode, agent.provider = "anthropic_messages", "anthropic"
        monkeypatch.setattr(agent, "_create_request_anthropic_client", lambda *a, **k: client)
        result = agent._interruptible_streaming_api_call(_kwargs(str(client.base_url)))
        assert result.content[0].text == "hello"
    assert [p.get("thinking") for p in requests] == [{"type": "disabled"}, None]
    assert all(p["stream"] for p in requests)


@pytest.mark.parametrize("stream", [False, True])
def test_anthropic_bedrock_converse_retries_and_learns(monkeypatch, stream):
    from types import SimpleNamespace

    from agent.bedrock_adapter import build_converse_kwargs
    from agent.chat_completion_helpers import _bedrock_converse_call

    class ValidationException(Exception):
        response = {"ResponseMetadata": {"HTTPStatusCode": 400}, "Error": {
            "Code": "ValidationException", "Message": "Thinking cannot be disabled for this model",
        }}

    requests = []

    def send(**kwargs):
        requests.append(kwargs)
        if kwargs.get("additionalModelRequestFields", {}).get("thinking") == {"type": "disabled"}:
            raise ValidationException()
        if stream:
            return {"stream": []}
        return {"output": {"message": {"role": "assistant", "content": [{"text": "hello"}]}},
                "stopReason": "end_turn", "usage": {}}

    client = SimpleNamespace(converse=send, converse_stream=send)
    monkeypatch.setattr("agent.bedrock_adapter._get_bedrock_runtime_client", lambda *args: client)
    model = f"us.anthropic.{MODEL}"
    kwargs = build_converse_kwargs(model, MESSAGES, reasoning_config={"enabled": False}, prompt_cache=False)
    kwargs["__bedrock_region__"] = "us-east-1" if stream else "us-east-2"
    _bedrock_converse_call(dict(kwargs), stream=stream)
    _bedrock_converse_call(dict(kwargs), stream=stream)
    assert [p.get("additionalModelRequestFields") for p in requests] == [
        {"thinking": {"type": "disabled"}}, {"output_config": {"effort": "low"}},
        {"output_config": {"effort": "low"}},
    ]
    assert all(p["modelId"] == model and p["messages"] == requests[0]["messages"] for p in requests)
