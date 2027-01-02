import json
from statistics import median
from time import thread_time_ns

import httpx
import openai
import pytest

from agent.chat_completion_helpers import _StreamingCall
from tests.agent.transports.test_provider_wire_snapshot import _agent

MODEL = "deepseek/deepseek-v3.2"
URL = "https://openrouter.ai/api/v1"


def _packet(delta, **extra):
    return {
        "id": "chatcmpl-fixture",
        "created": 1234,
        "object": "chat.completion.chunk",
        "model": MODEL,
        "choices": [{"index": 0, "delta": delta, "finish_reason": None}],
        **extra,
    }


def _streams(packets, *, strict=False):
    body = b"".join(b"data: " + json.dumps(p).encode() + b"\n\n" for p in packets) + b"data: [DONE]\n\n"
    requests = []

    def serve(request):
        requests.append(request.content)
        return httpx.Response(200, content=body, headers={"content-type": "text/event-stream"})

    client = openai.OpenAI(
        api_key="fixture", base_url=URL, http_client=httpx.Client(transport=httpx.MockTransport(serve)),
        _strict_response_validation=strict,
    )
    agent = _agent("openrouter", MODEL, URL)
    agent._create_request_openai_client = lambda **kw: client
    kwargs = dict(model=MODEL, messages=[{"role": "user", "content": "hello"}], stream=True)

    def open_stream(optimized):
        if not optimized:
            return client.chat.completions.create(**kwargs, stream_options={"include_usage": True})
        return _StreamingCall(agent, kwargs.copy(), None)._open_chat_stream(kwargs.copy())

    return open_stream, requests, client


def test_chat_chunk_parity():
    packets = [
        _packet({"role": "assistant"}),
        _packet({"reasoning": "✦", "reasoning_details": [{"text": "abc"}]}, provider="upstream"),
        _packet({"content": "x\n"}, usage=None),
        _packet({"tool_calls": [{"index": 0, "function": {"arguments": "{}"}}]}),
        _packet({"content": [{"type": "text", "text": "block"}]}),
        _packet({"content": "partial"}, created="1234"),
        _packet({}, choices=[], usage=dict(prompt_tokens=2, completion_tokens=3, total_tokens=5)),
        {"choices": [{"delta": {"reasoning": "partial"}}]},
    ]
    open_stream, requests, client = _streams(packets)
    with client:
        expected = list(open_stream(False))
        actual = list(open_stream(True))
    assert requests[0] == requests[1]
    assert len(actual) == len(expected) == len(packets)
    for old, new in zip(expected, actual, strict=True):
        assert type(new) is type(old) and new == old
        assert new.model_dump_json() == old.model_dump_json()
        assert new.model_dump_json(exclude_unset=True) == old.model_dump_json(exclude_unset=True)
        assert new.model_fields_set == old.model_fields_set
        if old.choices:
            assert new.choices[0].delta.model_fields_set == old.choices[0].delta.model_fields_set


def test_strict_client_still_rejects_partial_chunks():
    open_stream, _, client = _streams([{"choices": []}], strict=True)
    with client, pytest.raises(openai.APIResponseValidationError):
        list(open_stream(True))


def test_interleaved_chat_chunks_avoid_recursive_sdk_construction():
    if openai.__version__ != "2.54.0":
        pytest.skip("SDK specialization is pinned")
    packets = [_packet({key: str(i)}) for i in range(16) for key in ("content", "reasoning")]
    open_stream, _, client = _streams(packets)

    def measure(optimized):
        streams = [iter(open_stream(optimized)) for _ in range(40)]
        start = thread_time_ns()
        count = sum(len(group) for group in zip(*streams, strict=True))
        elapsed = thread_time_ns() - start
        assert count == len(packets) * len(streams)
        return elapsed / count

    with client:
        assert list(open_stream(False)) == list(open_stream(True))
        costs = {False: [], True: []}
        for optimized in (False, True, True, False, False, True):
            costs[optimized].append(measure(optimized))
    print(costs)
    assert median(costs[True]) < 0.7 * median(costs[False]), costs
