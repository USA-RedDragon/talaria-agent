import json
import threading
from types import SimpleNamespace

import httpx
import pytest
from openai import OpenAI

from agent.host_routing.base import HostRoutingError, HostRuleUnsupported
from tests.agent.test_compression_stall_fallback import CHAIN_ENTRY, _make_compressor, _run
from tests.agent.test_model_host_routing import MODEL, OPENROUTER, _send, _write_rule, wire


@pytest.mark.parametrize("failure", [HostRuleUnsupported("Host rule refused. No request was sent."),
                                      httpx.ReadError("approved request dropped")])
def test_summary_failure_does_not_replay_history_to_a_different_model(wire, monkeypatch, failure):
    store, captured, _ = wire
    _write_rule(store, "deepinfra")
    compressor = _make_compressor(summary_model=MODEL)

    def fallback(*args, **kwargs):
        return _send(wire, {}, model="fixture-backup")

    monkeypatch.setattr(compressor, "_generate_summary", fallback)
    result = compressor._on_summary_failure(failure, [{"role": "user", "content": "private history"}], None, "")
    assert captured == []
    assert result is None
    assert compressor._last_summary_network_failure is True
    assert compressor.summary_model == MODEL


@pytest.mark.parametrize("stall_before_wire", [False, True])
def test_stalled_ruled_summary_does_not_replay_to_configured_fallback(wire, monkeypatch, stall_before_wire):
    from agent import auxiliary_client, conversation_compression
    from agent.context_compressor import take_pinned_summary_route

    store, captured, _ = wire
    _write_rule(store, "deepinfra")
    started, release, finished = threading.Event(), threading.Event(), threading.Event()
    original = [{"role": "user", "content": "private history"}]

    def record(request):
        body = json.loads(request.content)
        captured.append((str(request.url), body))
        if body["model"] == MODEL:
            started.set()
            release.wait(8)
        return httpx.Response(200, json={"id": "fixture", "object": "chat.completion", "created": 1,
            "model": body["model"], "choices": [{"index": 0, "message": {"role": "assistant", "content": "summary"},
                "finish_reason": "stop"}]})

    def worker(fence):
        route = take_pinned_summary_route()
        if route:
            _send(wire, {}, model=route["model"])
            if fence.begin_commit():
                fence.finish_commit()
            return [{"role": "user", "content": "summary"}], "summarized prompt"
        try:
            auxiliary_client.call_llm("compression", provider="openrouter", model=MODEL, base_url=OPENROUTER,
                                      api_key="test-key", messages=original)
        except Exception:
            if not fence.is_cancelled:
                raise
        finally:
            finished.set()
        return original, "unchanged"

    clients = {}

    def cached(provider, model, **kwargs):
        if stall_before_wire:
            started.set()
            release.wait(8)
            raise RuntimeError("fixture's client resolution stopped")
        return clients[model], model

    def timeout_after_dispatch(*args, **kwargs):
        assert started.wait(8)
        return False, None

    monkeypatch.setattr(conversation_compression, "_await_worker_within_budget", timeout_after_dispatch)
    monkeypatch.setattr(auxiliary_client, "_get_cached_client", cached)
    with OpenAI(api_key="test-key", base_url=OPENROUTER, max_retries=0,
                http_client=httpx.Client(transport=httpx.MockTransport(record))) as primary, OpenAI(
                    api_key="test-key", base_url=CHAIN_ENTRY["base_url"], max_retries=0,
                    http_client=httpx.Client(transport=httpx.MockTransport(record))) as backup:
        clients.update({MODEL: primary, CHAIN_ENTRY["model"]: backup})
        try:
            messages, _ = _run(worker, chain=[CHAIN_ENTRY], timeouts=[], messages=original, idle=2.0, ceiling=60.0)
        finally:
            release.set()
            assert finished.wait(8)
    assert [body["model"] for _, body in captured] == ([] if stall_before_wire else [MODEL])
    if not stall_before_wire:
        assert captured[0][1]["provider"]["only"] == ["deepinfra"]
    assert messages is original

@pytest.mark.asyncio
@pytest.mark.parametrize("asynchronous", [False, True])
async def test_trajectory_auxiliary_failure_does_not_retry_the_ruled_prompt(wire, monkeypatch, asynchronous):
    from openai import AsyncOpenAI
    from agent import auxiliary_client
    from trajectory_compressor import TrajectoryCompressor

    store, captured, _ = wire
    _write_rule(store, "deepinfra")
    compressor = object.__new__(TrajectoryCompressor)
    compressor.config = SimpleNamespace(max_retries=2)
    compressor._use_call_llm = True
    compressor._llm_provider = "openrouter"
    compressor._summary_prompt = lambda content: content
    compressor._summary_request = lambda content: (None, {"model": MODEL, "messages": [{"role": "user", "content": content}]})
    compressor._summary_attempt_failed = lambda _metrics, attempt, _err: 0 if attempt == 0 else None

    def record(request):
        captured.append(json.loads(request.content))
        return httpx.Response(503, json={"error": {"message": "fixture upstream failure"}})

    transport = httpx.MockTransport(record)
    metrics = SimpleNamespace(summarization_api_calls=0)
    try:
        if asynchronous:
            async with AsyncOpenAI(api_key="test-key", base_url=OPENROUTER, max_retries=0,
                                   http_client=httpx.AsyncClient(transport=transport)) as client:
                monkeypatch.setattr(auxiliary_client, "_get_cached_client", lambda *a, **kw: (client, MODEL))
                await compressor._generate_summary_async("private trajectory", metrics)
        else:
            with OpenAI(api_key="test-key", base_url=OPENROUTER, max_retries=0,
                        http_client=httpx.Client(transport=transport)) as client:
                monkeypatch.setattr(auxiliary_client, "_get_cached_client", lambda *a, **kw: (client, MODEL))
                compressor._generate_summary("private trajectory", metrics)
    except HostRoutingError:
        pass
    assert len(captured) == 1, captured
    assert captured[0]["provider"]["only"] == ["deepinfra"]
