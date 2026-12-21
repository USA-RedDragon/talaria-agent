import json
import time

import httpx
import pytest
from openai import AsyncOpenAI, OpenAI

from agent.host_routing.base import HostRoutingError
from tests.agent.test_compression_stall_fallback import _make_compressor
from tests.agent.test_model_host_routing import MODEL, OPENROUTER, _write_rule, wire


@pytest.mark.parametrize("consumer", ["title", "summary", "micro-summary", "smart-judge", "approval-judge",
                                      "qualifier", "rule-extractor", "memory", "oneshot", "cron-helper"])
def test_shared_auxiliary_consumers_send_on_the_approved_wire(wire, monkeypatch, consumer):
    from agent import auxiliary_client

    store, captured, transport = wire
    _write_rule(store, "deepinfra")
    route = {"provider": "openrouter", "model": MODEL, "base_url": OPENROUTER, "api_key": "test-key"}
    monkeypatch.setattr(auxiliary_client, "_get_auxiliary_task_config", lambda *_: {"provider": "openrouter", "model": MODEL})
    prompt = "fixture private prompt"
    if consumer in ("summary", "micro-summary"):
        base_transport = transport

        def summary(request):
            body = base_transport.handle_request(request).json()
            text = "Fixture summary of the earlier conversation and its open decisions."
            if json.loads(request.content).get("stream"):
                chunk = {"id": "fixture", "object": "chat.completion.chunk", "created": 1, "model": MODEL,
                    "choices": [{"index": 0, "delta": {"role": "assistant", "content": text}, "finish_reason": "stop"}]}
                return httpx.Response(200, headers={"content-type": "text/event-stream"},
                                      content=f"data: {json.dumps(chunk)}\n\ndata: [DONE]\n\n")
            body["choices"][0]["message"]["content"] = text
            return httpx.Response(200, json=body)

        transport = httpx.MockTransport(summary)
    with OpenAI(api_key="test-key", base_url=OPENROUTER, max_retries=0,
                http_client=httpx.Client(transport=transport)) as client:
        monkeypatch.setattr(auxiliary_client, "_get_cached_client", lambda *args, **kwargs: (client, MODEL))
        if consumer == "title":
            from agent.title_generator import generate_title

            generate_title(prompt)
        elif consumer == "summary":
            compressor = _make_compressor(summary_model=MODEL)
            compressor._call_summary_llm([{"role": "user", "content": prompt}], time.monotonic())
        elif consumer == "micro-summary":
            compressor = _make_compressor(summary_model=MODEL)
            compressor._micro_summarize_one(prompt)
        elif consumer == "smart-judge":
            from tools.approval_smart import _smart_approve

            _smart_approve("printf fixture", prompt)
        elif consumer == "approval-judge":
            from tools import approval_automode

            monkeypatch.setattr(approval_automode, "_stage_route", lambda _: dict(route))
            monkeypatch.setattr(approval_automode, "_served_window", lambda _: None)
            approval_automode._complete(1, "fixture review", prompt, 16)
        elif consumer == "qualifier":
            from tools.approval_judge_qualify import JudgeIdentity, _route_complete

            with pytest.raises(HostRoutingError):
                _route_complete(JudgeIdentity(base_url=OPENROUTER, model=MODEL, digest="fixture"), "test-key")(
                    1, "fixture review", prompt, 16)
            assert captured == []
            return
        elif consumer == "rule-extractor":
            from agent.rule_extractor import _ask

            assert _ask(route, prompt) == "ok"
        elif consumer == "memory":
            from plugins.memory.query_rewrite import rewrite_memory_query

            rewrite_memory_query(prompt)
        elif consumer == "oneshot":
            from agent.oneshot import run_oneshot

            assert run_oneshot(user_input=prompt) == "ok"
        else:
            from cron.scripts.companion import _haiku

            assert _haiku({"discovery_provider": "openrouter", "discovery_model": MODEL})(prompt) == "ok"
    assert len(captured) == 1
    url, payload = captured[0]
    assert url == f"{OPENROUTER}/chat/completions"
    assert payload["model"] == MODEL
    assert payload["provider"] == {"only": ["deepinfra"], "allow_fallbacks": False}
    assert any(prompt in row["content"] for row in payload["messages"])


@pytest.mark.asyncio
@pytest.mark.parametrize("media", ["image", "video"])
async def test_vision_consumer_applies_host_rule_before_uploading_media(wire, monkeypatch, media):
    from agent import auxiliary_client
    from tools import vision_tools

    store, captured, transport = wire
    _write_rule(store, "deepinfra")
    data_url = f"data:{media}/fixture;base64,Zml4dHVyZQ=="
    kwargs = vision_tools._aux_call_kwargs(vision_tools._media_messages("fixture", f"{media}_url", data_url), MODEL, 2)
    async with AsyncOpenAI(api_key="test-key", base_url=OPENROUTER, max_retries=0,
                           http_client=httpx.AsyncClient(transport=transport)) as client:
        monkeypatch.setattr(auxiliary_client, "resolve_vision_provider_client", lambda **_: ("openrouter", client, MODEL))
        result = await vision_tools._call_vision_llm(kwargs, "fixture missing reply")
    assert result == "ok"
    assert len(captured) == 1
    assert captured[0][1]["provider"] == {"only": ["deepinfra"], "allow_fallbacks": False}
    assert captured[0][1]["messages"][0]["content"][1][f"{media}_url"]["url"] == data_url


@pytest.mark.parametrize("consumer", ["rule-extractor", "approval-judge", "sync-fallback", "async-fallback"])
@pytest.mark.asyncio
async def test_ruled_auxiliary_failure_cannot_replay_on_a_legacy_ladder(wire, monkeypatch, consumer):
    from agent import auxiliary_client
    from agent.auxiliary_fallback_recovery import send_with_parameter_rungs, send_with_parameter_rungs_async

    store, captured, _ = wire
    _write_rule(store, "deepinfra")
    routes = {stage: {"provider": "openrouter", "model": model} for stage, model in ((1, "fixture-backup"), (2, MODEL))}
    messages = [{"role": "user", "content": "fixture private information, please remember this"}]

    def record(request):
        body = json.loads(request.content)
        captured.append((str(request.url), body))
        if consumer.endswith("fallback") and "temperature" in body:
            return httpx.Response(400, json={"error": {"message": "Unsupported parameter: 'temperature' is not supported with this model."}})
        if not consumer.endswith("fallback") and body["model"] == MODEL:
            return httpx.Response(503, json={"error": {"message": "fixture provider unavailable"}})
        return httpx.Response(200, json={"id": "fixture", "object": "chat.completion", "created": 1,
            "model": body["model"], "choices": [{"index": 0, "message": {"role": "assistant", "content": "[]"},
                "finish_reason": "stop"}]})

    transport = httpx.MockTransport(record)
    with OpenAI(api_key="test-key", base_url=OPENROUTER, max_retries=0, http_client=httpx.Client(transport=transport)) as c:
        monkeypatch.setattr(auxiliary_client, "_get_cached_client", lambda provider, model, **kw: (c, model))
        try:
            if consumer == "rule-extractor":
                from agent import rule_extractor

                monkeypatch.setattr(rule_extractor, "routes", lambda *_: [routes[2], routes[1]])
                rule_extractor.extract("fixture-session", messages)
            elif consumer == "approval-judge":
                from tools import approval_automode

                monkeypatch.setattr(approval_automode, "_stage_route", lambda stage: routes[stage])
                monkeypatch.setattr(approval_automode, "_local_falls_back", lambda: False)
                monkeypatch.setattr(approval_automode, "_routes_differ", lambda: True)
                monkeypatch.setattr(approval_automode, "_self_hosted_judge", lambda _: False)
                monkeypatch.setattr(approval_automode, "_served_window", lambda _: None)
                approval_automode._judge(2, "fixture instructions", messages[0]["content"], 16, {})
            else:
                kwargs = {"model": MODEL, "temperature": 0.3, "messages": messages}
                if consumer == "sync-fallback":
                    send_with_parameter_rungs(lambda client, body: auxiliary_client._relay_sync_completion(
                        client, body, provider="openrouter"), c, kwargs, task=None, provider="openrouter")
                else:
                    async with AsyncOpenAI(api_key="test-key", base_url=OPENROUTER, max_retries=0,
                                           http_client=httpx.AsyncClient(transport=transport)) as ac:
                        await send_with_parameter_rungs_async(lambda client, body: auxiliary_client._relay_async_completion(
                            client, body, provider="openrouter"), ac, kwargs, task=None, provider="openrouter")
        except HostRoutingError:
            pass
    assert [body["model"] for _, body in captured] == [MODEL]
    assert captured[0][1]["provider"]["only"] == ["deepinfra"]


def test_approval_watchdog_does_not_restart_review_after_a_ruled_request(wire, monkeypatch):
    import threading
    from types import SimpleNamespace

    from agent import auxiliary_client
    from tools import approval_automode

    store, captured, _ = wire
    _write_rule(store, "deepinfra")
    started, release, finished = threading.Event(), threading.Event(), threading.Event()
    caller = threading.current_thread()
    clock_started = False

    def clock():
        nonlocal clock_started
        if threading.current_thread() is not caller:
            return time.monotonic()
        if not clock_started:
            clock_started = True
            return 0.0
        assert started.wait(10)
        return approval_automode.REVIEW_BUDGET_S + 1.0

    def record(request):
        captured.append(json.loads(request.content))
        started.set()
        release.wait(10)
        return httpx.Response(200, json={"id": "fixture", "object": "chat.completion", "created": 1, "model": MODEL,
            "choices": [{"index": 0, "message": {"role": "assistant", "content": "APPROVE"}, "finish_reason": "stop"}]})

    def review(_):
        try:
            approval_automode._complete(1, "fixture review", "private input", 16)
        finally:
            finished.set()

    monkeypatch.setattr(approval_automode, "_review_input", review)
    monkeypatch.setattr(approval_automode, "_stage_route", lambda _: {"provider": "openrouter", "model": MODEL})
    monkeypatch.setattr(approval_automode, "_served_window", lambda _: None)
    monkeypatch.setattr(approval_automode, "time", SimpleNamespace(monotonic=clock))
    with OpenAI(api_key="test-key", base_url=OPENROUTER, max_retries=0,
                http_client=httpx.Client(transport=httpx.MockTransport(record))) as client:
        monkeypatch.setattr(auxiliary_client, "_get_cached_client", lambda *a, **kw: (client, MODEL))
        try:
            verdict = approval_automode._review_attempt(None, "default")
        finally:
            release.set()
            assert finished.wait(10)
    assert len(captured) == 1
    assert captured[0]["provider"]["only"] == ["deepinfra"]
    assert verdict.decision == "unsure"
    assert verdict.detail.get("unavailable") not in approval_automode._RETRIED_KINDS
