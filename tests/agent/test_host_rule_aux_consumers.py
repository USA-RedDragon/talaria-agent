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
