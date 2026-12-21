import json

import httpx
import pytest
from aiohttp.test_utils import TestClient, TestServer
from openai import OpenAI

from tests.agent.test_model_host_routing import MODEL, OPENROUTER, _write_rule, wire
from tests.gateway.test_api_server import _create_app, _make_routing_adapter
from tests.gateway.test_api_server_runs import _create_runs_app


@pytest.fixture
def model_api(monkeypatch, wire):
    from agent import process_bootstrap
    from gateway import run
    from gateway.platforms import api_server

    _, captured, _ = wire

    def record(request):
        path = request.url.path
        if path.endswith("/models"):
            return httpx.Response(200, json={"data": [{"id": MODEL}]})
        body = json.loads(request.content)
        captured.append((str(request.url), body))
        base = {"id": "fixture", "created": 1, "model": body["model"]}
        if body.get("stream"):
            stream = [{**base, "object": "chat.completion.chunk", "choices": [{"index": 0,
                "delta": {"role": "assistant", "content": "fixture reply"}, "finish_reason": None}]},
                {**base, "object": "chat.completion.chunk", "choices": [{"index": 0, "delta": {}, "finish_reason": "stop"}]}]
            content = "".join(f"data: {json.dumps(chunk)}\n\n" for chunk in stream) + "data: [DONE]\n\n"
            return httpx.Response(200, headers={"content-type": "text/event-stream"}, content=content)
        return httpx.Response(200, json={**base, "object": "chat.completion", "choices": [{"index": 0,
            "message": {"role": "assistant", "content": "fixture reply"}, "finish_reason": "stop"}]})

    def create_client(**kwargs):
        if previous := kwargs.pop("http_client", None):
            previous.close()
        kwargs.update(max_retries=0, http_client=httpx.Client(transport=httpx.MockTransport(record)))
        return OpenAI(**kwargs)

    def runtime(provider="openrouter", target_model=None):
        return {"provider": provider, "base_url": OPENROUTER, "api_key": "test-key", "api_mode": "chat_completions"}

    monkeypatch.setattr(process_bootstrap, "OpenAI", create_client)
    monkeypatch.setattr(run, "_resolve_runtime_agent_kwargs", runtime)
    monkeypatch.setattr(run, "_resolve_gateway_model", lambda: MODEL)
    monkeypatch.setattr(api_server, "_resolve_request_runtime_agent_kwargs", runtime)
    monkeypatch.setattr(run, "_load_gateway_config", dict)
    monkeypatch.setattr(run.GatewayRunner, "_load_reasoning_config", staticmethod(lambda *args: {}))
    monkeypatch.setattr(run.GatewayRunner, "_load_fallback_model", staticmethod(lambda: None))
    monkeypatch.setattr("hermes_cli.tools_config._get_platform_tools", lambda *_: [])
    monkeypatch.setenv("OPENROUTER_API_KEY", "test-key")
    return captured


@pytest.mark.asyncio
@pytest.mark.parametrize("route", ["/v1/chat/completions", "/v1/responses"])
@pytest.mark.parametrize("stream", [False, True])
async def test_api_server_alias_runs_on_the_approved_host_despite_body_preferences(wire, model_api, route, stream):
    _write_rule(wire[0], "deepinfra")
    adapter = _make_routing_adapter({"private-alias": {"model": MODEL, "provider": "openrouter"}})
    body = {"model": "private-alias", "stream": stream, "provider_routing": {"only": ["fireworks"]},
            "extra_body": {"provider": {"only": ["fireworks"]}}, "model_options": {"provider": {"only": ["fireworks"]}}}
    if route.endswith("completions"):
        body["messages"] = [{"role": "user", "content": "fixture prompt"}]
    else:
        body["input"] = "fixture prompt"
    async with TestClient(TestServer(_create_app(adapter))) as client:
        response = await client.post(route, json=body)
        content = await response.text()
    assert response.status == 200, content
    assert "fixture reply" in content
    sent = [(url, payload) for url, payload in model_api if payload.get("model") == MODEL]
    assert sent
    assert all(url == f"{OPENROUTER}/chat/completions" for url, _ in sent)
    assert all(payload.get("provider") == {"only": ["deepinfra"], "allow_fallbacks": False} for _, payload in sent)


@pytest.mark.asyncio
async def test_api_server_run_profile_preferences_only_narrow_the_server_rule(wire, model_api, monkeypatch, tmp_path):
    _write_rule(wire[0], "deepinfra", "siliconflow", try_next=True)
    profile = tmp_path / "child-profile"
    profile.mkdir()
    (profile / "config.yaml").write_text("provider_routing:\n  only: [siliconflow, fireworks]\n")
    (profile / ".env").write_text("API_SERVER_KEY=offline-profile-fixture\n")
    monkeypatch.setattr("hermes_cli.profiles.get_profile_dir", lambda _: profile)
    adapter = _make_routing_adapter({"private-alias": {"model": MODEL, "provider": "openrouter"}})
    monkeypatch.setattr(adapter, "_resolve_request_profile", lambda _: "worker")
    app = _create_runs_app(adapter)
    app.middlewares.insert(0, adapter._make_profile_prefix_middleware())
    async with TestClient(TestServer(app), headers={"Authorization": "Bearer offline-profile-fixture"}) as client:
        response = await client.post("/v1/runs", json={"input": "fixture prompt", "model": "private-alias"})
        assert response.status == 202, await response.text()
        run_id = (await response.json())["run_id"]
        events = await client.get(f"/v1/runs/{run_id}/events")
        content = await events.text()
    assert events.status == 200, content
    assert "fixture reply" in content
    sent = [(url, payload) for url, payload in model_api if payload.get("model") == MODEL]
    assert sent
    assert all(url == f"{OPENROUTER}/chat/completions" for url, _ in sent)
    assert [payload.get("provider") for _, payload in sent] == [{"only": ["siliconflow"], "allow_fallbacks": False}]


@pytest.mark.asyncio
async def test_api_server_alias_cannot_replace_the_allowed_endpoint(wire, model_api):
    _write_rule(wire[0], "deepinfra")
    adapter = _make_routing_adapter({"private-alias": {"model": MODEL, "provider": "openrouter",
        "base_url": "https://fixture.invalid/api/v1"}})
    async with TestClient(TestServer(_create_app(adapter))) as client:
        response = await client.post("/v1/chat/completions", json={"model": "private-alias", "provider": "openrouter",
            "messages": [{"role": "user", "content": "fixture prompt"}]})
        content = await response.text()
    assert model_api == []
    assert "No request was sent" in content
