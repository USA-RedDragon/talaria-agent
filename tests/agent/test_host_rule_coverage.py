from types import SimpleNamespace

import httpx
from openai import OpenAI
import pytest

from agent.host_routing.base import HostRoutingError
from tests.agent.test_model_host_routing import MODEL, _send, _write_rule, wire


@pytest.mark.parametrize("spelling", [MODEL.upper(), f"{MODEL}:nitro", f"{MODEL}:floor", f"openrouter:{MODEL}",
                                     f"openrouter/{MODEL}"])
def test_unverified_openrouter_routing_spellings_cannot_bypass_a_rule(wire, spelling):
    store, captured, _ = wire
    _write_rule(store, "deepinfra")
    try:
        _send(wire, {}, model=spelling)
    except HostRoutingError:
        pass
    assert captured == []


@pytest.mark.parametrize("suffix", ["free", "batch", "thinking", "extended"])
def test_distinct_sku_is_not_joined_by_stripping_its_suffix(wire, suffix):
    store, captured, _ = wire
    _write_rule(store, "deepinfra")
    _send(wire, {}, model=f"{MODEL}:{suffix}")
    assert captured[0][1]["model"] == f"{MODEL}:{suffix}"
    assert "provider" not in captured[0][1]


def test_deepinfra_image_api_refuses_ruled_model(wire, monkeypatch):
    from plugins.image_gen import deepinfra

    store, captured, transport = wire
    _write_rule(store, "deepinfra")
    monkeypatch.setattr(deepinfra, "get_secret", lambda *_: "test-key")
    monkeypatch.setattr(deepinfra, "_live_models", lambda: [{"id": MODEL}])

    def client(**kwargs):
        return OpenAI(**kwargs, max_retries=0, http_client=httpx.Client(transport=transport))

    monkeypatch.setattr(deepinfra, "import_openai", lambda *_: (SimpleNamespace(OpenAI=client), None))
    result = deepinfra.DeepInfraImageGenProvider().generate("private input")
    assert captured == []
    assert result["error_type"] == "host_rule_refused"


@pytest.mark.asyncio
@pytest.mark.parametrize("mode", ["chat_completions", "anthropic_messages", "codex_responses"])
async def test_dashboard_transport_probe_refuses_ruled_model(wire, mode):
    from hermes_cli.web_routers.config_env import _probe_transport_route

    store, captured, transport = wire
    _write_rule(store, "deepinfra")
    async with httpx.AsyncClient(transport=transport) as client:
        result = await _probe_transport_route(client, "https://fixture.invalid", mode, MODEL, {})
    assert captured == []
    assert "No request was sent" in result


@pytest.mark.parametrize("probe", ["ollama", "local-llama", "zai", "gemini", "azure"])
def test_advisory_model_probes_do_not_send_ruled_models(wire, monkeypatch, probe):
    store, captured, transport = wire
    model = "probe" if probe == "azure" else MODEL
    store.write("probe-release", {"targets": [{"connection_id": "openrouter", "model": model,
        "selector": "deepinfra"}], "try_next": False, "formats": []}, expected_revision=0)
    url = "https://fixture.invalid"
    client = httpx.Client(transport=transport)
    with client:
        if probe == "ollama":
            from agent import model_metadata

            monkeypatch.setattr(model_metadata, "_ollama_loaded_context", lambda *_: None)
            assert model_metadata._ollama_served_context(client, url, model, {}) == 4096
        elif probe == "local-llama":
            from hermes_cli.local_runtime.supervisor import LlamaServerSupervisor

            supervisor = object.__new__(LlamaServerSupervisor)

            def fake_request(path, body, **_):
                captured.append((path, body))
                return {"choices": [{"message": {"content": "ready"}}]}

            supervisor._request = fake_request
            supervisor.touch_generate(model)
        elif probe == "zai":
            from hermes_cli import auth_zai_kimi

            monkeypatch.setattr(auth_zai_kimi.httpx, "post", client.post)
            auth_zai_kimi._probe_single_zai_endpoint("test-key", ("fixture", url, [model], "Fixture"), 1)
        elif probe == "gemini":
            from plugins.model_providers.google import native_adapter

            from contextlib import nullcontext

            monkeypatch.setattr(native_adapter.httpx, "Client", lambda **_: nullcontext(client))
            native_adapter.probe_gemini_tier("test-key", url, model=model)
        else:
            from hermes_cli import azure_detect

            def send(req, **_):
                captured.append((req.full_url, req.data))
                return SimpleNamespace(status=200)

            monkeypatch.setattr(azure_detect, "open_credentialed_url", send)
            azure_detect._probe_anthropic_messages(url, "test-key")
    assert captured == []
