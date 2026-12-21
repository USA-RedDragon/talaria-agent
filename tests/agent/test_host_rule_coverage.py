import importlib
from contextlib import nullcontext
from io import BytesIO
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


@pytest.mark.parametrize("spelling", [f"{MODEL}:nitro", f"{MODEL}:floor", f"openrouter:{MODEL}", f"openrouter/{MODEL}"])
def test_openrouter_spelling_cannot_escape_a_rule_bound_only_to_a_direct_host(wire, spelling):
    store, captured, _ = wire
    store.write("direct-release", {"targets": [{"connection_id": "deepinfra", "model": MODEL,
        "selector": None}], "try_next": False, "formats": []}, expected_revision=0)
    try:
        _send(wire, {}, model=spelling)
    except HostRoutingError:
        pass
    assert captured == []


def test_known_local_connection_does_not_treat_an_ollama_tag_as_openrouter_routing(wire):
    store, captured, _ = wire
    _write_rule(store, "deepinfra")
    _send(wire, {}, model=f"{MODEL}:nitro", provider="custom", endpoint="http://127.0.0.1:11434/v1")
    assert captured[0][1]["model"] == f"{MODEL}:nitro"
    assert "provider" not in captured[0][1]


@pytest.mark.parametrize("alias", ["fixture-alias", "FIXTURE-ALIAS"])
def test_unresolved_configured_alias_cannot_escape_its_release_rule(wire, monkeypatch, alias):
    store, captured, _ = wire
    _write_rule(store, "deepinfra")
    monkeypatch.setattr("hermes_cli.config.load_config_readonly", lambda: {
        "model_aliases": {"fixture-alias": {"model": MODEL, "provider": "openrouter"}},
    })
    try:
        _send(wire, {}, model=alias)
    except HostRoutingError:
        pass
    assert captured == []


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


@pytest.mark.parametrize(("backend", "edit"), [("meta-ai", False), ("openai", False), ("openai", True),
    ("openai-codex", False), ("openai-codex", True), ("krea", False), ("xai", False), ("xai", True)])
def test_opaque_image_backend_refuses_the_actual_provider_model(wire, monkeypatch, backend, edit):
    lb = importlib.import_module(f"plugins.image_gen.{backend}")
    store, captured, transport = wire
    model = lb.API_MODEL if backend == "openai-codex" else MODEL
    store.write("image-release", {"targets": [{"connection_id": "openrouter", "model": model,
        "selector": "deepinfra"}], "try_next": False, "formats": []}, expected_revision=0)

    def record(request):
        captured.append((str(request.url), request.content))
        return httpx.Response(200, json={"data": []})

    def client(**kwargs):
        if previous := kwargs.pop("http_client", None):
            previous.close()
        kwargs.update(max_retries=0, http_client=httpx.Client(transport=httpx.MockTransport(record)))
        return OpenAI(**kwargs)

    endpoint = "https://fixture.invalid/v1"
    if backend == "meta-ai":
        monkeypatch.setattr(lb, "_resolve_api_key", lambda: "test-key")
        monkeypatch.setattr(lb, "_resolve_model", lambda *_: (model, {}))
        monkeypatch.setattr(lb, "import_openai", lambda *_: (SimpleNamespace(OpenAI=client), None))
        provider = lb.MetaImageGenProvider()
    elif backend == "openai":
        monkeypatch.setattr(lb, "_resolve_endpoint", lambda: (endpoint, "test-key"))
        monkeypatch.setattr(lb, "_resolve_model", lambda: ("configured-tier", {"api_model": model, "quality": None}))
        monkeypatch.setattr(lb, "import_openai", lambda *_: (SimpleNamespace(OpenAI=client), None))
        monkeypatch.setattr(lb, "_named_bytes_io", lambda _: BytesIO(b"synthetic"))
        provider = lb.OpenAIImageGenProvider()
    elif backend == "openai-codex":
        http_client = httpx.Client
        monkeypatch.setattr(lb, "_read_codex_credential", lambda: ("test-key", endpoint))
        monkeypatch.setattr(lb, "_normalize_input_images", lambda *args: [{"image_url": "fixture"}] if edit else [])
        monkeypatch.setattr(httpx, "Client", lambda **kw: http_client(**kw, transport=transport))
        provider = lb.OpenAICodexImageGenProvider()
    elif backend == "krea":
        monkeypatch.setattr(lb, "_resolve_managed_krea_gateway", lambda: None)
        monkeypatch.setattr(lb, "get_secret", lambda *_: "test-key")
        monkeypatch.setattr(lb, "_resolve_model", lambda *_: (model, {"path": "fixture"}))

        def submit(base, _key, path, payload, *_):
            captured.append((base + path, payload))
            return None, {"error_type": "fixture"}

        monkeypatch.setattr(lb, "_submit_job", submit)
        provider = lb.KreaImageGenProvider()
    else:
        monkeypatch.setattr(lb, "resolve_xai_http_credentials", lambda: {"api_key": "test-key"})
        monkeypatch.setattr(lb, "_resolve_model", lambda *_: (model, {}))
        monkeypatch.setattr(lb, "_resolve_edit_model", lambda *_: model)
        monkeypatch.setattr(lb, "_check_source_images", lambda *_: None)
        monkeypatch.setattr(lb, "_xai_image_field", lambda _: {"url": "fixture"})

        def post(url, *, payload, **_):
            captured.append((url, payload))
            return {"data": []}, None

        monkeypatch.setattr(lb, "post_json", post)
        provider = lb.XAIImageGenProvider()
    result = provider.generate("private input", **({"image_url": "https://source.invalid/image.png"} if edit else {}))
    assert captured == []
    assert result["error_type"] == "host_rule_refused"


@pytest.mark.parametrize("operation", ["generation", "editing", "editing-from-base-rule", "upscale"])
@pytest.mark.parametrize("managed", [False, True])
def test_fal_model_submit_refuses_before_direct_or_managed_queue(wire, monkeypatch, operation, managed):
    from tools import image_generation_tool as images

    store, captured, _ = wire
    default_model = "fal-ai/flux-2/klein/9b"
    edit_model = images.FAL_MODELS[default_model]["edit_endpoint"]
    model = {"generation": default_model, "editing": edit_model, "editing-from-base-rule": default_model,
             "upscale": images.UPSCALER_MODEL}[operation]
    endpoint = edit_model if operation == "editing-from-base-rule" else model
    store.write("fal-release", {"targets": [{"connection_id": "openrouter", "model": model,
        "selector": "deepinfra"}], "try_next": False, "formats": []}, expected_revision=0)
    monkeypatch.setattr(images, "_load_fal_client", lambda: None)
    monkeypatch.setattr(images, "_resolve_managed_fal_gateway", lambda: object() if managed else None)

    def submit(endpoint, *, arguments, headers):
        captured.append((endpoint, arguments))

    client = SimpleNamespace(submit=submit)
    monkeypatch.setattr(images, "direct_fal_client", lambda _: client)
    monkeypatch.setattr(images, "_get_managed_fal_client", lambda _: client)
    try:
        images._submit_fal_request(endpoint, {"prompt": "private input"})
    except HostRoutingError:
        pass
    assert captured == []


@pytest.mark.asyncio
@pytest.mark.parametrize("backend", ["deepinfra", "openrouter", "xai-generations", "xai-edits", "xai-extensions", "fal"])
async def test_video_inference_refuses_ruled_model(wire, monkeypatch, backend):
    store, captured, transport = wire
    _write_rule(store, "deepinfra")
    endpoint = "https://fixture.invalid/v1"
    if backend == "deepinfra":
        import openai
        from agent import process_bootstrap
        from plugins.video_gen.deepinfra import DeepInfraVideoGenProvider

        monkeypatch.setattr(DeepInfraVideoGenProvider, "_api_key", lambda self: "test-key")
        monkeypatch.setattr(DeepInfraVideoGenProvider, "_base_url", lambda self: endpoint)
        monkeypatch.setattr(process_bootstrap, "build_keepalive_http_client", lambda _: None)

        def record(request):
            captured.append((str(request.url), request.content))
            return httpx.Response(400, json={"error": "fixture"})

        monkeypatch.setattr(openai, "OpenAI", lambda **kw: OpenAI(**kw, max_retries=0,
            http_client=httpx.Client(transport=httpx.MockTransport(record))))
        result = DeepInfraVideoGenProvider().generate("private input", model=MODEL)
    elif backend == "openrouter":
        from plugins.video_gen.openrouter import OpenRouterVideoGenProvider

        provider = OpenRouterVideoGenProvider()
        monkeypatch.setattr(provider, "_credentials", lambda: ("test-key", endpoint))
        monkeypatch.setattr(provider, "_entry", lambda *_: {})
        with httpx.Client(transport=transport) as client:
            monkeypatch.setattr(provider, "_session", lambda: client)
            result = provider.generate("private input", model=MODEL)
    elif backend.startswith("xai-"):
        from plugins.video_gen.xai import _submit_xai_video_payload

        async def record(request):
            await transport.handle_async_request(request)
            return httpx.Response(400, json={"error": "fixture"})

        client = httpx.AsyncClient(transport=httpx.MockTransport(record))
        monkeypatch.setattr(httpx, "AsyncClient", lambda **_: client)
        result = await _submit_xai_video_payload("test-key", endpoint, backend.removeprefix("xai-"),
            {"model": MODEL, "prompt": "private input"}, modality="text", operation="generate",
            aspect_ratio="16:9", duration=5)
        await client.aclose()
    else:
        from plugins.video_gen import fal
        from tools import fal_common

        def submit(endpoint, *, arguments, headers):
            captured.append((endpoint, arguments))

        monkeypatch.setattr(fal, "_load_fal_client", lambda: None)
        monkeypatch.setattr(fal, "_resolve_managed_fal_video_gateway", lambda: None)
        monkeypatch.setattr(fal_common, "direct_fal_client", lambda _: SimpleNamespace(submit=submit))
        try:
            fal._submit_fal_video_request(MODEL, {"prompt": "private input"})
        except HostRoutingError as exc:
            result = {"error_type": "host_rule_refused", "error": str(exc)}
        else:
            result = {}
    assert captured == []
    assert result["error_type"] == "host_rule_refused"


def test_live_webrtc_session_cannot_send_history_to_an_unconverted_model(wire, monkeypatch):
    from tools import voice_live

    store, captured, _ = wire
    _write_rule(store, "deepinfra")
    monkeypatch.setattr(voice_live, "_resolve_credentials", lambda _: ("test-key", "https://fixture.invalid"))
    monkeypatch.setattr(voice_live, "_live_section", lambda *_: {"model": MODEL})

    def send(req, **_):
        captured.append((req.full_url, req.data))
        return nullcontext(BytesIO(b"{}"))

    monkeypatch.setattr(voice_live.urllib.request, "urlopen", send)
    try:
        voice_live.create_webrtc_session("fixture offer", [{"role": "user", "content": "private history"}])
    except HostRoutingError:
        pass
    assert captured == []


def test_xai_web_provider_refuses_before_sending_a_ruled_search_query(wire, monkeypatch):
    from plugins.web.xai import provider

    store, captured, transport = wire
    _write_rule(store, "deepinfra")
    monkeypatch.setattr(provider, "resolve_xai_http_credentials", lambda: {"api_key": "test-key"})
    monkeypatch.setattr(provider, "_load_xai_web_config", lambda: {"model": MODEL})
    with httpx.Client(transport=transport) as client:
        monkeypatch.setattr(httpx, "post", client.post)
        result = provider.XAIWebSearchProvider().search("private search")
    assert captured == []
    assert "No request was sent" in result["error"]
