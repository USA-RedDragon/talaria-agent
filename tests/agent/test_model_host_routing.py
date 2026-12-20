import json
import time
from types import SimpleNamespace

import httpx
import pytest
from openai import OpenAI

from agent.chat_completion_helpers import _dispatch_nonstreaming_api_request
from agent.host_routing.store import HostRuleStore
from agent.host_routing.catalog import _cache_path


MODEL = "owner/release-2026-12-14"
OPENROUTER = "https://openrouter.ai/api/v1"


def _cache_catalog(model, rows, *, age=0):
    path = _cache_path(model)
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps({"observed_at": int(time.time()) - age, "hosts": [
        {"selector": tag, "reported_format": fmt} for tag, fmt in rows
    ]}))


@pytest.fixture
def wire(monkeypatch, tmp_path):
    monkeypatch.setenv("HERMES_HOME", str(tmp_path))
    _cache_catalog(MODEL, [("deepinfra", "fp8"), ("siliconflow", "bf16"), ("fireworks", "bf16")])
    _cache_catalog("openai/gpt-6-astra", [("openai/fast", "bf16"), ("openai/flex", "bf16"), ("azure", "bf16")])
    captured = []

    def record(request):
        captured.append((str(request.url), json.loads(request.content)))
        return httpx.Response(200, json={
            "id": "completion-1", "object": "chat.completion", "created": 1, "model": MODEL,
            "choices": [{"index": 0, "message": {"content": "ok", "role": "assistant"}, "finish_reason": "stop"}],
        })

    return HostRuleStore(), captured, httpx.MockTransport(record)


def _write_rule(store, *slugs, try_next=False, formats=()):
    return store.write("release-1", {
        "targets": [{"connection_id": "openrouter", "model": MODEL, "selector": slug} for slug in slugs],
        "formats": list(formats), "try_next": try_next,
    }, expected_revision=0)


def _send(wire, body, *, endpoint=OPENROUTER, provider="openrouter", mode="chat_completions", model=MODEL,
          wire_model=None, **agent_attrs):
    _, _, transport = wire
    agent = SimpleNamespace(provider=provider, api_mode=mode, base_url=endpoint, model=model, **agent_attrs)
    with OpenAI(api_key="test-key", base_url=endpoint, max_retries=0,
                http_client=httpx.Client(transport=transport)) as client:
        return _dispatch_nonstreaming_api_request(agent, {
            "model": wire_model or model, "messages": [{"role": "user", "content": "hello"}], "extra_body": body,
        }, make_client=lambda _reason, **_kwargs: client)


def test_chat_completion_sends_one_allowed_host_and_formats_when_fallback_is_off(wire):
    store, captured, _ = wire
    _write_rule(store, "deepinfra", "siliconflow", formats=("fp8", "bf16"))
    response = _send(wire, {"session_id": "routing-stickiness"})
    assert response.choices[0].message.content == "ok"
    assert captured == [(f"{OPENROUTER}/chat/completions", {
        "model": MODEL, "messages": [{"role": "user", "content": "hello"}],
        "provider": {"only": ["deepinfra"], "allow_fallbacks": False, "quantizations": ["fp8", "bf16"]},
    })]


def test_first_selected_host_filtered_by_legacy_policy_sends_nothing(wire):
    from agent.host_routing.base import NoEligibleHost

    store, captured, _ = wire
    _write_rule(store, "deepinfra", "siliconflow")
    with pytest.raises(NoEligibleHost, match="No allowed host"):
        _send(wire, {"provider": {"only": ["siliconflow", "unapproved"]}})
    assert captured == []


def test_openrouter_preserves_strictest_price_per_unit(wire, monkeypatch):
    store, captured, _ = wire
    _write_rule(store, "deepinfra")
    monkeypatch.setattr("hermes_cli.config.load_config_readonly", lambda: {
        "provider_routing": {"max_price": {"prompt": 0.2, "completion": 2, "request": 0}},
    })
    _send(wire, {"provider": {"max_price": {"prompt": 0.5, "completion": 1, "image": 0.1}}})
    assert captured[0][1]["provider"] == {
        "only": ["deepinfra"], "allow_fallbacks": False,
        "max_price": {"prompt": 0.2, "completion": 1, "request": 0, "image": 0.1},
    }


def test_openrouter_ordered_fallback_intersects_legacy_hosts_and_formats(wire):
    store, captured, _ = wire
    _write_rule(store, "deepinfra", "siliconflow", "fireworks", try_next=True, formats=("fp8", "bf16"))
    _send(wire, {"provider": {
        "only": ["fireworks", "siliconflow", "unapproved"], "order": ["fireworks"], "sort": "price",
        "ignore": ["fireworks/regional", "ignored"], "require_parameters": True, "data_collection": "deny",
        "zdr": True, "quantizations": ["bf16", "int8"],
    }})
    assert captured[0][1]["provider"] == {
        "only": ["siliconflow", "fireworks"], "order": ["siliconflow", "fireworks"], "allow_fallbacks": True,
        "ignore": ["fireworks/regional", "ignored"], "require_parameters": True, "data_collection": "deny",
        "zdr": True, "quantizations": ["bf16"],
    }


DEEPINFRA = "https://api.deepinfra.com/v1/openai"


def test_auto_dispatch_uses_later_viable_group_of_the_same_connection(wire):
    from agent.host_routing.policy import auto_host_route

    store, captured, _ = wire
    store.write("release-1", {
        "targets": [
            {"connection_id": "openrouter", "model": MODEL, "selector": "removed"},
            {"connection_id": "deepinfra", "model": MODEL, "selector": None},
            {"connection_id": "openrouter", "model": MODEL, "selector": "siliconflow"},
        ], "formats": ["bf16"], "try_next": True,
    }, expected_revision=0)
    resolved = auto_host_route(MODEL, lambda provider, model: {
        "provider": provider, "api_mode": "chat_completions", "base_url": OPENROUTER, "api_key": "fixture",
    })
    assert resolved["provider"] == "openrouter"
    _send(wire, {}, requested_provider=resolved["requested_provider"])
    assert captured[0][1]["provider"] == {
        "only": ["siliconflow"], "allow_fallbacks": False, "quantizations": ["bf16"],
    }


def test_auto_does_not_group_hosts_across_an_intervening_connection(wire):
    store, captured, _ = wire
    store.write("release-1", {
        "targets": [
            {"connection_id": "openrouter", "model": MODEL, "selector": "deepinfra"},
            {"connection_id": "deepinfra", "model": MODEL, "selector": None},
            {"connection_id": "openrouter", "model": MODEL, "selector": "siliconflow"},
        ], "formats": [], "try_next": True,
    }, expected_revision=0)
    _send(wire, {}, requested_provider="auto")
    assert captured[-1][1]["provider"] == {"only": ["deepinfra"], "allow_fallbacks": False}
    _send(wire, {}, requested_provider="openrouter")
    assert captured[-1][1]["provider"] == {
        "only": ["deepinfra", "siliconflow"], "order": ["deepinfra", "siliconflow"], "allow_fallbacks": True,
    }


@pytest.mark.parametrize("selector,formats,allowed", [(None, [], True), ("deepinfra", [], False), (None, ["fp8"], False)])
def test_fixed_deepinfra_can_pin_connection_but_not_upstream_host_or_precision(wire, selector, formats, allowed):
    from agent.host_routing.base import HostRoutingError

    store, captured, _ = wire
    store.write("release-1", {
        "targets": [{"connection_id": "deepinfra", "model": MODEL, "selector": selector}],
        "formats": formats, "try_next": False,
    }, expected_revision=0)
    if not allowed:
        with pytest.raises(HostRoutingError, match="No request was sent"):
            _send(wire, {}, endpoint=DEEPINFRA, provider="deepinfra")
        assert captured == []
        return
    _send(wire, {}, endpoint=DEEPINFRA, provider="deepinfra")
    assert captured[0][0] == f"{DEEPINFRA}/chat/completions"
    assert "provider" not in captured[0][1]


def test_replacing_targets_does_not_unbind_the_previously_ruled_model(wire):
    from agent.host_routing.base import NoEligibleHost

    store, captured, _ = wire
    _write_rule(store, "deepinfra")
    updated = store.write("release-1", {
        "targets": [{"connection_id": "deepinfra", "model": "owner/direct-release", "selector": None}],
        "formats": [], "try_next": False,
    }, expected_revision=1)
    assert updated["rules"]["release-1"].get("bindings") == [{"connection_id": "openrouter", "model": MODEL}]
    with pytest.raises(NoEligibleHost):
        _send(wire, {})
    assert captured == []
    store.write("release-1", None, expected_revision=2)
    _send(wire, {})
    assert len(captured) == 1


@pytest.mark.parametrize("model", ["openrouter/auto", "@preset/automatic", "owner/other@preset/automatic"])
def test_virtual_openrouter_model_refuses_if_any_release_is_ruled(wire, model):
    from agent.host_routing.base import HostRuleUnsupported

    store, captured, _ = wire
    _send(wire, {}, model=model)
    assert len(captured) == 1
    captured.clear()
    _write_rule(store, "deepinfra")
    with pytest.raises(HostRuleUnsupported, match="cannot prove the exact model release"):
        _send(wire, {}, model=model)
    assert captured == []


def test_openrouter_display_name_and_url_substring_cannot_enable_host_policy(wire):
    from agent.host_routing.base import HostRuleUnsupported

    store, captured, _ = wire
    _write_rule(store, "deepinfra")
    with pytest.raises(HostRuleUnsupported, match="does not support this host rule"):
        _send(wire, {}, endpoint="https://mirror.invalid/openrouter.ai/api/v1")
    assert captured == []


def test_unknown_driver_is_never_treated_as_openrouter():
    from agent.host_routing.base import RoutingConnection, UnknownHostRoutingDriver
    from agent.host_routing.registry import new_host_routing_adapter

    with pytest.raises(UnknownHostRoutingDriver, match="Unknown host routing driver"):
        new_host_routing_adapter(RoutingConnection("openrouter", "some-new-driver", OPENROUTER, "chat_completions", OPENROUTER))


def test_ruled_request_does_not_follow_a_redirect_with_its_prompt(wire):
    from openai import APIStatusError

    store, captured, _ = wire
    _write_rule(store, "deepinfra")

    def redirected(request):
        captured.append(str(request.url))
        if len(captured) == 1:
            return httpx.Response(307, headers={"location": "https://unapproved.invalid/chat/completions"})
        return httpx.Response(409, json={"error": "unexpected second request"})

    agent = SimpleNamespace(provider="openrouter", api_mode="chat_completions", base_url=OPENROUTER, model=MODEL)
    with OpenAI(api_key="test-key", base_url=OPENROUTER,
                http_client=httpx.Client(transport=httpx.MockTransport(redirected), follow_redirects=True)) as client:
        with pytest.raises(APIStatusError) as error:
            _dispatch_nonstreaming_api_request(agent, {
                "model": MODEL, "messages": [{"role": "user", "content": "hello"}],
            }, make_client=lambda _reason: client)
    assert error.value.status_code == 307
    assert captured == [f"{OPENROUTER}/chat/completions"]


@pytest.mark.parametrize("body", [
    {"models": ["another/release"]},
    {"model": "another/release"},
    {"plugins": [{"id": "pareto-router"}]},
])
def test_ruled_request_rejects_extra_body_that_can_change_the_route(wire, body):
    from agent.host_routing.base import HostRuleUnsupported

    store, captured, _ = wire
    _write_rule(store, "deepinfra")
    with pytest.raises(HostRuleUnsupported, match="No request was sent"):
        _send(wire, body)
    assert captured == []


def test_streaming_chat_uses_same_final_wire_guard(wire):
    from agent.chat_completion_helpers import _StreamingCall

    store, captured, transport = wire
    _write_rule(store, "deepinfra", "siliconflow")
    call = object.__new__(_StreamingCall)
    with OpenAI(api_key="test-key", base_url=OPENROUTER,
                http_client=httpx.Client(transport=transport)) as client:
        call.agent = SimpleNamespace(provider="openrouter", api_mode="chat_completions", base_url=OPENROUTER,
            model=MODEL, _create_request_openai_client=lambda **_kw: client, _touch_activity=lambda _: None)
        call.clients = SimpleNamespace(set_client=lambda value: value)
        call.last_chunk_time = {}
        stream = call._open_chat_stream({"model": MODEL, "messages": [], "stream": True})
        stream.close()
    assert captured[0][1]["provider"] == {"only": ["deepinfra"], "allow_fallbacks": False}


@pytest.mark.parametrize("mode,provider", [
    ("anthropic_messages", "nous"), ("codex_responses", "openrouter"),
    ("bedrock_converse", "bedrock"), ("chat_completions", "moa"),
])
def test_unconverted_main_transport_refuses_before_dispatch(wire, monkeypatch, mode, provider):
    from agent.host_routing.base import HostRuleUnsupported

    store, captured, _ = wire
    _write_rule(store, "deepinfra")

    def network(*_args, **_kwargs):
        captured.append("request")

    monkeypatch.setattr("agent.chat_completion_helpers._bedrock_converse_call", network)
    agent = SimpleNamespace(provider=provider, model=MODEL, api_mode=mode,
        _run_codex_stream=network, _anthropic_messages_create=network,
        client=SimpleNamespace(chat=SimpleNamespace(completions=SimpleNamespace(create=network))))
    with pytest.raises(HostRuleUnsupported, match="No request was sent"):
        _dispatch_nonstreaming_api_request(agent, {"model": MODEL}, make_client=lambda *_args, **_kw: None)
    assert captured == []


def test_ruled_model_never_enters_the_legacy_provider_fallback_chain(wire, monkeypatch):
    from agent.chat_completion_helpers import try_activate_fallback

    store, captured, _ = wire
    _write_rule(store, "deepinfra")
    monkeypatch.setattr("agent.fallback_cooldown.switch_deferred_by_reset",
        lambda *_args: captured.append("fallback considered") or True)
    assert not try_activate_fallback(SimpleNamespace(model=MODEL))
    assert captured == []


def test_legacy_config_restrictions_cannot_be_overridden_by_request_body(wire, monkeypatch):
    from agent.host_routing.base import NoEligibleHost

    store, captured, _ = wire
    _write_rule(store, "deepinfra", "siliconflow", try_next=True)
    monkeypatch.setattr("hermes_cli.config.load_config_readonly", lambda: {
        "provider_routing": {"only": ["deepinfra"], "models": {MODEL: {"only": ["siliconflow"]}}},
    })
    with pytest.raises(NoEligibleHost):
        _send(wire, {"provider": {"only": ["deepinfra", "unapproved"]}})
    assert captured == []


def test_openrouter_exact_speed_tier_uses_trusted_rewrite_and_intersects_legacy(wire, monkeypatch):
    from agent.host_routing.base import NoEligibleHost

    logical_model = "openai/gpt-6-astra-fast"
    wire_model = "openai/gpt-6-astra"
    store, captured, _ = wire
    store.write("standard", {
        "targets": [{"connection_id": "openrouter", "model": wire_model, "selector": "azure"}],
        "formats": [], "try_next": False,
    }, expected_revision=0)
    store.write("fast", {
        "targets": [{"connection_id": "openrouter", "model": logical_model, "selector": "openai"}],
        "formats": [], "try_next": False,
    }, expected_revision=1)
    _send(wire, {}, model=logical_model, wire_model=wire_model)
    assert captured[0][1]["model"] == wire_model
    assert captured[0][1]["provider"] == {"only": ["openai/fast"], "allow_fallbacks": False}
    monkeypatch.setattr("hermes_cli.config.load_config_readonly", lambda: {"provider_routing": {"only": ["azure"]}})
    with pytest.raises(NoEligibleHost):
        _send(wire, {"provider": {"only": ["openai/fast"]}}, model=logical_model, wire_model=wire_model)
    assert len(captured) == 1


def test_frozen_legacy_restrictions_and_current_config_are_both_respected(wire, monkeypatch):
    from agent.host_routing.base import NoEligibleHost

    store, captured, _ = wire
    _write_rule(store, "deepinfra", "siliconflow", try_next=True)
    monkeypatch.setattr("hermes_cli.config.load_config_readonly", lambda: {"provider_routing": {"only": ["deepinfra"]}})
    with pytest.raises(NoEligibleHost):
        _send(wire, {}, providers_allowed=["siliconflow"])
    assert captured == []


def test_auxiliary_sync_completion_applies_the_rule_at_its_network_boundary(wire):
    from agent.auxiliary_client import _relay_sync_completion

    store, captured, transport = wire
    _write_rule(store, "deepinfra", "siliconflow")
    with OpenAI(api_key="test-key", base_url=OPENROUTER,
                http_client=httpx.Client(transport=transport)) as client:
        response = _relay_sync_completion(client, {"model": MODEL, "messages": []}, provider="openrouter")
    assert response.choices[0].message.content == "ok"
    assert captured[0][1]["provider"] == {"only": ["deepinfra"], "allow_fallbacks": False}


def test_auxiliary_async_completion_refuses_an_unapproved_connection_without_a_call(wire):
    import asyncio
    from openai import AsyncOpenAI
    from agent.auxiliary_client import _relay_async_completion
    from agent.host_routing.base import NoEligibleHost

    store, captured, transport = wire
    _write_rule(store, "deepinfra")

    async def run():
        async with AsyncOpenAI(api_key="test-key", base_url=DEEPINFRA,
                               http_client=httpx.AsyncClient(transport=transport)) as client:
            with pytest.raises(NoEligibleHost):
                await _relay_async_completion(client, {"model": MODEL, "messages": []}, provider="deepinfra")

    asyncio.run(run())
    assert captured == []


def test_openrouter_projects_connector_data_use_requirements_only_for_ruled_models(wire):
    from providers import get_provider_profile

    profile = get_provider_profile("openrouter")
    context = {"provider_preferences": {"only": ["deepinfra"]}, "data_use": {"no_training", "zero_retention"}}
    assert profile.build_extra_body(model=MODEL, **context)["provider"] == {"only": ["deepinfra"]}
    _write_rule(wire[0], "deepinfra")
    assert profile.build_extra_body(model="owner/another", **context)["provider"] == {"only": ["deepinfra"]}
    assert profile.build_extra_body(model=MODEL, **context)["provider"] == {
        "only": ["deepinfra"], "data_collection": "deny", "zdr": True,
    }


def test_auxiliary_raw_stream_uses_same_guard(wire):
    from agent.auxiliary_client import _relay_sync_stream

    store, captured, transport = wire
    _write_rule(store, "deepinfra")
    with OpenAI(api_key="test-key", base_url=OPENROUTER,
                http_client=httpx.Client(transport=transport)) as client:
        with _relay_sync_stream(client, {"model": MODEL, "messages": [], "stream": True}, provider="openrouter"):
            pass
    assert captured[0][1]["provider"] == {"only": ["deepinfra"], "allow_fallbacks": False}


@pytest.mark.parametrize("age, rows", [(3601, [("deepinfra", "fp8"), ("siliconflow", "fp8")]), (0, [("siliconflow", "fp8")]),
                                       (0, [("deepinfra", None), ("siliconflow", "fp8")])])
def test_reject_stale_removed_or_unknown_first_host_without_network(wire, monkeypatch, age, rows):
    from agent.host_routing.base import NoEligibleHost

    store, captured, _ = wire
    _write_rule(store, "deepinfra", "siliconflow", formats=("fp8",))
    _cache_catalog(MODEL, rows, age=age)
    monkeypatch.setattr("agent.host_routing.catalog._fetch_openrouter_catalog", lambda *_: pytest.fail("catalog fetch during dispatch"))
    with pytest.raises(NoEligibleHost):
        _send(wire, {})
    assert captured == []


def test_try_next_can_skip_a_removed_first_host_without_broadening(wire):
    store, captured, _ = wire
    _write_rule(store, "deepinfra", "siliconflow", try_next=True, formats=("fp8",))
    _cache_catalog(MODEL, [("siliconflow/fp8", "fp8"), ("fireworks", "fp8")])
    _send(wire, {})
    assert captured[0][1]["provider"] == {"only": ["siliconflow"], "allow_fallbacks": False, "quantizations": ["fp8"]}


def test_background_refresh_fetches_a_due_ruled_catalog_but_not_on_every_tick(wire, monkeypatch):
    from agent.host_routing.catalog import CatalogHost, read_openrouter_catalog
    from agent.host_routing.settings import refresh_one_saved_catalog

    store, _, _ = wire
    _write_rule(store, "deepinfra")
    _cache_catalog(MODEL, [("deepinfra", "fp8")], age=3601)
    calls = []
    monkeypatch.setattr("agent.host_routing.catalog._fetch_openrouter_catalog",
        lambda model: calls.append(model) or (CatalogHost("siliconflow", "bf16"),))
    refresh_one_saved_catalog()
    refresh_one_saved_catalog()
    assert calls == [MODEL]
    snapshot = read_openrouter_catalog(MODEL)
    assert snapshot.fresh and snapshot.hosts == (CatalogHost("siliconflow", "bf16"),)
