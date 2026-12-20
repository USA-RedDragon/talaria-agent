from types import SimpleNamespace

import httpx
import pytest
from openai import OpenAI

from agent.host_routing.base import HostRuleUnsupported, NoEligibleHost
from tests.agent.test_model_host_routing import MODEL, OPENROUTER, _write_rule, wire


def test_primary_auth_resolution_does_not_swap_the_ruled_release(wire, monkeypatch):
    from hermes_cli import runtime_provider
    from hermes_cli.auth import AuthError

    store, captured, _ = wire
    _write_rule(store, "deepinfra")
    attempts = []

    def resolve(**kwargs):
        attempts.append(kwargs["target_model"])
        if kwargs["target_model"] == MODEL:
            raise AuthError("no primary credential", provider="openrouter")
        return {"provider": kwargs["requested"]}

    monkeypatch.setattr(runtime_provider, "resolve_runtime_provider", resolve)
    with pytest.raises(NoEligibleHost):
        runtime_provider.resolve_runtime_with_fallback({
            "fallback_providers": [{"provider": "deepinfra", "model": "unrelated/backup"}],
        }, requested="openrouter", target_model=MODEL)
    assert attempts == [MODEL]
    assert captured == []


def test_context_cache_warm_refuses_an_unconverted_rule_before_replay(wire):
    from agent.prompt_cache_lifecycle.warmer import PromptCacheWarmer

    store, captured, transport = wire
    _write_rule(store, "deepinfra")
    warmer = object.__new__(PromptCacheWarmer)
    warmer._with_aux_hooks = lambda run, client, kwargs, send: send()
    with OpenAI(api_key="test-key", base_url=OPENROUTER,
                http_client=httpx.Client(transport=transport)) as client:
        run = SimpleNamespace(client=client, model=MODEL, api_mode="chat_completions",
            api_kwargs={"model": MODEL, "messages": [{"role": "user", "content": "private history"}]})
        with pytest.raises(HostRuleUnsupported, match="No request was sent"):
            warmer._send(run)
    assert captured == []


def test_codex_app_server_refuses_before_starting_an_opaque_thread(wire):
    from agent.transports.codex_app_server_session import CodexAppServerSession

    store, captured, _ = wire
    _write_rule(store, "deepinfra")
    session = CodexAppServerSession(model=MODEL)
    session._start_for = lambda _res: captured.append("thread started") or False
    with pytest.raises(HostRuleUnsupported, match="No request was sent"):
        session.run_turn("private content")
    assert captured == []


def test_stream_drop_after_a_ruled_dispatch_does_not_enter_recovery(wire):
    from agent.chat_completion_helpers import _StreamingCall

    store, captured, _ = wire
    _write_rule(store, "deepinfra", "siliconflow", try_next=True)
    call = object.__new__(_StreamingCall)
    call.agent = SimpleNamespace(model=MODEL, _is_provider_stream_parse_error=lambda _exc: False)
    call._request_cancelled = {"value": False}
    call._host_rule_attempt = True
    call.result = {}
    call.deltas_were_sent = {"yes": True}
    call._forget_invisible_deltas = lambda _exc: captured.append("legacy stream recovery") or True
    call._as_lifetime_error = lambda exc: exc
    call._retry_after_drop = lambda *_args, **_kw: captured.append("second prompt")
    call._quiet = lambda *_args, **_kwargs: None
    call.first_delta_fired = {"done": True}
    call.agent._warning_presentation_enabled = lambda: False
    call.agent._reset_stream_delivery_tracking = lambda: None
    failure = httpx.ReadError("stream broke after a visible tool fragment")
    assert call._handle_stream_error(failure, attempt=0, max_retries=2) is False
    assert call.result["error"] is failure
    assert captured == []


@pytest.mark.parametrize("state", ["malformed", "truncated_tool", "content_filter"])
def test_ruled_response_failures_do_not_enter_response_replay(monkeypatch, state):
    from agent.turn_response_check import check_api_response

    def replay(*_args, **_kwargs):
        pytest.fail("an already dispatched ruled request entered a replay path")

    agent = SimpleNamespace(quiet_mode=True, verbose_logging=False, thinking_callback=None,
                            _host_routing_attempted=True)
    monkeypatch.setattr("agent.turn_recovery.validate_response_shape", lambda *_: (state == "malformed", []))
    monkeypatch.setattr("agent.turn_usage.note_response_reasoning_tokens", lambda *_: None)
    monkeypatch.setattr("hermes_cli.observability.shared_metrics_harness.record_reply_finish", lambda *_: None)
    monkeypatch.setattr("agent.turn_response_check._derive_finish_reason",
                        lambda *_: "length" if state == "truncated_tool" else state)
    for function in ("retry_invalid_response", "handle_content_policy_refusal", "recover_from_truncation"):
        monkeypatch.setattr(f"agent.turn_response_check.{function}", replay)
    with pytest.raises(RuntimeError, match="allowed host route"):
        check_api_response(agent, response=SimpleNamespace(), _retry=None, thinking_spinner=None,
            messages=[], api_messages=[], api_kwargs={}, active_system_prompt=None, conversation_history=[],
            finish_reason=None, retry_count=0, max_retries=2, compression_attempts=0, max_compression_attempts=0,
            length_continue_retries=0, truncated_response_parts=[], truncated_tool_call_retries=0,
            current_turn_user_idx=0, api_call_count=1, api_request_id="api", api_start_time=0,
            effective_task_id="task", turn_id="turn", _preflight_compression_blocked=False, _last_preflight_pressure=0)


def test_rule_does_not_retry_empty_completion(monkeypatch):
    from agent.turn_empty_response import recover_empty_response

    monkeypatch.setattr("agent.turn_empty_response._partial_stream_reply", lambda _: None)
    monkeypatch.setattr("agent.turn_empty_response._machinery_quiet_exit", lambda *_: False)
    monkeypatch.setattr("agent.turn_empty_response.take_housekeeping_reply_line", lambda _: None)
    monkeypatch.setattr("tools.delegation_inbox.needs_review", lambda _: False)
    agent = SimpleNamespace(_host_routing_attempted=True, _strip_think_blocks=lambda text: text,
                            _persist_session=lambda *_: None, _buffer_diagnostic_status=lambda *_: None)
    verdict = recover_empty_response(agent, SimpleNamespace(), None, "stop", final_response="",
        messages=[{"role": "tool", "content": "completed action"}], api_messages=[], conversation_history=[],
        active_system_prompt=None, api_call_count=1, turn_exit_reason=None, preflight_compression_blocked=False)
    assert verdict.action == "return"
    assert verdict.result["failure_retryable"] is False
    assert verdict.result["failure_reason"] == "allowed_host_attempt_failed"


def test_main_route_error_never_enters_credential_or_model_recovery(wire, monkeypatch):
    from agent.turn_api_error import handle_api_error

    store, captured, _ = wire
    _write_rule(store, "deepinfra")
    agent = SimpleNamespace(model=MODEL, thinking_callback=None, _host_routing_attempted=True,
        _persist_session=lambda *_: None)
    monkeypatch.setattr("agent.turn_api_error.recover_before_classification",
        lambda *_args, **_kwargs: pytest.fail("ruled request reached legacy recovery"))
    verdict = handle_api_error(agent, api_error=httpx.ReadError("connection failed"), _retry=None,
        thinking_spinner=None, messages=[], api_messages=[], api_kwargs={"model": MODEL},
        system_message="", active_system_prompt="", conversation_history=[], approx_tokens=0, retry_count=0,
        max_retries=2, compression_attempts=0, max_compression_attempts=2, api_call_count=1,
        api_request_id="call-1", api_start_time=0, effective_task_id="task-1", turn_id="turn-1")
    assert verdict.action == "return"
    assert verdict.result["failure_retryable"] is False
    assert "No other model or connection was tried" in verdict.result["error"]
    assert captured == []


def test_auxiliary_error_after_ruled_dispatch_is_not_replayed_or_rerouted(wire, monkeypatch):
    from openai import APIStatusError
    from agent.auxiliary_client import call_llm

    store, captured, _ = wire
    _write_rule(store, "deepinfra")

    def upstream(request):
        captured.append(str(request.url))
        return httpx.Response(503, json={"error": {"message": "unavailable"}})

    with OpenAI(api_key="test-key", base_url=OPENROUTER, max_retries=0,
                http_client=httpx.Client(transport=httpx.MockTransport(upstream))) as client:
        monkeypatch.setattr("agent.auxiliary_client._get_cached_client", lambda *_args, **_kwargs: (client, MODEL))
        monkeypatch.setattr("agent.auxiliary_client._should_retry_same_provider",
            lambda *_args, **_kwargs: pytest.fail("ruled auxiliary request was retried"))
        monkeypatch.setattr("agent.auxiliary_client._start_recovery_ladder",
            lambda *_args, **_kwargs: pytest.fail("ruled auxiliary request entered fallback"))
        with pytest.raises(APIStatusError):
            call_llm(provider="openrouter", model=MODEL, messages=[{"role": "user", "content": "private"}])
    assert captured == [f"{OPENROUTER}/chat/completions"]


def test_managed_child_binds_host_rules_to_launch_home_not_its_profile(wire, monkeypatch, tmp_path):
    from agent.host_routing.policy import has_host_rule
    from agent.managed_worker import bootstrap_host_rule_scope

    store, _, _ = wire
    _write_rule(store, "deepinfra")
    child = tmp_path / "profiles" / "child"
    child.mkdir(parents=True)
    monkeypatch.setenv("HERMES_HOME", str(child))
    assert not has_host_rule(MODEL)
    with bootstrap_host_rule_scope({"host_rules_home": str(tmp_path)}):
        assert has_host_rule(MODEL)
    assert not has_host_rule(MODEL)


def test_anthropic_helper_cannot_bypass_a_rule_by_calling_the_sdk_directly(wire):
    from agent.anthropic_adapter import create_anthropic_message

    store, captured, _ = wire
    _write_rule(store, "deepinfra")
    client = SimpleNamespace(messages=SimpleNamespace(create=lambda **_kw: captured.append("network")))
    with pytest.raises(HostRuleUnsupported):
        create_anthropic_message(client, {"model": MODEL, "messages": []}, prefer_stream=False)
    assert captured == []


def test_bedrock_helper_cannot_bypass_a_rule_by_calling_converse_directly(wire, monkeypatch):
    from agent.bedrock_adapter import call_converse

    store, captured, _ = wire
    _write_rule(store, "deepinfra")
    monkeypatch.setattr("agent.bedrock_adapter._get_bedrock_runtime_client", lambda *_args: SimpleNamespace(
        converse=lambda **_kw: captured.append("network") or {"output": {"message": {"content": []}}}))
    with pytest.raises(HostRuleUnsupported):
        call_converse("us-east-1", MODEL, [{"role": "user", "content": "private"}])
    assert captured == []


def test_trajectory_summary_does_not_call_an_unconverted_client(wire):
    from trajectory_compressor import TrajectoryCompressor

    store, captured, _ = wire
    _write_rule(store, "deepinfra")
    compressor = object.__new__(TrajectoryCompressor)
    compressor.config = SimpleNamespace(max_retries=1)
    compressor._summary_prompt = lambda content: content
    compressor._summary_request = lambda _content: (None, {"model": MODEL, "messages": []})
    compressor._finish_summary = lambda _resp: "summary"
    compressor.client = SimpleNamespace(chat=SimpleNamespace(completions=SimpleNamespace(
        create=lambda **_kw: captured.append("network"))))
    with pytest.raises(HostRuleUnsupported):
        compressor._generate_summary("private", SimpleNamespace(summarization_api_calls=0))
    assert captured == []


@pytest.mark.parametrize("scenario", ["auto", "auth_error"])
def test_absent_host_rules_do_not_probe_local_models_before_legacy_resolution(tmp_path, monkeypatch, scenario):
    from hermes_cli import runtime_provider
    from hermes_cli.auth import AuthError

    monkeypatch.setenv("HERMES_HOME", str(tmp_path))
    monkeypatch.setattr(runtime_provider, "load_config", lambda: {"model": {"base_url": "http://localhost:11434"}})
    probes = []
    monkeypatch.setattr(runtime_provider, "_auto_detect_local_model", lambda url: probes.append(url))

    def fail(*args, **kwargs):
        raise AuthError("no credential", provider="openrouter")

    if scenario == "auto":
        monkeypatch.setattr(runtime_provider, "_ladder_rungs", fail)
        with pytest.raises(AuthError):
            runtime_provider.resolve_runtime_provider(requested="auto")
    else:
        monkeypatch.setattr(runtime_provider, "resolve_runtime_provider", fail)
        with pytest.raises(AuthError):
            runtime_provider.resolve_runtime_with_fallback({}, requested="openrouter")
    assert probes == []


def test_auto_chooses_first_eligible_approved_connection_before_disclosure(wire, monkeypatch):
    from hermes_cli import runtime_provider

    store, _, _ = wire
    store.write("release-1", {
        "targets": [
            {"connection_id": "deepinfra", "model": MODEL, "selector": None},
            {"connection_id": "openrouter", "model": MODEL, "selector": "deepinfra"},
        ], "try_next": True, "formats": [],
    }, expected_revision=0)
    attempts = []

    def ladder(provider, _key, _url, model):
        attempts.append((provider, model))
        assert provider != "auto", "legacy auto can pick an unapproved connection"
        endpoint = "https://api.deepinfra.com/v1/openai" if provider == "deepinfra" else OPENROUTER
        yield {"provider": provider, "api_mode": "chat_completions", "base_url": endpoint, "api_key": "fixture"}

    monkeypatch.setattr(runtime_provider, "_ladder_rungs", ladder)
    monkeypatch.setattr(runtime_provider, "_get_model_config", dict)
    runtime = runtime_provider.resolve_runtime_provider(requested="auto", target_model=MODEL)
    assert runtime["provider"] == "deepinfra"
    assert attempts == [("deepinfra", MODEL)]
    attempts.clear()
    runtime = runtime_provider.resolve_runtime_provider(requested="openrouter", target_model=MODEL)
    assert runtime["provider"] == "openrouter"
    assert attempts == [("openrouter", MODEL)]


def test_gateway_opaque_proxy_refuses_ruled_model_before_sending(wire):
    import asyncio
    from gateway.run_turn import GatewayTurnMixin

    store, captured, _ = wire
    _write_rule(store, "deepinfra")
    runner = SimpleNamespace(_get_proxy_url=lambda: captured.append("proxy considered"),
                             _proxy_error_result=GatewayTurnMixin._proxy_error_result)
    answer = asyncio.run(GatewayTurnMixin._run_agent_via_proxy(runner, "private", "", [], None, "sid"))
    assert "No request was sent" in answer["final_response"]
    assert captured == []
