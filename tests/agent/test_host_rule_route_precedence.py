from types import SimpleNamespace

import pytest

from agent.host_routing.base import HostRoutingError
from tests.agent.test_model_host_routing import MODEL, OPENROUTER, _send, _write_rule, wire


def test_slash_model_switch_resolves_configured_alias_before_host_enforcement(wire, monkeypatch, tmp_path):
    from hermes_cli import model_switch

    store, captured, _ = wire
    _write_rule(store, "deepinfra")
    (tmp_path / "config.yaml").write_text(f"model_aliases:\n  fixture-alias:\n    model: {MODEL}\n    provider: openrouter\n")
    monkeypatch.setattr(model_switch, "_DIRECT_ALIAS_IDENTITY", None)
    monkeypatch.setattr(model_switch, "DIRECT_ALIASES", {})
    monkeypatch.setattr(model_switch, "_DIRECT_ALIAS_LOADED", None)
    monkeypatch.setattr("hermes_cli.models_validate.validate_requested_model", lambda *args, **kwargs: {
        "accepted": True, "persist": True, "recognized": True})
    request = model_switch.parse_model_flags_detailed("FIXTURE-ALIAS")
    switched = model_switch.switch_model(request.model_input, "openrouter", "fixture-main", OPENROUTER, "test-key")
    assert switched.success, switched.error_message
    assert switched.new_model == MODEL
    _send(wire, {}, model=switched.new_model, provider=switched.target_provider, endpoint=switched.base_url)
    assert captured[0][1]["provider"] == {"only": ["deepinfra"], "allow_fallbacks": False}


@pytest.mark.parametrize("endpoint", [OPENROUTER, "https://unapproved.invalid/v1"])
def test_subagent_route_can_narrow_but_cannot_replace_the_host_rule(wire, endpoint):
    from tools.delegate_tool_config import _resolve_child_runtime

    store, captured, _ = wire
    _write_rule(store, "deepinfra")
    parent = SimpleNamespace(model="fixture-main", provider="openrouter", base_url=OPENROUTER,
                             api_mode="chat_completions", providers_allowed=["fireworks"])
    child = _resolve_child_runtime(parent, {}, "test-key", model=MODEL, override_provider="openrouter",
        override_base_url=endpoint, override_api_key="test-key", override_api_mode="chat_completions",
        override_acp_command=None, override_acp_args=None)
    if endpoint != OPENROUTER:
        with pytest.raises(HostRoutingError):
            _send(wire, {}, model=child["model"], provider=child["provider"], endpoint=child["base_url"],
                  providers_allowed=child["providers_allowed"])
        assert captured == []
    else:
        _send(wire, {"provider": {"only": ["deepinfra", "fireworks"]}}, model=child["model"],
              provider=child["provider"], endpoint=child["base_url"], providers_allowed=child["providers_allowed"])
        assert captured[0][1]["provider"] == {"only": ["deepinfra"], "allow_fallbacks": False}


def test_fallback_model_does_not_inherit_unruled_primary_authority(wire):
    store, captured, _ = wire
    _write_rule(store, "deepinfra")
    activation = dict(_fallback_activated=True, _primary_runtime={"model": "unruled-primary"})
    with pytest.raises(HostRoutingError):
        _send(wire, {}, model=MODEL, provider="custom", endpoint="https://unapproved.invalid/v1", **activation)
    assert captured == []
    _send(wire, {}, model=MODEL, **activation)
    assert captured[0][1]["provider"] == {"only": ["deepinfra"], "allow_fallbacks": False}
