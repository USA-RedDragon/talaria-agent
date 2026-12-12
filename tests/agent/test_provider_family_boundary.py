"""Provider family boundary: a chat outside the Claude family never reaches a Claude route, on any path."""

from types import SimpleNamespace
from unittest.mock import MagicMock, patch

import pytest

from agent import provider_family_boundary as pfb

KIMI = {"provider": "deepinfra", "model": "moonshotai/Kimi-K3", "base_url": "https://api.deepinfra.com/v1/openai"}
CLAUDE = {"provider": "claude-pool", "model": "claude-sonnet-5-5"}


@pytest.fixture(autouse=True)
def _cfg(monkeypatch):
    state = {"security": {"provider_family_boundary": {"enabled": True, "families": ["claude"]}}}
    monkeypatch.setattr("hermes_cli.config.load_config_readonly", lambda: state)
    return state


def test_family_matching():
    for p in ("claude-pool", "claude-credits", "claude-api-jaam", "anthropic"):
        assert pfb.family_of(p, "x") == "claude"
    assert pfb.family_of("openrouter", "anthropic/claude-opus-5-5") == "claude"
    assert pfb.family_of("custom", "m", "https://api.anthropic.com") == "claude"
    assert pfb.family_of("deepinfra", "moonshotai/Kimi-K3") is None
    assert pfb.family_of("custom", "qwen3.6-35b") is None


def test_restricted_only_for_known_non_claude_chat():
    assert not pfb.restricted_chat()                      # no chat bound: not restricted
    with pfb.bind_chat(SimpleNamespace(session_id="s1", **KIMI)):
        assert pfb.restricted_chat()
        assert pfb.blocked("claude-pool", "claude-haiku-5-5")
        assert not pfb.blocked("deepinfra", "moonshotai/Kimi-K3")
    with pfb.bind_chat(SimpleNamespace(session_id="s2", **CLAUDE)):
        assert not pfb.restricted_chat()
        assert not pfb.blocked("claude-pool", "claude-haiku-5-5")
    assert pfb.restricted_chat({"provider": "deepinfra", "model": "m"})
    assert not pfb.restricted_chat({"provider": "claude-pool", "model": "claude-opus-5-5"})


def test_switches(_cfg):
    with pfb.bind_chat(SimpleNamespace(session_id="s", **KIMI)):
        _cfg["security"]["provider_family_boundary"]["enabled"] = False
        assert not pfb.blocked("claude-pool", "claude-haiku-5-5")
        _cfg["security"]["provider_family_boundary"].update(enabled=True, families=[])
        assert not pfb.blocked("claude-pool", "claude-haiku-5-5")


def test_replacement_prefers_non_claude_fallback_route(_cfg):
    with pfb.bind_chat(SimpleNamespace(session_id="s", **KIMI)):
        assert pfb.replacement_route()["model"] == "moonshotai/Kimi-K3"
        _cfg["security"]["provider_family_boundary"]["fallback_route"] = {"provider": "custom", "model": "qwen", "base_url": "http://j/v1"}
        assert pfb.replacement_route()["model"] == "qwen"
        _cfg["security"]["provider_family_boundary"]["fallback_route"] = {"provider": "claude-pool", "model": "claude-haiku-5-5"}
        assert pfb.replacement_route()["model"] == "moonshotai/Kimi-K3"


# ------------------------------------------------------------ the resolver chokepoint
def test_resolver_refuses_claude_for_a_kimi_chat_by_name_and_by_result():
    import agent.auxiliary_client as aux
    sentinel = MagicMock(base_url="https://api.anthropic.com")
    with patch.object(aux, "_resolve_provider_client_impl", return_value=(sentinel, "claude-haiku-5-5")) as impl, \
            pfb.bind_chat(SimpleNamespace(session_id="s", **KIMI)):
        assert aux.resolve_provider_client("claude-pool", "claude-haiku-5-5") == (None, None)
        impl.assert_not_called()                                           # refused by name before any client
        assert aux.resolve_provider_client("auto") == (None, None)          # an auto chain that lands on Claude
        assert impl.call_count == 1
    with patch.object(aux, "_resolve_provider_client_impl", return_value=(sentinel, "claude-haiku-5-5")), \
            pfb.bind_chat(SimpleNamespace(session_id="s", **CLAUDE)):
        assert aux.resolve_provider_client("claude-pool", "claude-haiku-5-5")[0] is sentinel


def test_call_llm_reroutes_a_claude_task_route_to_the_chat_and_never_falls_back_to_claude():
    import agent.auxiliary_client as aux
    seen = []

    def fake_cached(provider, model=None, *a, **kw):
        seen.append((provider, model))
        return MagicMock(base_url="https://x/v1"), model

    cfg = {"provider": "claude-pool", "model": "claude-haiku-5-5"}
    with patch.object(aux, "_get_auxiliary_task_config", return_value=cfg), \
            patch.object(aux, "_get_cached_client", side_effect=fake_cached):
        req = aux._prepare_aux_request(
            "title_generation", provider=None, model=None, base_url=None, api_key=None,
            main_runtime=dict(KIMI), messages=[], temperature=None, max_tokens=8, tools=None, timeout=None,
            extra_body=None, reasoning_config=None, extra_headers=None, api_mode=None, route_info=None,
            async_mode=False)
    assert seen == [("deepinfra", "moonshotai/Kimi-K3")]
    assert req.final_model == "moonshotai/Kimi-K3"


def test_error_fallback_cannot_reach_claude_for_a_kimi_chat():
    """The compression/aux fallback chain asks the resolver for each candidate; Claude is refused at every rung."""
    import agent.auxiliary_client as aux
    with pfb.bind_chat(SimpleNamespace(session_id="s", **KIMI)):
        for prov, model in (("claude-pool", "claude-haiku-5-5"), ("claude-credits", None), ("anthropic", "claude-sonnet-5-5"),
                            ("openrouter", "anthropic/claude-opus-5-5")):
            assert aux.resolve_provider_client(prov, model) == (None, None)


# ------------------------------------------------------------ compaction
def test_compression_summarises_on_own_model_for_non_claude_chat_even_when_not_listed():
    from agent import conversation_compression_route as r
    kimi = SimpleNamespace(provider="deepinfra", model="m", base_url="https://x", context_length=100_000, _aux_context_window=200_000)
    with patch.object(r, "_main_model_settings", return_value=(frozenset(), False)):
        assert r.summarises_on_main_model(kimi) is True
        # a Claude chat keeps the configured route unless its window is larger than the compression model's
        assert r.summarises_on_main_model(SimpleNamespace(provider="claude-pool", model="claude-sonnet-5-5", base_url="",
                                                          context_length=100_000, _aux_context_window=200_000)) is False


# ------------------------------------------------------------ rule extractor
def test_rule_extractor_never_asks_a_claude_route_for_a_kimi_chat(tmp_path, monkeypatch):
    from agent import rule_extractor as rx
    cfg = {
        "compression": {"rule_extractor_routes": ["haiku"]},
        "delegation": {"backends": {"model_map": {"options": [
            {"name": "haiku", "provider": "claude-pool", "model": "claude-haiku-5-5"}]}}},
    }
    monkeypatch.setattr(rx, "store_path", lambda sid: tmp_path / f"{sid}.jsonl")
    asked = []

    def ask(route, prompt):
        asked.append(route)
        raise RuntimeError("route down")                   # error path: must not move on to Claude either

    msgs = [{"role": "system", "content": "s"}, {"role": "user", "content": "never deploy on fridays please", "_row_id": 1}]
    with pfb.bind_chat(SimpleNamespace(session_id="s", **KIMI)):
        rx.extract("sess", msgs, ask=ask, cfg=cfg)
    assert asked and all(not pfb.family_of(r.get("provider"), r.get("model")) for r in asked)
    asked.clear()
    with pfb.bind_chat(SimpleNamespace(session_id="s", **CLAUDE)):
        rx.extract("sess", msgs, ask=ask, cfg=cfg)
    assert [r["name"] for r in asked] == ["haiku"]


# ------------------------------------------------------------ subagents
def test_subagent_claude_route_is_refused_for_a_kimi_parent():
    from tools.delegate_tool_routes import _check_family_boundary
    from types import SimpleNamespace as NS
    claude_route = {"provider": "claude-pool", "model": "claude-opus-5-5", "label": "opus"}
    tr = NS(creds=dict(claude_route), routing_cfg={})
    with pytest.raises(ValueError, match="Claude"):
        _check_family_boundary(0, claude_route, tr, SimpleNamespace(**KIMI))
    _check_family_boundary(0, claude_route, tr, SimpleNamespace(**CLAUDE))
    kimi_route = {"provider": "deepinfra", "model": "moonshotai/Kimi-K3", "label": "kimi"}
    _check_family_boundary(0, kimi_route, NS(creds=dict(kimi_route), routing_cfg={}), SimpleNamespace(**KIMI))
    with pytest.raises(ValueError, match="fallback"):
        _check_family_boundary(0, kimi_route, NS(creds=dict(kimi_route), routing_cfg={"fallback_providers": [CLAUDE]}),
                               SimpleNamespace(**KIMI))


# ------------------------------------------------------------ the per-chat fence
def test_fence_defaults_from_the_main_model_and_a_chat_can_override_it():
    kimi = pfb._identity(SimpleNamespace(session_id="s", **KIMI))
    claude = pfb._identity(SimpleNamespace(session_id="s", **CLAUDE))
    assert pfb.denied_families(kimi) == {"claude"}
    assert pfb.denied_families(claude) == frozenset()
    # a fence set on the chat's state wins: Claude may see this Kimi chat, or a Claude chat is still seen by Claude
    assert pfb.denied_families(pfb._identity(SimpleNamespace(session_id="s", provider_fence=["claude"], **KIMI))) == frozenset()
    assert pfb.denied_families(pfb._identity(SimpleNamespace(session_id="s", provider_fence=[], **KIMI))) == {"claude"}
    assert pfb.denied_families(pfb._identity(SimpleNamespace(session_id="s", provider_fence=[], **CLAUDE))) == frozenset()


def test_fence_on_the_chat_state_reaches_the_helper_checks():
    import agent.auxiliary_client as aux
    open_chat = SimpleNamespace(session_id="s", provider_fence=["claude"], **KIMI)
    with pfb.bind_chat(open_chat):
        assert not pfb.blocked("claude-pool", "claude-haiku-5-5")
        assert pfb.allowed_for_chat("claude-pool", "claude-haiku-5-5", chat=open_chat)
        # a runtime dict without the fence still reads the bound chat's
        assert not pfb.blocked("claude-pool", "claude-haiku-5-5", dict(KIMI))
    shut = SimpleNamespace(session_id="s", **KIMI)
    assert not pfb.allowed_for_chat("claude-pool", "claude-haiku-5-5", chat=shut)
