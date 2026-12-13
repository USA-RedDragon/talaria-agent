"""Model profiles: data-matched per-chat settings; a fenced chat never reaches a provider outside its set."""

from types import SimpleNamespace
from unittest.mock import MagicMock, patch

import pytest

from agent import model_profiles as mp

KIMI = {"provider": "deepinfra", "model": "moonshotai/Kimi-K3"}
POOL = {"provider": "claude-pool", "model": "claude-sonnet-5-5"}
CFG = {
    "delegation": {"backends": {"model_map": {"options": [
        {"name": "kimi", "provider": "deepinfra", "model": "moonshotai/Kimi-K3"},
        {"name": "flash", "provider": "deepinfra", "model": "deepseek-ai/DeepSeek-V4.1-Flash-1017"},
        {"name": "haiku", "provider": "claude-pool", "model": "claude-haiku-5-5"}]}}},
    "model_profiles": [
        {"name": "Open", "match": {"providers": ["deepinfra", "custom"]},
         "settings": {"fence": True, "auxiliary": {"title_generation": {"provider": "deepinfra", "model": "flash-m"},
                                                  "goal_judge": {"provider": "custom", "model": "qwen", "base_url": "http://j/v1"}},
                      "rule_extractor_routes": ["flash"], "subagent_routes": ["kimi", "flash"]}},
        {"name": "Default", "match": {"providers": ["*"]}, "settings": {}},
    ],
}


@pytest.fixture(autouse=True)
def _cfg(monkeypatch):
    monkeypatch.setattr("hermes_cli.config.load_config_readonly", lambda: CFG)
    return CFG


def chat(route, **kw):
    return SimpleNamespace(session_id="s", **route, **kw)


def test_matching_is_by_provider_or_model_id_only():
    assert mp.profile_for(mp.identity(chat(KIMI)))["name"] == "Open"
    assert mp.profile_for(mp.identity(chat(POOL)))["name"] == "Default"
    assert mp.profile_for(mp.identity(chat({"provider": "x", "model": "y"})))["name"] == "Default"
    CFG2 = {"model_profiles": [{"name": "ByModel", "match": {"models": ["m1"]}, "settings": {"fence": True}}]}
    assert mp.profile_for(mp.identity(chat({"provider": "p", "model": "m1"})), CFG2)["name"] == "ByModel"
    assert mp.profile_for(mp.identity(chat({"provider": "p", "model": "m2"})), CFG2) is None


def test_default_profile_fences_nothing():
    assert mp.allowed_providers(mp.identity(chat(POOL))) is None
    assert mp.route_allowed("claude-pool", chat=chat(POOL))
    assert mp.route_allowed("anything", chat=chat({"provider": "x", "model": "y"}))
    with mp.bind_chat(chat(POOL)):
        assert mp.helper_route("title_generation") is None


def test_fenced_chat_reaches_only_its_data_named_providers():
    assert mp.allowed_providers(mp.identity(chat(KIMI))) == {"deepinfra", "custom"}
    for p in ("claude-pool", "claude-credits", "claude-api-jaam", "anthropic", "auto", "", "openrouter"):
        assert not mp.route_allowed(p, chat=chat(KIMI)), p
    assert mp.route_allowed("deepinfra", chat=chat(KIMI))


def test_resolution_order_override_then_profile_then_instance_default():
    c = chat(KIMI, profile_overrides={"auxiliary": {"title_generation": {"provider": "custom", "model": "mine"}}})
    with mp.bind_chat(c):
        assert mp.helper_route("title_generation")["model"] == "mine"            # chat override
        assert mp.helper_route("goal_judge")["model"] == "qwen"                  # profile
        assert mp.helper_route("compression")["model"] == "moonshotai/Kimi-K3"   # not configured: the chat's own model
        assert "custom" in mp.allowed_providers(mp.chat_route())
    with mp.bind_chat(chat(POOL)):
        assert mp.helper_route("title_generation") is None                       # instance default


def test_resolver_refuses_outside_providers_including_fallback_rungs():
    import agent.auxiliary_client as aux
    sentinel = MagicMock()
    with patch.object(aux, "_resolve_provider_client_impl", return_value=(sentinel, "m")) as impl, \
            mp.bind_chat(chat(KIMI)):
        for p in ("claude-pool", "claude-credits", "auto", "anthropic"):
            assert aux.resolve_provider_client(p, "x") == (None, None)
        impl.assert_not_called()
        assert aux.resolve_provider_client("deepinfra", "m")[0] is sentinel
    with patch.object(aux, "_resolve_provider_client_impl", return_value=(sentinel, "m")), mp.bind_chat(chat(POOL)):
        assert aux.resolve_provider_client("claude-pool", "m")[0] is sentinel


def test_helper_call_uses_the_profile_route_not_the_instance_claude_route():
    import agent.auxiliary_client as aux
    seen = []

    def fake_cached(provider, model=None, *a, **kw):
        seen.append((provider, model))
        return MagicMock(base_url="https://x/v1"), model

    with patch.object(aux, "_get_auxiliary_task_config", return_value={"provider": "claude-pool", "model": "claude-haiku-5-5"}), \
            patch.object(aux, "_get_cached_client", side_effect=fake_cached):
        for task, main in (("title_generation", KIMI), ("compression", KIMI), ("title_generation", POOL)):
            seen.clear()
            aux._prepare_aux_request(
                task, provider=None, model=None, base_url=None, api_key=None, main_runtime=dict(main), messages=[],
                temperature=None, max_tokens=8, tools=None, timeout=None, extra_body=None, reasoning_config=None,
                extra_headers=None, api_mode=None, route_info=None, async_mode=False)
            if main is KIMI and task == "title_generation":
                assert seen == [("deepinfra", "flash-m")]
            elif main is KIMI:
                assert seen == [("deepinfra", "moonshotai/Kimi-K3")]
            else:
                assert seen == [("claude-pool", "claude-haiku-5-5")]          # Default: instance config unchanged


def test_compression_follows_the_profile():
    from agent import conversation_compression_route as r
    comp = lambda route: SimpleNamespace(**route, base_url="", context_length=100_000, _aux_context_window=200_000)
    with patch.object(r, "_main_model_settings", return_value=(frozenset(), False)):
        assert r.summarises_on_main_model(comp(KIMI)) is True        # fenced, no compression helper named
        assert r.summarises_on_main_model(comp(POOL)) is False       # Default: the configured route


def test_rule_extractor_uses_profile_routes_and_never_claude_even_on_error(tmp_path, monkeypatch):
    from agent import rule_extractor as rx
    cfg = {**CFG, "compression": {"rule_extractor_routes": ["haiku"]}}
    monkeypatch.setattr(rx, "store_path", lambda sid: tmp_path / f"{sid}.jsonl")
    asked = []

    def ask(route, prompt):
        asked.append(route)
        raise RuntimeError("route down")

    msgs = [{"role": "system", "content": "s"}, {"role": "user", "content": "never deploy on fridays please", "_row_id": 1}]
    with mp.bind_chat(chat(KIMI)):
        rx.extract("sess", msgs, ask=ask, cfg=cfg)
    assert [r["name"] for r in asked] == ["flash"]
    asked.clear()
    with mp.bind_chat(chat(POOL)):
        rx.extract("sess", msgs, ask=ask, cfg=cfg)
    assert [r["name"] for r in asked] == ["haiku"]


def test_subagent_routes_follow_the_profile_and_providers():
    from tools.delegate_tool_routes import _check_family_boundary
    def tr(route, fb=None):
        return SimpleNamespace(creds=dict(route), routing_cfg={"fallback_providers": fb} if fb else {})
    haiku = {"provider": "claude-pool", "model": "claude-haiku-5-5", "label": "haiku"}
    kimi = {"provider": "deepinfra", "model": "moonshotai/Kimi-K3", "label": "kimi"}
    with pytest.raises(ValueError, match="not one of"):
        _check_family_boundary(0, haiku, tr(haiku), chat(KIMI))
    _check_family_boundary(0, kimi, tr(kimi), chat(KIMI))
    with pytest.raises(ValueError, match="fallback"):
        _check_family_boundary(0, kimi, tr(kimi, [POOL]), chat(KIMI))
    _check_family_boundary(0, haiku, tr(haiku), chat(POOL))            # Default chat: every route


def test_nothing_is_hard_blocked_a_listed_route_is_valid_and_widens_the_fence(_cfg):
    cfg = {**CFG, "model_profiles": [{"name": "Mine", "match": {"providers": ["deepinfra"]},
                                      "settings": {"fence": True, "subagent_routes": ["kimi", "haiku"]}}]}
    with patch("hermes_cli.config.load_config_readonly", return_value=cfg):
        from tools.delegate_tool_routes import _check_family_boundary
        haiku = {"provider": "claude-pool", "model": "claude-haiku-5-5", "label": "haiku"}
        _check_family_boundary(0, haiku, SimpleNamespace(creds=dict(haiku), routing_cfg={}), chat(KIMI))   # the user chose it
        assert mp.route_allowed("claude-pool", chat=chat(KIMI))
        assert not mp.route_allowed("claude-credits", chat=chat(KIMI))                                      # never chosen
        # a chat's own override adds a route without touching the profile
        over = chat(KIMI, profile_overrides={"subagent_routes": ["flash"]})
        assert mp.subagent_route_allowed("kimi", "deepinfra", over) is None      # the profile's list plus the override
        assert mp.subagent_route_allowed("flash", "deepinfra", over) is None


def test_a_subagent_with_no_route_runs_on_the_chats_own_model():
    """Auto with no auto route yields an empty route: the documented rule is the chat's own model, so a fenced chat
    on a provider of its profile may start it; a route naming a provider outside the profile stays refused."""
    from tools.delegate_tool_routes import _check_family_boundary
    local = {"provider": "custom", "model": "qwen"}
    own = SimpleNamespace(creds=dict(local), routing_cfg={})
    _check_family_boundary(0, {}, own, chat(local))                      # no route: own model, on the profile
    haiku = {"provider": "claude-pool", "model": "claude-haiku-5-5"}
    with pytest.raises(ValueError, match="may not see"):
        _check_family_boundary(0, {}, SimpleNamespace(creds=dict(haiku), routing_cfg={}), chat(local))
    with pytest.raises(ValueError, match="not one of"):                  # a route naming a provider: still listed only
        _check_family_boundary(0, haiku, SimpleNamespace(creds=dict(haiku), routing_cfg={}), chat(local))


def test_a_no_route_subagent_with_no_resolved_provider_inherits_the_chats_own():
    """The real empty route resolves no credentials at all: the child inherits the chat's provider, which the fence
    already allowed, so a missing provider is not a provider outside the profile."""
    from tools.delegate_tool_routes import _check_family_boundary
    _check_family_boundary(0, {}, SimpleNamespace(creds={}, routing_cfg={}), chat({"provider": "custom", "model": "qwen"}))
    with pytest.raises(ValueError, match="not one of"):                      # a route naming only a model stays refused
        _check_family_boundary(0, {"model": "x"}, SimpleNamespace(creds={}, routing_cfg={}), chat(KIMI))
