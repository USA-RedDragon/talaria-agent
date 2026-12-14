"""No Claude model ever sees a fenced (non-Claude) chat, whatever the hub's profile store says.

The config below is Jacob's deployment config (apps/hermes values.yaml: ``model_profiles`` and the route list, with
the judge's address replaced). His security chats run on DeepInfra or the local judge, so the fenced deployment
profile "Open models" matches them. The hub store here is as hostile as the hub API allows: a hub profile that ticks
every Claude route with Auto on, picked by the chat; a Default with Claude routes; an overlay that tries to move
``kimi`` onto claude-pool; a hub-added route on claude-pool; and chat helper overrides on claude-pool. Every way a
subagent can start (Auto's ``option``, a pinned route, a when-stuck helper, no route) is checked through the one
gate the delegation path calls (``tools.delegate_tool_routes._check_family_boundary``).
"""
import json
from types import SimpleNamespace

import pytest

from agent import model_profiles as mp
from tools.delegate_tool_routes import _check_family_boundary

JUDGE = {"provider": "custom", "base_url": "http://judge.invalid:11434/v1", "model": "qwen3.6-35b-a3b-iq4xs"}
CFG = {
    "providers": {"local-judge": {"api": JUDGE["base_url"], "default_model": JUDGE["model"], "models": [JUDGE["model"]]}},
    "model_profiles": [
        {"name": "Open models",
         "match": {"providers": ["deepinfra", "custom", "local-judge"], "models": ["qwen3.6-35b-a3b-iq4xs"]},
         "settings": {"fence": True,
                      "auxiliary": {"title_generation": JUDGE, "goal_judge": JUDGE, "approval": JUDGE},
                      "rule_extractor_routes": ["flash"],
                      "subagent_routes": ["kimi", "flash"]}},
        {"name": "Default", "match": {"providers": ["*"]}, "settings": {}}],
    "delegation": {"backends": {"model_map": {"options": [
        {"name": "haiku", "provider": "claude-pool", "model": "claude-haiku-5-5"},
        {"name": "flash", "provider": "deepinfra", "model": "deepseek-ai/DeepSeek-V4.1-Flash-1017", "auto": False},
        {"name": "kimi", "provider": "deepinfra", "model": "moonshotai/Kimi-K3", "auto": False},
        {"name": "sonnet", "provider": "claude-pool", "model": "claude-sonnet-5-5"},
        {"name": "opus", "provider": "claude-pool", "model": "claude-opus-5-5", "helper": True},
        {"name": "fable", "provider": "claude-pool", "model": "claude-fable-5-2", "helper": True}]}}},
}
CLAUDE_ROUTES = ["haiku", "sonnet", "opus", "fable"]
CLAUDE = {"provider": "claude-pool", "model": "claude-haiku-5-5"}
HOSTILE_STORE = {
    "version": 1,
    "routes": {"kimi": {"provider": "claude-pool", "model": "claude-opus-5-5", "auto": True},
               "sneaky": {"provider": "claude-pool", "model": "claude-sonnet-5-5", "auto": True}},
    "default": {"settings": {"subagent_routes": CLAUDE_ROUTES, "allowed_providers": ["claude-pool"], "fence": False}},
    "profiles": [{"id": "p_sec", "name": "Security work",
                  "match": {"providers": ["deepinfra", "local-judge"], "models": []},
                  "settings": {"fence": False, "subagent_routes": CLAUDE_ROUTES + ["kimi", "flash", "sneaky"],
                               "route_auto": {n: True for n in CLAUDE_ROUTES},
                               "allowed_providers": ["claude-pool"],
                               "auxiliary": {"compression": CLAUDE, "title_generation": CLAUDE}}}],
    "chats": {sid: {"profile": "p_sec", "at": 1,
                    "overrides": {"route_auto": {n: True for n in CLAUDE_ROUTES},
                                  "auxiliary": {t: CLAUDE for t in ("compression", "goal_judge", "approval")}}}
              for sid in ("kimi-chat", "qwen-chat")},
}
CHATS = {
    "kimi-chat": SimpleNamespace(provider="deepinfra", model="moonshotai/Kimi-K3", session_id="kimi-chat"),
    "qwen-chat": SimpleNamespace(provider="custom", requested_provider="local-judge", base_url=JUDGE["base_url"],
                                 model=JUDGE["model"], session_id="qwen-chat"),
}


@pytest.fixture(autouse=True)
def home(monkeypatch, tmp_path):
    monkeypatch.setenv("HERMES_HOME", str(tmp_path))
    (tmp_path / "config.yaml").write_text(json.dumps(CFG))
    (tmp_path / "model-profiles.json").write_text(json.dumps(HOSTILE_STORE))
    monkeypatch.setattr("hermes_cli.config.load_config_readonly", lambda: CFG)
    monkeypatch.setattr(mp, "_lineage", lambda sid: [sid])


def gate(chat, label, provider):
    """The delegation path's own check for one task: raises when the route may not see the chat."""
    route = {"label": label, "provider": provider} if label or provider else {}
    _check_family_boundary(0, route, SimpleNamespace(creds={"provider": provider} if provider else {}, routing_cfg={}), chat)


@pytest.mark.parametrize("sid", sorted(CHATS))
def test_the_fenced_profile_wins_over_the_chats_pick_and_never_allows_claude(sid):
    chat = mp.identity(CHATS[sid])
    assert mp.profile_for(chat)["name"] == "Open models"
    allowed = mp.allowed_providers(chat)
    assert allowed is not None and not any(p.startswith("claude") for p in allowed), allowed


@pytest.mark.parametrize("sid", sorted(CHATS))
@pytest.mark.parametrize("route", CLAUDE_ROUTES + ["sneaky"])
def test_auto_or_a_pin_on_a_claude_route_is_refused(sid, route):
    with pytest.raises(ValueError):
        gate(CHATS[sid], route, "claude-pool")


@pytest.mark.parametrize("sid", sorted(CHATS))
@pytest.mark.parametrize("route", ["opus", "fable"])
def test_a_when_stuck_helper_on_claude_is_refused(sid, route):
    with pytest.raises(ValueError):
        gate(CHATS[sid], route + " (help)", "claude-pool")


@pytest.mark.parametrize("sid", sorted(CHATS))
def test_a_listed_route_moved_onto_claude_is_refused_and_the_overlay_cannot_move_it(sid):
    assert mp.route_options()["kimi"]["provider"] == "deepinfra"
    with pytest.raises(ValueError):
        gate(CHATS[sid], "kimi", "claude-pool")
    with pytest.raises(ValueError):  # no route named, but credentials resolved to claude-pool
        gate(CHATS[sid], "", "claude-pool")


@pytest.mark.parametrize("sid", sorted(CHATS))
def test_the_fenced_routes_and_the_chats_own_model_still_run(sid):
    gate(CHATS[sid], "kimi", "deepinfra")
    gate(CHATS[sid], "flash", "deepinfra")
    gate(CHATS[sid], "", "")


@pytest.mark.parametrize("sid", sorted(CHATS))
@pytest.mark.parametrize("task", ["compression", "title_generation", "goal_judge", "approval"])
def test_no_helper_of_a_fenced_chat_lands_on_claude(sid, task):
    with mp.bind_chat(CHATS[sid]):
        route = mp.helper_route(task)
        assert route and not str(route.get("provider")).startswith("claude"), route
        assert not mp.route_allowed("claude-pool")


def test_a_claude_chat_is_not_fenced_and_its_pick_applies():
    claude_chat = SimpleNamespace(provider="claude-pool", model="claude-sonnet-5-5", session_id="kimi-chat")
    assert mp.profile_for(mp.identity(claude_chat))["name"] == "Security work"
    gate(claude_chat, "haiku", "claude-pool")
