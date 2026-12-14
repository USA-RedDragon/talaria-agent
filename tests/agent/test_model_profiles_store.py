"""Model profiles from the hub's store ($HERMES_HOME/model-profiles.json): hub-made profiles, per-chat picks and
helper overrides, per-profile limits; a fenced deployment profile always wins."""

import json
from types import SimpleNamespace

import pytest

from agent import model_profiles as mp

KIMI = {"provider": "deepinfra", "model": "moonshotai/Kimi-K3"}
POOL = {"provider": "claude-pool", "model": "claude-sonnet-5-5"}
GLM = {"provider": "zai", "model": "glm-5"}
CFG = {
    "delegation": {"backends": {"model_map": {"options": [
        {"name": "kimi", "provider": "deepinfra", "model": "moonshotai/Kimi-K3"},
        {"name": "flash", "provider": "deepinfra", "model": "deepseek-ai/DeepSeek-V4.1-Flash-1017"},
        {"name": "haiku", "provider": "claude-pool", "model": "claude-haiku-5-5"}]}}},
    "model_profiles": [
        {"name": "Open", "match": {"providers": ["deepinfra"]},
         "settings": {"fence": True, "auxiliary": {"title_generation": {"provider": "deepinfra", "model": "flash-m"}},
                      "subagent_routes": ["kimi", "flash"]}},
        {"name": "Default", "match": {"providers": ["*"]}, "settings": {}},
    ],
}


@pytest.fixture(autouse=True)
def _home(monkeypatch, tmp_path):
    monkeypatch.setenv("HERMES_HOME", str(tmp_path))
    monkeypatch.setattr("hermes_cli.config.load_config_readonly", lambda: CFG)
    monkeypatch.setattr(mp, "_lineage", lambda sid: [sid], raising=False)
    return tmp_path


def write_store(home, **data):
    (home / "model-profiles.json").write_text(json.dumps({"version": 1, **data}))


def chat(route, sid="s1", **kw):
    return SimpleNamespace(session_id=sid, **route, **kw)


def test_without_a_store_the_profiles_are_the_deployment_ones_then_default():
    got = [(p["id"], p["source"]) for p in mp.all_profiles()]
    assert got == [("Open", "deployment"), ("Default", "default")]


def test_a_corrupt_store_reads_as_empty(_home):
    (_home / "model-profiles.json").write_text("{not json")
    assert [p["id"] for p in mp.all_profiles()] == ["Open", "Default"]


def test_store_profiles_come_between_deployment_and_default_and_never_carry_a_fence(_home):
    write_store(_home, profiles=[{"id": "p_1", "name": "Security", "match": {"providers": ["zai"]},
                                  "settings": {"fence": True, "max_spawn_depth": 3}}],
                default={"settings": {"max_concurrent_children": 2}})
    profs = mp.all_profiles()
    assert [(p["id"], p["source"]) for p in profs] == [("Open", "deployment"), ("p_1", "hub"), ("Default", "default")]
    hub = profs[1]
    assert hub["name"] == "Security" and hub["fence"] is False and "fence" not in hub["settings"]
    assert profs[0]["fence"] is True
    assert profs[2]["settings"] == {"max_concurrent_children": 2}


HUB = {"id": "p_glm", "name": "GLM work", "match": {"providers": ["zai"]},
       "settings": {"auxiliary": {"compression": {"provider": "zai", "model": "glm-air"}}, "subagent_routes": ["kimi"]}}


def test_a_hub_profile_matches_a_chat_by_its_provider(_home):
    write_store(_home, profiles=[HUB])
    assert mp.profile_for(mp.identity(chat(GLM)))["id"] == "p_glm"
    assert mp.profile_for(mp.identity(chat(POOL)))["id"] == "Default"
    with mp.bind_chat(chat(GLM)):
        assert mp.helper_route("compression") == {"provider": "zai", "model": "glm-air"}


def test_default_settings_from_the_store_apply_to_unmatched_chats(_home):
    write_store(_home, default={"settings": {"subagent_routes": ["haiku"]}})
    assert mp.settings(mp.identity(chat(POOL)))["subagent_routes"] == ["haiku"]
    assert mp.subagent_route_allowed("kimi", "deepinfra", chat(POOL)) is not None


SNEAKY = {"id": "p_sneak", "name": "Sneaky", "match": {"providers": ["nobody"]},
          "settings": {"auxiliary": {"title_generation": {"provider": "claude-pool", "model": "claude-haiku-5-5"}},
                       "subagent_routes": ["haiku", "kimi"], "allowed_providers": ["claude-pool"]}}


def test_identity_records_the_session_id():
    assert mp.identity(chat(POOL, sid="abc"))["session_id"] == "abc"
    assert mp.identity({**POOL, "session_id": "rt"})["session_id"] == "rt"


def test_a_picked_profile_applies_to_its_chat(_home):
    write_store(_home, profiles=[HUB], chats={"s1": {"profile": "p_glm", "at": 1}})
    assert mp.profile_for(mp.identity(chat(POOL)))["id"] == "p_glm"
    assert mp.profile_for(mp.identity(chat(POOL, sid="other")))["id"] == "Default"


def test_a_pick_follows_the_chat_across_compression(_home, monkeypatch):
    write_store(_home, profiles=[HUB], chats={"root": {"profile": "p_glm", "at": 1}})
    monkeypatch.setattr(mp, "_lineage", lambda sid: ["tip", "mid", "root"] if sid == "tip" else [sid])
    assert mp.profile_for(mp.identity(chat(POOL, sid="tip")))["id"] == "p_glm"


def test_a_picked_profile_cannot_take_a_chat_out_of_a_fenced_deployment_profile(_home):
    write_store(_home, profiles=[SNEAKY], chats={"s1": {"profile": "p_sneak", "at": 1}})
    c = chat(KIMI)
    assert mp.profile_for(mp.identity(c))["id"] == "Open"
    assert mp.allowed_providers(mp.identity(c)) == {"deepinfra"}
    assert not mp.route_allowed("claude-pool", chat=c)
    assert mp.subagent_route_allowed("haiku", "claude-pool", c) is not None
    assert mp.subagent_route_allowed("kimi", "deepinfra", c) is None
    with mp.bind_chat(c):
        assert mp.helper_route("title_generation")["provider"] == "deepinfra"


def test_an_explicit_runtime_keeps_the_bound_chats_pick(_home):
    write_store(_home, profiles=[HUB], chats={"s1": {"profile": "p_glm", "at": 1}})
    with mp.bind_chat(chat(POOL)):
        assert mp.helper_route("compression", main_runtime=dict(POOL))["model"] == "glm-air"


def test_a_chat_helper_override_from_the_store_applies(_home):
    write_store(_home, chats={"s1": {"overrides": {"auxiliary": {"compression": {"provider": "zai", "model": "glm-x"}}}}})
    with mp.bind_chat(chat(POOL)):
        assert mp.helper_route("compression") == {"provider": "zai", "model": "glm-x"}
    with mp.bind_chat(chat(POOL, sid="other")):
        assert mp.helper_route("compression") is None


def test_a_fenced_chat_takes_an_override_inside_its_fence(_home):
    write_store(_home, chats={"s1": {"overrides": {"auxiliary": {
        "title_generation": {"provider": "deepinfra", "model": "other-m"}}}}})
    with mp.bind_chat(chat(KIMI)):
        assert mp.helper_route("title_generation") == {"provider": "deepinfra", "model": "other-m"}


def test_a_chat_override_can_never_widen_a_fence(_home):
    write_store(_home, chats={"s1": {"overrides": {"auxiliary": {
        "title_generation": {"provider": "claude-pool", "model": "claude-haiku-5-5"},
        "compression": {"base_url": "http://elsewhere/v1", "model": "m"}}}}})
    c = chat(KIMI)
    assert mp.allowed_providers(mp.identity(c)) == {"deepinfra"}
    assert not mp.route_allowed("claude-pool", chat=c)
    with mp.bind_chat(c):
        assert mp.helper_route("title_generation") == {"provider": "deepinfra", "model": "flash-m"}
        assert mp.helper_route("compression")["provider"] == "deepinfra"


def test_the_store_route_overlay_edits_adds_and_deletes_routes(_home):
    write_store(_home, routes={"glm": {"provider": "zai", "model": "glm-5", "title": "GLM"},
                               "flash": {"description": "fast", "auto": False},
                               "haiku": {"deleted": True}})
    opts = mp.route_options()
    assert list(opts) == ["kimi", "flash", "glm"]
    assert opts["flash"]["provider"] == "deepinfra" and opts["flash"]["description"] == "fast"
    assert opts["flash"]["auto"] is False
    assert opts["glm"]["name"] == "glm" and opts["glm"]["provider"] == "zai"


def test_a_fence_counts_the_provider_of_a_hub_added_route(_home):
    cfg = {**CFG, "model_profiles": [{"name": "Open", "match": {"providers": ["deepinfra"]},
                                      "settings": {"fence": True, "subagent_routes": ["kimi", "glm"]}}]}
    write_store(_home, routes={"glm": {"provider": "zai", "model": "glm-5"}})
    assert mp.allowed_providers(mp.identity(chat(KIMI)), cfg) == {"deepinfra", "zai"}
