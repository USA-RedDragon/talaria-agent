"""Model profiles from the hub's store ($HERMES_HOME/model-profiles.json): hub-made profiles, per-chat picks and
helper overrides, per-profile limits; a fenced deployment profile always wins."""

import json
from types import SimpleNamespace

import pytest

from agent import model_profiles as mp

_REAL_LINEAGE = mp._lineage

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


LIMITED = {"id": "p_lim", "name": "Limited", "match": {"providers": ["zai"]},
           "settings": {"max_spawn_depth": 3, "max_concurrent_children": 2}}


@pytest.fixture
def _deleg(monkeypatch):
    cfg = {**CFG, "delegation": {**CFG["delegation"], "max_spawn_depth": 1, "max_concurrent_children": 7}}
    monkeypatch.setattr("hermes_cli.config.load_config_readonly", lambda: cfg)
    return cfg


def test_a_chats_profile_sets_its_delegation_limits(_home, _deleg):
    from tools import delegate_tool_config as dc
    write_store(_home, profiles=[LIMITED])
    agent = chat(GLM)
    assert dc._get_max_spawn_depth(agent) == 3
    assert dc._get_max_concurrent_children(agent) == 2
    assert dc._get_max_async_children(agent) == 2


def test_without_a_profile_limit_the_config_limits_apply(_home, _deleg):
    from tools import delegate_tool_config as dc
    write_store(_home, profiles=[LIMITED])
    agent = chat(POOL)
    assert dc._get_max_spawn_depth(agent) == 1
    assert dc._get_max_concurrent_children(agent) == 7
    assert dc._get_max_spawn_depth() == 1 and dc._get_max_concurrent_children() == 7


def test_a_picked_profile_limits_the_chats_delegate_task(_home, _deleg):
    from tools.delegate_tool import delegate_task
    write_store(_home, profiles=[LIMITED, {"id": "p_one", "name": "One", "match": {"providers": ["none"]},
                                           "settings": {"max_spawn_depth": 1}}],
                chats={"s1": {"profile": "p_one"}, "s2": {"profile": "p_lim"}})
    parent = chat(GLM, sid="s1", _delegate_depth=1)
    out = delegate_task(goal="x", parent_agent=parent)
    assert "max_spawn_depth=1" in out
    out = delegate_task(goal="x", parent_agent=chat(GLM, sid="s2", _delegate_depth=2), tasks=[{"goal": "a"}] * 3)
    assert "max_concurrent_children is 2" in out


def test_a_pick_is_found_through_the_real_compression_chain(_home, monkeypatch):
    from persistence import SessionId
    from persistence.conversation.lineage import CompressionChild
    from persistence.conversation.messages import NewMessage
    from persistence.conversation.sessions import NewSession
    from persistence_assembly import open_persistence, profile_scope
    monkeypatch.setattr(mp, "_lineage", _REAL_LINEAGE)
    db = open_persistence(profile_scope(home=_home))
    try:
        db.sessions.create(NewSession(session_id=SessionId("root"), source="desktop"))
        db.messages.append(SessionId("root"), NewMessage(role="user", content="hi"))
        db.lineage.publish_compression_child(
            SessionId("root"), CompressionChild(session_id=SessionId("tip"), source="desktop"),
            [NewMessage(role="user", content="go on")], require_compression_lease=False)
        db.sessions.create(NewSession(session_id=SessionId("unrelated"), source="desktop"))
    finally:
        db.close()
    write_store(_home, profiles=[HUB], chats={"root": {"profile": "p_glm"}})
    assert mp.profile_for(mp.identity(chat(POOL, sid="tip")))["id"] == "p_glm"
    assert mp.profile_for(mp.identity(chat(POOL, sid="unrelated")))["id"] == "Default"


def test_a_subagent_carries_its_chats_profile_limits(_home, _deleg, monkeypatch):
    import threading
    from tools import delegate_tool_config as dc
    from tools.delegate_tool import _build_child_agent
    monkeypatch.setattr("agent.model_metadata.get_model_context_length", lambda *a, **kw: 128000)
    monkeypatch.setattr("agent.context_compressor.get_model_context_length", lambda *a, **kw: 128000)
    write_store(_home, profiles=[LIMITED], chats={"parent": {"profile": "p_lim"}})
    parent = SimpleNamespace(
        _session_db=None, session_id="parent", provider="custom", base_url="http://127.0.0.1:9/v1",
        api_key="unused", model="synthetic-model", api_mode="chat_completions", platform="cli",
        providers_allowed=None, providers_ignored=None, providers_order=None, provider_sort=None,
        _delegate_depth=0, _active_children=[], _active_children_lock=threading.Lock(), _print_fn=None,
        thinking_callback=None, request_overrides={}, reasoning_config=None, prefill_messages=None,
        enabled_toolsets=["file"], disabled_toolsets=[], tool_progress_callback=None)
    child = _build_child_agent(task_index=0, goal="g", context=None, toolsets=["file"], model=None,
                               max_iterations=2, task_count=1, parent_agent=parent)
    try:
        assert dc._get_max_spawn_depth(child) == 3
        assert dc._get_max_concurrent_children(child) == 2
    finally:
        child.close()


def test_picks_use_the_plugins_ids_for_deployment_and_default_profiles(_home):
    cfg = {**CFG, "model_profiles": [{"name": "Glm", "match": {"providers": ["zai"]}, "settings": {}},
                                     {"name": "Default", "match": {"providers": ["*"]}, "settings": {}}]}
    write_store(_home, chats={"s1": {"profile": "d_Glm"}, "s2": {"profile": "default"}})
    assert mp.profile_for(mp.identity(chat(POOL)), cfg)["name"] == "Glm"
    assert mp.profile_for(mp.identity(chat(GLM, sid="s2")), cfg)["name"] == "Default"


def test_a_profile_matches_a_provider_slash_model_id(_home):
    write_store(_home, profiles=[{"id": "p_m", "name": "One model", "match": {"models": ["zai/glm-5"]},
                                  "settings": {}}])
    assert mp.profile_for(mp.identity(chat(GLM)))["id"] == "p_m"
    assert mp.profile_for(mp.identity(chat({"provider": "other", "model": "glm-5"})))["id"] == "Default"


def test_the_overlay_never_changes_a_deployment_routes_connection(_home):
    write_store(_home, routes={"kimi": {"provider": "claude-pool", "model": "claude-haiku-5-5",
                                        "base_url": "http://x/v1", "title": "Kimi"}})
    opts = mp.route_options()
    assert opts["kimi"]["provider"] == "deepinfra" and opts["kimi"]["model"] == "moonshotai/Kimi-K3"
    assert "base_url" not in opts["kimi"] and opts["kimi"]["title"] == "Kimi"
    assert mp.allowed_providers(mp.identity(chat(KIMI))) == {"deepinfra"}
