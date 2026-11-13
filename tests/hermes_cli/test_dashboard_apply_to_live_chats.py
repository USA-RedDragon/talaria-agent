"""``dashboard.apply_to_live_chats``: dashboard changes reach open chats on their next message.

Without the key a toolset, MCP server, skill or SOUL.md change saved through the dashboard reached only
chats started after it. With it, the routes refresh the live gateway chats (tools, MCP) or record a
profile-wide prompt refresh (skills, SOUL.md) before they answer, and say so with ``applied_live``.
Off (the default) keeps upstream's behavior and answers exactly as before.
"""
import sys
import types

import pytest


def _reset_caches():
    import hermes_cli.config as cfg

    cfg._LOAD_CONFIG_CACHE.clear()
    cfg._RAW_CONFIG_CACHE.clear()


@pytest.fixture
def client(monkeypatch, _isolate_hermes_home):
    try:
        from starlette.testclient import TestClient
    except ImportError:
        pytest.skip("fastapi/starlette not installed")
    from hermes_cli.web_server import app, _SESSION_HEADER_NAME, _SESSION_TOKEN

    _reset_caches()
    c = TestClient(app)
    c.headers[_SESSION_HEADER_NAME] = _SESSION_TOKEN
    yield c
    _reset_caches()


def _gate(on):
    from hermes_cli.config import load_config, save_config

    cfg = load_config()
    cfg.setdefault("dashboard", {})["apply_to_live_chats"] = on
    cfg["mcp_servers"] = {"calendar": {"url": "https://calendar.example/mcp", "enabled": True}}
    save_config(cfg)
    _reset_caches()


@pytest.fixture
def gateway(monkeypatch):
    """The in-process gateway with its refresh and RPC entry recorded instead of run."""
    import tui_gateway.server as server
    import tools.mcp_tool_agent as mta

    calls = []

    def _refresh_live_sessions(*args, **kwargs):
        assert server._mcp_reload_lock.locked(), "refresh runs under the reload lock"
        calls.append(("refresh", args, kwargs))

    def handle_request(req):
        calls.append(("rpc", req["method"], req["params"]))
        return {"jsonrpc": "2.0", "id": req["id"], "result": {"status": "reloaded"}}

    monkeypatch.setattr(server, "_refresh_live_sessions", _refresh_live_sessions)
    monkeypatch.setattr(server, "handle_request", handle_request)
    monkeypatch.setattr(mta, "reprobe_tool_availability", lambda: calls.append(("reprobe",)))
    return calls


def _epoch():
    from persistence_assembly import open_persistence, profile_scope

    with open_persistence(profile_scope()) as store:
        return store.sessions.prompt_refresh_epoch("any-session")


def _a_toolset():
    from hermes_cli.tools_config import _get_effective_configurable_toolsets

    return next(name for name, _, _ in _get_effective_configurable_toolsets() if name not in {"stt"})


def test_off_by_default_changes_nothing_live(client, gateway):
    from hermes_cli.config_defaults import DEFAULT_CONFIG

    assert DEFAULT_CONFIG["dashboard"]["apply_to_live_chats"] is False
    _gate(False)
    r = client.put(f"/api/tools/toolsets/{_a_toolset()}", json={"enabled": False})
    assert r.status_code == 200, r.text
    assert "applied_live" not in r.json()
    r = client.put("/api/mcp/servers/calendar/enabled", json={"enabled": False})
    assert r.status_code == 200, r.text
    assert "applied_live" not in r.json()
    r = client.put("/api/skills/toggle", json={"name": "some-skill", "enabled": False})
    assert "applied_live" not in r.json()
    assert gateway == []
    assert _epoch() == 0


def test_toolset_toggle_refreshes_live_chats(client, gateway):
    _gate(True)
    r = client.put(f"/api/tools/toolsets/{_a_toolset()}", json={"enabled": False})
    assert r.status_code == 200, r.text
    assert r.json()["applied_live"] is True
    assert [c[0] for c in gateway] == ["reprobe", "refresh"]


def test_mcp_changes_reload_servers_in_the_gateway(client, gateway):
    _gate(True)
    r = client.put("/api/mcp/servers/calendar/enabled", json={"enabled": False})
    assert r.status_code == 200, r.text
    assert r.json() == {"ok": True, "name": "calendar", "enabled": False, "applied_live": True}
    assert gateway == [("rpc", "reload.mcp", {"confirm": True})]
    gateway.clear()
    r = client.delete("/api/mcp/servers/calendar")
    assert r.status_code == 200, r.text
    assert r.json()["applied_live"] is True
    assert gateway == [("rpc", "reload.mcp", {"confirm": True})]


def test_skill_and_soul_changes_rebuild_prompts_on_the_next_turn(client, gateway):
    _gate(True)
    assert _epoch() == 0
    r = client.put("/api/skills/toggle", json={"name": "some-skill", "enabled": False})
    assert r.status_code == 200, r.text
    assert r.json()["applied_live"] is True
    first = _epoch()
    assert first > 0
    r = client.put("/api/profiles/default/soul", json={"content": "Answer briefly."})
    assert r.status_code == 200, r.text
    assert r.json() == {"ok": True, "applied_live": True}
    assert _epoch() > first
    assert gateway == [], "prompt refreshes need no gateway"


def test_without_a_gateway_tool_changes_are_not_applied_live(client, monkeypatch):
    _gate(True)
    monkeypatch.delitem(sys.modules, "tui_gateway.server", raising=False)
    r = client.put(f"/api/tools/toolsets/{_a_toolset()}", json={"enabled": True})
    assert r.status_code == 200, r.text
    assert r.json()["applied_live"] is False


def test_another_profile_is_not_applied_to_this_process(gateway):
    from hermes_cli import dashboard_live

    assert dashboard_live.launch_profile(None)
    assert dashboard_live.launch_profile("default")
    assert not dashboard_live.launch_profile("work")


def test_apply_live_route(client, gateway):
    _gate(False)
    r = client.post("/api/dashboard/apply-live", json={"kinds": ["prompt"]})
    assert r.status_code == 409
    _gate(True)
    r = client.post("/api/dashboard/apply-live", json={"kinds": ["nonsense"]})
    assert r.status_code == 400
    r = client.post("/api/dashboard/apply-live", json={"kinds": ["prompt", "tools"]})
    assert r.status_code == 200, r.text
    assert r.json() == {"ok": True, "applied_live": True}
    assert _epoch() > 0
    assert [c[0] for c in gateway] == ["reprobe", "refresh"]


def test_a_failed_refresh_answers_false_and_keeps_the_change(client, gateway, monkeypatch):
    _gate(True)
    server = sys.modules["tui_gateway.server"]
    monkeypatch.setattr(server, "handle_request", lambda req: {"jsonrpc": "2.0", "id": req["id"], "error": {"code": 5019}})
    r = client.put("/api/mcp/servers/calendar/enabled", json={"enabled": False})
    assert r.status_code == 200, r.text
    assert r.json()["applied_live"] is False
    from hermes_cli.config import load_config

    _reset_caches()
    assert load_config()["mcp_servers"]["calendar"]["enabled"] is False


def test_live_refresh_reresolves_each_open_chats_toolsets(monkeypatch, _isolate_hermes_home):
    """The real gateway's refresh rebuilds every open chat's tools from the saved toolsets."""
    import tui_gateway.server as server
    import tools.mcp_tool_agent as mta
    from hermes_cli import dashboard_live

    seen = []
    monkeypatch.setattr(mta, "refresh_agent_mcp_tools",
                        lambda agent, **kw: seen.append((agent, kw.get("enabled_override"), kw.get("preserve_prefix"))))
    monkeypatch.setattr(server, "_emit", lambda *a, **k: None)
    monkeypatch.setattr(server, "_session_info", lambda agent, sess: {})
    agent = types.SimpleNamespace(platform="cli", enabled_toolsets=["web", "terminal"], disabled_toolsets=None)
    monkeypatch.setitem(server._sessions, "sid-live", {"agent": agent, "session_key": "k", "profile_home": None})
    _gate(True)
    assert dashboard_live.apply("tools") is True
    assert [s[0] for s in seen] == [agent]
    assert seen[0][1] is not None and seen[0][2] is False


def _policy(**kw):
    import json as _json

    base = dict(follows_profile=False, safe_mode=False, ignore_user_config=False, editor_mcp_json=None, source="gui",
                request_json=_json.dumps({"source": "gui"}), coding_posture=False, toolsets=("memory", "terminal", "web"))
    base.update(kw)
    p = types.SimpleNamespace(**base)
    p.current_toolsets = lambda config: p.toolsets
    return p


def test_frozen_local_session_runs_the_profiles_current_toolsets(monkeypatch, tmp_path):
    """A gateway-socket session froze its toolsets at creation; with the key on, its next turn runs the
    profile's current ones, so a toolset turned off in the dashboard is gone from its next message."""
    import gateway.session_policy as sp

    live = {"dashboard": {"apply_to_live_chats": True}}
    monkeypatch.setattr(sp, "profile_config", lambda authority: live)
    monkeypatch.setattr(sp, "_resolve_toolsets", lambda params, config, source, safe, posture: {"terminal", "web"})
    import agent.onboarding_session as onboarding
    monkeypatch.setattr(onboarding, "onboarding_chat_toolsets", lambda enabled, db, session_id, **kw: enabled)
    authority = types.SimpleNamespace(persistence=types.SimpleNamespace(scope=types.SimpleNamespace(profile_dir=tmp_path)))
    assert sp.policy_turn_toolsets(authority, _policy(), {}, "sid") == ["terminal", "web"]

    # Off: the frozen set, as upstream.
    live["dashboard"]["apply_to_live_chats"] = False
    assert sp.policy_turn_toolsets(authority, _policy(), {}, "sid") == ["memory", "terminal", "web"]
    live["dashboard"]["apply_to_live_chats"] = True
    # A session's own toolset pick, an editor's MCP set, safe mode and following sessions keep their own way.
    import json as _json
    for p in (_policy(request_json=_json.dumps({"toolsets": ["memory"]})), _policy(editor_mcp_json="{}"),
              _policy(safe_mode=True), _policy(ignore_user_config=True), _policy(source="api")):
        assert sp.policy_turn_toolsets(authority, p, {}, "sid") == ["memory", "terminal", "web"]
    following = _policy(follows_profile=True)
    following.current_toolsets = lambda config: ("web",)
    assert sp.policy_turn_toolsets(authority, following, {}, "sid") == ["web"]
