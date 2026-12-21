import pytest

from tests.agent.test_model_host_routing import MODEL, OPENROUTER, _write_rule, wire
from tests.gateway.test_api_server_host_rule_coverage import model_api


@pytest.mark.parametrize("entrypoint", ["acp", "tui", "cron", "managed"])
def test_first_party_agent_entrypoints_apply_host_rule_to_the_real_turn(wire, model_api, monkeypatch, tmp_path, entrypoint):
    from run_agent import AIAgent
    from agent import title_generator

    _write_rule(wire[0], "deepinfra")
    monkeypatch.setattr(title_generator, "_auto_title_enabled", lambda: False)
    runtime = dict(provider="openrouter", base_url=OPENROUTER, api_mode="chat_completions", api_key="test-key")
    scope = None
    if entrypoint == "acp":
        from acp_adapter.session import SessionManager

        monkeypatch.setattr("hermes_cli.runtime_provider.resolve_runtime_provider", lambda **_: dict(runtime))
        monkeypatch.setattr("hermes_cli.mcp_startup.ensure_mcp_discovery_before_agent_build", lambda **_: None)
        manager = SessionManager()
        monkeypatch.setattr(manager, "_get_db", lambda: None)
        monkeypatch.setattr(manager, "_get_persistence", lambda: None)
        agent = manager._make_agent(session_id="fixture-acp", cwd=str(tmp_path), model=MODEL, enabled_toolsets=[])
    elif entrypoint == "tui":
        from tui_gateway import server

        monkeypatch.setattr(server, "_resolve_agent_model_runtime", lambda *_: (MODEL, dict(runtime)))
        monkeypatch.setattr(server, "_load_enabled_toolsets", lambda *_: [])
        monkeypatch.setattr(server, "_get_db", lambda: None)
        monkeypatch.setattr(server, "_launch_persistence", lambda: None)
        agent = server._make_agent("fixture-tui", "fixture-tui", cwd_override=str(tmp_path))
    elif entrypoint == "cron":
        from cron import scheduler

        setup = scheduler._CronAgentSetup(model=MODEL, runtime=dict(runtime), max_iterations=2)
        monkeypatch.setattr(scheduler, "_resolve_cron_enabled_toolsets", lambda *_: [])
        agent = scheduler._construct_cron_agent(AIAgent, {}, {}, setup, workdir=tmp_path,
                                               session_id="fixture-cron", session_db=None)
    else:
        from agent.host_routing.store import HostRuleStore
        from agent.managed_worker import bootstrap_host_rule_scope

        child = tmp_path / "worker-home"
        child.mkdir()
        _write_rule(HostRuleStore(child), "fireworks")
        monkeypatch.setenv("HERMES_HOME", str(child))
        scope = bootstrap_host_rule_scope({"host_rules_home": str(tmp_path)})
        with scope:
            agent = AIAgent(model=MODEL, enabled_toolsets=[], session_id="fixture-managed", cwd=str(tmp_path), **runtime)
        scope = bootstrap_host_rule_scope({"host_rules_home": str(tmp_path)})
    try:
        if scope is not None:
            with scope:
                result = agent.run_conversation("fixture prompt")
        else:
            result = agent.run_conversation("fixture prompt")
    finally:
        agent.close()
    assert "fixture reply" in (result.get("final_response") or ""), result
    assert len(model_api) == 1
    url, payload = model_api[0]
    assert url == f"{OPENROUTER}/chat/completions"
    assert payload["model"] == MODEL
    assert payload["provider"] == {"only": ["deepinfra"], "allow_fallbacks": False}
