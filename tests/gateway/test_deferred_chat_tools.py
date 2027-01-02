import json
from dataclasses import asdict, replace
from types import SimpleNamespace

import pytest

from agent.tool_executor import _tool_search_scoped_names, execute_tool_calls_sequential
from gateway import session_policy as policy
from hermes_cli.config import atomic_config_write, get_config_path
from persistence_assembly import open_persistence, profile_scope
from run_agent import AIAgent
from tests.fixtures.storage_seed import seed_messages, seed_session
from tools.mcp_tool_agent import persist_agent_tool_names, refresh_agent_mcp_tools, restore_agent_tool_prefix


@pytest.fixture
def chat(tmp_path):
    config = {"platform_toolsets": {"cli": ["terminal", "tts"]},
              "tools": {"tool_search": {"enabled": "on", "listing": "on"}}}
    atomic_config_write(get_config_path(), config)
    saved = policy.build_policy({"source": "gui", "cwd": str(tmp_path)}, config)
    saved = replace(saved, terminal_json=json.dumps({"TERMINAL_ENV": "device"}))
    with open_persistence(profile_scope()) as store:
        seed_session(store, "current", "desktop")
        seed_session(store, "earlier", "cli")
        seed_messages(store, "earlier", {"role": "user", "content": "tundra sparrow"})

        def toggle(enabled):
            selected = ["terminal", "tts"] + (["session_search"] if enabled else [])
            config["platform_toolsets"]["cli"] = selected
            atomic_config_write(get_config_path(), config)
            return selected

        yield SimpleNamespace(persistence=store), saved, toggle


def _agent(authority, saved):
    enabled = policy.policy_turn_toolsets(authority, saved, saved.config(authority), "current")
    return AIAgent(model="test-model", provider="openai", api_key="test-key", base_url="http://127.0.0.1:9/v1",
                   platform=saved.platform, enabled_toolsets=enabled, quiet_mode=True, skip_context_files=True,
                   skip_memory=True, save_trajectories=False, persistence=authority.persistence, session_id="current")


def _invoke(agent, name, args):
    call = SimpleNamespace(id="call-" + name, type="function",
                           function=SimpleNamespace(name=name, arguments=json.dumps(args)))
    messages = []
    execute_tool_calls_sequential(agent, SimpleNamespace(tool_calls=[call]), messages, "task")
    return json.loads(messages[-1]["content"])


def _search(agent):
    return _invoke(agent, "tool_call", {"calls": [{"name": "session_search", "arguments": {"query": "tundra"}}]})


def _check_catalog(agent, enabled):
    catalog = next(d["function"]["description"] for d in agent.tools if d["function"]["name"] == "tool_search")
    assert ("session_search" in catalog) == enabled
    assert ("session_search" in _tool_search_scoped_names(agent)) == enabled
    described = _invoke(agent, "tool_describe", {"names": ["session_search"]})
    assert ("session_search" in described["tools"]) == enabled
    if not enabled:
        assert described["error"] == _search(agent)["error"]
        assert "toolset" in described["error"]
    else:
        result = _search(agent)
        assert result.get("count") == 1, result


def test_restarted_device_chat_uses_current_profile_toolsets(chat):
    authority, saved, toggle = chat
    selected = toggle(True)
    before = policy.build_policy({"source": "gui"}, {"platform_toolsets": {"cli": selected}})
    assert _search(_agent(authority, before))["count"] == 1
    restored = policy.restore_policy(json.loads(json.dumps(asdict(saved))))
    with policy.policy_scope(restored, authority=authority):
        agent = _agent(authority, restored)
        _check_catalog(agent, True)
        assert "session_search" in policy.active_policy().toolsets


@pytest.mark.parametrize("restart", [True, False])
def test_catalog_tracks_deferred_only_changes(chat, restart):
    authority, saved, toggle = chat
    agent = _agent(authority, saved)
    for enabled in (True, False):
        toggle(enabled)
        if restart:
            persist_agent_tool_names(agent)
            pin = authority.persistence.sessions.get("current").tool_pin
            agent = _agent(authority, saved)
            restore_agent_tool_prefix(agent, pin)
        else:
            selected = policy.policy_turn_toolsets(authority, saved, saved.config(authority), "current")
            refresh_agent_mcp_tools(agent, enabled_override=selected, preserve_prefix=True)
        _check_catalog(agent, enabled)


def test_explicit_chat_pick_stays_restricted(chat):
    authority, saved, toggle = chat
    toggle(True)
    pinned = policy.build_policy({"source": "gui", "toolsets": ["terminal", "tts"]}, saved.config(authority))
    _check_catalog(_agent(authority, pinned), False)
