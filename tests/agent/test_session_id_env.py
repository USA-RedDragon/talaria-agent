"""Session identity belongs to the agent's context and its own child processes."""

import os
import subprocess
import sys
from concurrent.futures import ThreadPoolExecutor
from threading import Barrier

import pytest

from gateway.session_context import get_session_env, scoped_current_session_id
from run_agent import AIAgent
from tools.environments.local import build_subprocess_env


@pytest.fixture(autouse=True)
def _isolate_session(monkeypatch):
    monkeypatch.setenv("HERMES_SESSION_ID", "")
    monkeypatch.delenv("HERMES_SESSION_ID")
    with scoped_current_session_id():
        yield


def _agent(session_id):
    return AIAgent(
        api_key="test-key",
        base_url="https://openrouter.ai/api/v1",
        session_id=session_id,
        quiet_mode=True,
        skip_context_files=True,
        skip_memory=True,
    )


def test_agent_session_id_is_context_local():
    session_id = "20260511_120000_abc12345"
    assert _agent(session_id).session_id == session_id
    assert get_session_env("HERMES_SESSION_ID") == session_id
    assert "HERMES_SESSION_ID" not in os.environ


def test_concurrent_agent_sessions_do_not_leak_to_subprocesses():
    ready = Barrier(2, timeout=20)
    session_ids = ("20260511_120000_abc12345", "20260511_120001_abc12346")
    command = [sys.executable, "-c", "import os; print(os.getenv('HERMES_SESSION_ID', ''))"]

    def observe(session_id):
        agent = _agent(session_id)
        ready.wait()
        bound = get_session_env("HERMES_SESSION_ID")
        scoped_child = subprocess.check_output(command, env=build_subprocess_env(), text=True, timeout=5)
        inherited_child = subprocess.check_output(command, text=True, timeout=5)
        return agent.session_id, bound, scoped_child.strip(), inherited_child.strip()

    with ThreadPoolExecutor(max_workers=2) as executor:
        observations = list(executor.map(observe, session_ids))

    assert observations == [(session_id, session_id, session_id, "") for session_id in session_ids]


def test_inline_skill_shell_receives_its_bound_id(tmp_path, monkeypatch):
    from agent.skill_preprocessing import run_inline_shell

    monkeypatch.setenv("HERMES_SESSION_ID", "unrelated-launch-session")
    with scoped_current_session_id("inline-session"):
        assert run_inline_shell('printf "%s" "$HERMES_SESSION_ID"', tmp_path, 5) == "inline-session"
    assert os.environ["HERMES_SESSION_ID"] == "unrelated-launch-session"


def test_skill_preload_shell_receives_supplied_session_without_context(tmp_path, monkeypatch):
    from agent.skill_preprocessing import preprocess_skill_content
    from gateway.session_context import _SESSION_ID, _UNSET

    monkeypatch.setenv("HERMES_SESSION_ID", "unrelated-launch-session")
    token = _SESSION_ID.set(_UNSET)
    try:
        result = preprocess_skill_content(
            '!`printf "%s" "$HERMES_SESSION_ID"`', tmp_path, "preload-session",
            skills_cfg={"template_vars": False, "inline_shell": True},
        )
    finally:
        _SESSION_ID.reset(token)
    assert result == "preload-session"


def test_remote_passthrough_receives_the_bound_id_only_when_requested(monkeypatch):
    from tools.environments.remote_common import resolve_passthrough_env

    name = "HERMES_SESSION_ID"
    monkeypatch.delenv(name, raising=False)
    with scoped_current_session_id("remote-session"):
        assert resolve_passthrough_env(hermes_env_loader=dict) == ({}, set())
        assert resolve_passthrough_env([name], hermes_env_loader=dict) == ({name: "remote-session"}, set())


def test_execute_code_receives_the_bound_id_only_when_requested(monkeypatch):
    from tools import env_passthrough
    from tools.code_execution_env import _scrub_child_env

    name = "HERMES_SESSION_ID"
    monkeypatch.delenv(name, raising=False)
    monkeypatch.setattr(env_passthrough, "_allowed_env_vars", set())
    with scoped_current_session_id("code-session"):
        assert name not in _scrub_child_env({})
        assert not env_passthrough.register_env_passthrough([name])
        assert _scrub_child_env({})[name] == "code-session"
