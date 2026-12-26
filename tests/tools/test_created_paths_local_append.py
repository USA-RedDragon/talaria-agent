"""Ordinary local appends skip only the redundant HOME shell, not tracking."""

import shlex
from contextlib import contextmanager
from pathlib import Path
from types import SimpleNamespace

import pytest

from agent.subagent_lifecycle import bind_subagent_parent
from hermes_constants import reset_hermes_home_override, set_hermes_home_override
from tools import created_paths as cp
from tools.environments.base import shell_state_scope
from tools.environments.local import LocalEnvironment
from tools.terminal_tool import _created_probe, _record_created

pytestmark = pytest.mark.platforms("linux")


@contextmanager
def _local_append_env(tmp_path, monkeypatch):
    home = tmp_path / "shell home"
    home.mkdir()
    monkeypatch.setenv("HOME", str(home))
    monkeypatch.setenv("HERMES_HOME", str(tmp_path / "state"))
    monkeypatch.setenv("HERMES_REAL_HOME", str(home))
    monkeypatch.setenv("TERMINAL_HOME_MODE", "real")
    env = LocalEnvironment(cwd=str(home))
    assert env._snapshot_ready
    assert env.execute(f"export HOME={shlex.quote(str(home))}")["returncode"] == 0
    launched = []
    run_bash = env._run_bash

    def observe(script, **kwargs):
        launched.append(script)
        return run_bash(script, **kwargs)

    monkeypatch.setattr(env, "_run_bash", observe)
    try:
        yield home, env, launched
    finally:
        env.cleanup()


@pytest.fixture
def local_append(tmp_path, monkeypatch):
    with _local_append_env(tmp_path, monkeypatch) as fixture:
        yield fixture


def test_local_absolute_append_uses_one_preflight_shell(local_append):
    home, env, launched = local_append
    target = home / "log with ' quotes"
    command = f"printf '%s\\n' payload >> {shlex.quote(str(target))}"
    agent = SimpleNamespace(session_id="synthetic-append")
    with bind_subagent_parent(agent):
        probe = _created_probe(command, env, str(home), None)
        assert probe is not None
        assert probe.home == str(home)
        assert probe.missing == {str(target): str(target)}
        assert len(launched) == 1, "standalone HOME shell in addition to the existence preflight"
        result = env.execute(command, cwd=str(home))
        _record_created(command, result, probe)
    assert result["returncode"] == 0
    assert target.read_text() == "payload\n"
    assert cp.device_home(agent) == str(home)
    assert cp.own_paths(agent) == {str(target): False}


def test_local_existing_absolute_append_needs_no_home_shell(local_append):
    home, env, launched = local_append
    target = home.parent / "logical"
    target.write_text("start\n")
    command = f"printf 'DONE_WORKER_0 1\\n' >> {shlex.quote(str(target))}; printf '%04d' 0"
    agent = SimpleNamespace(session_id="synthetic-existing-append")
    with bind_subagent_parent(agent):
        probe = _created_probe(command, env, str(home), str(home.parent))
        assert probe is not None
        assert probe.home == str(home)
        assert probe.missing == {}
        assert len(launched) == 0, "the preflight launched a HOME-only shell for an existing file"
        result = env.execute(command, cwd=str(home))
        _record_created(command, result, probe)
    assert len(launched) == 1
    assert result["returncode"] == 0 and result["output"].strip() == "0000"
    assert target.read_text() == "start\nDONE_WORKER_0 1\n"
    assert cp.device_home(agent) == str(home)
    assert cp.own_paths(agent) == {}


def test_local_append_observes_home_exported_in_selected_shell_state(local_append):
    home, env, launched = local_append
    other = home.parent / "other shell home"
    other.mkdir()
    target = other / "log"
    command = f"echo text >> {shlex.quote(str(target))}"
    agent = SimpleNamespace(session_id="synthetic-changing-home")

    with bind_subagent_parent(agent):
        original = home / "existing log"
        original.touch()
        warm_command = f"echo text >> {shlex.quote(str(original))}"
        warm = _created_probe(warm_command, env, str(home), None)
        _record_created(warm_command, env.execute(warm_command, cwd=str(home)), warm)
        assert cp.device_home(agent) == str(home)
        with shell_state_scope(("synthetic-ancestor",)):
            result = env.execute(f"export HOME={shlex.quote(str(other))}", cwd=str(home))
            assert result["returncode"] == 0
        with shell_state_scope(("synthetic-task", "synthetic-ancestor")):
            launched.clear()
            probe = _created_probe(command, env, str(home), None)
            assert probe.home == str(other)
            assert probe.missing == {str(target): str(target)}
            assert len(launched) == 1  # Inherited/changed HOME stays on the shell path, with the path probe.
            result = env.execute(command, cwd=str(home))
            _record_created(command, result, probe)
        assert cp.device_home(agent) == str(other)
        assert cp.own_paths(agent) == {str(target): False}


def test_local_append_startup_can_override_a_plain_home_snapshot(local_append, monkeypatch):
    home, env, launched = local_append
    other = home.parent / "startup home"
    other.mkdir()
    startup = home / "startup"
    startup.write_text(f"readonly HOME={shlex.quote(str(other))}\n")
    monkeypatch.setenv("BASH_ENV", str(startup))
    target = other / "log from startup"
    command = f"echo text >> {shlex.quote(str(target))}"
    agent = SimpleNamespace(session_id="synthetic-startup-home")
    with bind_subagent_parent(agent):
        probe = _created_probe(command, env, str(home), None)
        assert probe.home == str(other)
        assert probe.missing == {str(target): str(target)}
        assert len(launched) == 1
        result = env.execute(command, cwd=str(home))
        _record_created(command, result, probe)
    assert cp.device_home(agent) == str(other)
    assert cp.own_paths(agent) == {str(target): False}


def test_local_append_does_not_interpret_opaque_shell_snapshot(local_append):
    home, env, launched = local_append
    other = home.parent / "opaque home"
    other.mkdir()
    snapshot = Path(env._shell_state_paths()[0])
    with snapshot.open("a") as script:
        script.write(f"export HOME={shlex.quote(str(other))}\n")
    command = f"echo text >> {shlex.quote(str(other / 'log'))}"
    with bind_subagent_parent(SimpleNamespace(session_id="synthetic-opaque-snapshot")):
        probe = _created_probe(command, env, str(home), None)
    assert probe.home == str(other) and len(launched) == 1


def test_local_append_keeps_home_evidence_in_its_profile(local_append, monkeypatch):
    home, env, launched = local_append
    agent = SimpleNamespace(session_id="same-synthetic-session-id")
    target = home / "shared log"
    target.write_text("start\n")
    command = f"echo text >> {shlex.quote(str(target))}"
    monkeypatch.setenv("TERMINAL_HOME_MODE", "profile")
    profiles = [home.parent / name for name in ("first profile", "second profile")]
    for profile in profiles:
        (profile / "home").mkdir(parents=True)
        token = set_hermes_home_override(profile)
        try:
            with shell_state_scope((profile.name,)), bind_subagent_parent(agent):
                expected_home = profile / "home"
                assert env.execute(f"export HOME={shlex.quote(str(expected_home))}")["returncode"] == 0
                launched.clear()
                probe = _created_probe(command, env, str(home), None)
                assert probe.home == str(expected_home) and launched == []
                _record_created(command, env.execute(command, cwd=str(home)), probe)
                assert cp.own_paths(agent) == {}
        finally:
            reset_hermes_home_override(token)
    for profile in reversed(profiles):
        token = set_hermes_home_override(profile)
        try:
            assert cp.device_home(agent) == str(profile / "home")
        finally:
            reset_hermes_home_override(token)
    assert target.read_text() == "start\ntext\ntext\n"


def test_local_append_does_not_claim_a_path_after_foreground_failure(local_append):
    home, env, launched = local_append
    target = home / "created but failed"
    command = f"echo text >> {shlex.quote(str(target))}; false"
    agent = SimpleNamespace(session_id="synthetic-failed-append")
    with bind_subagent_parent(agent):
        probe = _created_probe(command, env, str(home), None)
        assert probe.missing == {str(target): str(target)} and len(launched) == 1
        result = env.execute(command, cwd=str(home))
        _record_created(command, result, probe)
    assert result["returncode"] == 1 and target.read_text() == "text\n"
    assert cp.own_paths(agent) == {}


def test_local_append_skips_home_shell_beside_a_bridged_secret_shaped_export(tmp_path, monkeypatch):
    # The gateway's config bridge always exports this credential-shaped name, often empty, so the
    # shell hands it off in memory; that must not disable the skip for every gateway terminal.
    monkeypatch.setenv("TERMINAL_DOCKER_SHARED_CONTAINER_KEY", "")
    with _local_append_env(tmp_path, monkeypatch) as (home, env, launched):
        assert "TERMINAL_DOCKER_SHARED_CONTAINER_KEY" in env._secret_handoff.names()
        target = home / "bridged log"
        command = f"echo text >> {shlex.quote(str(target))}"
        with bind_subagent_parent(SimpleNamespace(session_id="synthetic-bridged-key")):
            probe = _created_probe(command, env, str(home), None)
        assert probe.home == str(home) and probe.missing == {str(target): str(target)}
        assert len(launched) == 1


def test_local_append_defers_when_home_is_a_handed_off_secret(local_append, tmp_path):
    home, env, launched = local_append
    state = tmp_path / "state"
    state.mkdir(exist_ok=True)
    (state / ".env").write_text(f"HOME={shlex.quote(str(home))}\n")
    assert env.execute(f"export HOME={shlex.quote(str(home))}")["returncode"] == 0
    assert "HOME" in env._secret_handoff.names()
    command = f"echo text >> {shlex.quote(str(home / 'secret home log'))}"
    launched.clear()
    with bind_subagent_parent(SimpleNamespace(session_id="synthetic-secret-home")):
        probe = _created_probe(command, env, str(home), None)
    assert probe.home == str(home) and len(launched) == 1


def test_local_append_does_not_observe_home_from_an_unusable_cwd(local_append):
    home, env, launched = local_append
    cwd = str(home / "nonexistent directory")
    target = home / "not created"
    command = f"echo text >> {shlex.quote(str(target))}"
    agent = SimpleNamespace(session_id="synthetic-dead-cwd")
    with bind_subagent_parent(agent):
        probe = _created_probe(command, env, cwd, None)
        assert probe.home == "" and probe.missing == {} and len(launched) == 1
        result = env.execute(command, cwd=cwd)
        _record_created(command, result, probe)
    assert result["returncode"] == 126 and not target.exists()
    assert cp.device_home(agent) == "" and cp.own_paths(agent) == {}