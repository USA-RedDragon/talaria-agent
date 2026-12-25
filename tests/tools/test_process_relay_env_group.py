"""Relayed sandbox processes the next gateway takes over share one poller per environment.

``_reattach_env_session`` built a fresh environment for every relayed process, and the poller group is keyed by the
environment object, so sixty relayed processes ran sixty poller threads.
"""

import threading
from types import SimpleNamespace

import pytest

import tools.process_registry as pr
import tools.process_registry_restart_handoff as handoff
from tools.process_registry import ProcessRegistry

COUNT = 60


class _Env:
    def __init__(self):
        self.release = threading.Event()

    def execute(self, command, cwd="", timeout=None, **kwargs):
        self.release.wait(5)
        return {"output": "", "returncode": 0}


@pytest.fixture()
def registry(monkeypatch):
    monkeypatch.setattr("hermes_cli.process_identity._update_supervised_pgids", lambda verb, pgids: None)
    monkeypatch.setattr(pr, "ENV_POLL_INTERVAL_SECONDS", 0.2)
    reg = ProcessRegistry()
    monkeypatch.setattr(reg, "_write_checkpoint", lambda: None)
    monkeypatch.setattr(reg, "_ensure_stall_thread", lambda: None)
    return reg


def _session(i, parent="parent-1", cwd="/work", task_id="t1"):
    return pr.ProcessSession(id=f"proc_r{i:04d}", command=f"sleep {i}", task_id=task_id, cwd=cwd,
                             parent_session_id=parent, started_at=0.0)


def _reattach(registry, monkeypatch, sessions):
    built = []

    def environment_for(backend, session):
        env = _Env()
        built.append(env)
        return env
    monkeypatch.setattr(handoff, "_environment_for", environment_for)
    state = {"kind": handoff.ENV_KIND, "files": ["/l", "/p", "/e"], "backend": "device", "offset": 0}
    for s in sessions:
        assert registry._reattach_env_session(s, dict(state))
    return built


def _pollers():
    return [t for t in threading.enumerate() if t.name.startswith("proc-poller-")]


def _finish(sessions, built):
    for s in sessions:
        s.exited = True
    for env in built:
        env.release.set()


def test_sixty_relayed_processes_share_one_poller(registry, monkeypatch):
    before = len(_pollers())
    sessions = [_session(i) for i in range(COUNT)]
    built = _reattach(registry, monkeypatch, sessions)
    try:
        assert len(_pollers()) - before == 1
        assert len(built) == 1
        assert len({id(s.env_ref) for s in sessions}) == 1
    finally:
        _finish(sessions, built)


def test_processes_of_different_conversations_keep_separate_environments(registry, monkeypatch):
    sessions = [_session(0, parent="a"), _session(1, parent="b"), _session(2, cwd="/other"), _session(3, task_id="t2")]
    built = _reattach(registry, monkeypatch, sessions)
    try:
        assert len(built) == 4
        assert len({id(s.env_ref) for s in sessions}) == 4
    finally:
        _finish(sessions, built)
