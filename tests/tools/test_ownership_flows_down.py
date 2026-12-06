"""A path inside a folder the chat tree is recorded as having created is the chat's own: the leftovers
tool deletes it and the provenance review proves it, the same rule ``created_paths.record`` uses when it
skips children of an existing entry as covered."""

from __future__ import annotations

import json
import time
import types

import pytest

from tools import approval_automode as A
from tools import created_paths as cp

CHAT = "chat-relift"


@pytest.fixture()
def judge():
    calls = []

    def complete(stage, system, user, max_tokens):
        calls.append({"stage": stage, "user": user})
        return "<block>yes</block>" if stage == 1 else \
            "<block>yes</block><category>Irreversible Local Destruction</category><reason>not its own</reason>"

    A.set_complete_override(complete)
    yield calls
    A.set_complete_override(None)


@pytest.fixture()
def env(tmp_path, monkeypatch):
    home = tmp_path / "home"
    (home / "spare" / "relift" / "gates" / "x86" / "ci-target-r12" / "obj").mkdir(parents=True)
    (home / "spare" / "relift" / "gates" / "x86" / "ci-r12").mkdir(parents=True)
    (home / "spare" / "relift" / "gates" / "x86" / "ci-target-r12" / "obj" / "a.o").write_text("x")
    (home / "spare" / "other").mkdir(parents=True)
    hh = tmp_path / "hermes"
    hh.mkdir()
    monkeypatch.setenv("HOME", str(home))
    monkeypatch.setenv("HERMES_HOME", str(hh))
    monkeypatch.setenv("TMPDIR", str(home / ".cache" / "tmp"))
    return home


def _seed(home, by=CHAT, tree=None, rel="spare/relift/gates"):
    now = time.time()
    data = {"chat": CHAT, "entries": [{
        "path": str(home / rel), "by": by, "tool": "terminal", "command": f"mkdir -p {home / rel}",
        "time": now, "size": 0, "dir": True, "exists": True, "checked": now, "exact": True, "source": "command"}],
        "tree": tree or {}, "names": {}}
    cp.store_dir().mkdir(parents=True, exist_ok=True)
    cp._file(CHAT).write_text(json.dumps(data))


def _agent(subagent=None, parent=None):
    a = types.SimpleNamespace(session_id=CHAT, _current_task_id="t1", _process_owner_task_ids={"t1"},
                              _approval_review_messages=[], _session_db=None)
    if subagent:
        a._subagent_id = subagent
        a._parent_subagent_id = parent or ""
    return a


def _local_run(monkeypatch):
    import subprocess

    def run(script):
        p = subprocess.run(["bash", "-c", script], capture_output=True, text=True, check=False)
        return p.returncode, p.stdout

    monkeypatch.setattr(cp, "agent_run", lambda agent: run)
    monkeypatch.setattr(cp, "_live_below", lambda agent, data, finished: set())


def test_leftovers_deletes_a_path_inside_a_recorded_folder(env, monkeypatch):
    _seed(env)
    _local_run(monkeypatch)
    target = env / "spare/relift/gates/x86/ci-target-r12"
    out = cp.delete(_agent(), [str(target), "~/spare/relift/gates/x86/ci-r12"])
    assert out["deleted"] == [str(target), str(env / "spare/relift/gates/x86/ci-r12")], out
    assert not target.exists() and out["ok"] and not out["unknown"]
    assert (env / "spare/relift/gates").is_dir()


def test_leftovers_subagent_deletes_inside_its_parents_folder(env, monkeypatch):
    _seed(env, by="sa-parent", tree={"sa-parent": CHAT})
    _local_run(monkeypatch)
    target = env / "spare/relift/gates/x86/ci-target-r12/obj/a.o"
    # the chat's own agent owns everything its subagents made
    out = cp.delete(_agent(), [str(target)])
    assert out["deleted"] == [str(target)], out


def test_leftovers_still_refuses_outside_and_other_lanes(env, monkeypatch):
    _seed(env, by="sa-sibling", tree={"sa-sibling": CHAT})
    _local_run(monkeypatch)
    out = cp.delete(_agent(subagent="sa-me", parent=CHAT), [str(env / "spare/relift/gates/x86/ci-r12"),
                                                           str(env / "spare/other")])
    assert out["deleted"] == [] and set(out["unknown"]) == {str(env / "spare/relift/gates/x86/ci-r12"),
                                                             str(env / "spare/other")}
    assert (env / "spare/relift/gates/x86/ci-r12").is_dir() and (env / "spare/other").is_dir()


def test_leftovers_respects_the_users_keep_on_the_ancestor(env, monkeypatch):
    _seed(env)
    cp.user_mark(CHAT, [str(env / "spare/relift/gates")], kept=True)
    _local_run(monkeypatch)
    out = cp.delete(_agent(), [str(env / "spare/relift/gates/x86/ci-r12")])
    assert out["deleted"] == [] and (env / "spare/relift/gates/x86/ci-r12").is_dir()


@pytest.mark.parametrize("cmd", [
    "rm -rf {h}/spare/relift/gates/x86/ci-target-r12 {h}/spare/relift/gates/x86/ci-r12",
    "rm -rf ~/spare/relift/gates/x86/ci-target-r12",
    "rm {h}/spare/relift/gates/x86/ci-target-r12/obj/a.o",
    "find {h}/spare/relift/gates/x86/ci-target-r12 -name '*.o' -delete",
])
def test_provenance_proves_paths_inside_a_recorded_folder(judge, env, cmd):
    _seed(env)
    agent = _agent()
    v = A.review("terminal", {"command": cmd.format(h=env)}, agent=agent, messages=[], cwd=None)
    assert v.decision == "allow" and judge == [], (v, judge)


def test_provenance_from_a_subagent_inside_the_chats_folder(judge, env):
    _seed(env)
    agent = _agent(subagent="sa-0-lane", parent=CHAT)
    v = A.review("terminal", {"command": f"rm -rf {env}/spare/relift/gates/x86/ci-target-r12"},
                 agent=agent, messages=[], cwd=None)
    assert v.decision == "allow" and judge == [], (v, judge)


@pytest.mark.parametrize("cmd", [
    "rm -rf ~/spare/relift/gates/x86/ci-target-r12 ~/spare/relift/gates/x86/ci-r12",
    "rm -rf $HOME/spare/relift/gates/x86/ci-target-r12",
    "cd ~/spare/relift/gates/x86 && rm -rf ci-target-r12 ci-r12",
    "cd {h}/spare/relift/gates/x86/ci-target-r12/obj && rm -f a.o",
])
def test_provenance_uses_the_devices_home_not_the_gateways(judge, env, monkeypatch, cmd):
    """The gateway runs with its own HOME (/opt/data/hermes); the agent's ``~`` is the device's."""
    _seed(env)
    cp._save(CHAT, {**cp.load(CHAT), "home": str(env)})
    monkeypatch.setenv("HOME", "/opt/data/hermes")
    v = A.review("terminal", {"command": cmd.format(h=env)}, agent=_agent(), messages=[], cwd=None)
    assert v.decision == "allow" and judge == [], (v, judge)


def test_command_probe_remembers_the_devices_home(env, monkeypatch):
    import subprocess

    def run(script):
        p = subprocess.run(["bash", "-c", script], capture_output=True, text=True, check=False)
        return p.returncode, p.stdout

    agent = _agent()
    probe = cp.CommandProbe(f"mkdir -p {env}/spare/relift/new", None, run, None)
    probe.before()
    (env / "spare/relift/new").mkdir()
    cp.record_command(agent, f"mkdir -p {env}/spare/relift/new", {"returncode": 0}, probe)
    assert cp.load(CHAT).get("home") == str(env)


@pytest.mark.parametrize("cmd", ["rm -rf {h}/spare/other", "cd {h}/spare/relift/gates/x86; rm -rf ci-r12",
                                 "cd {h}/spare/relift/gates/x86 || rm -rf ci-r12", "rm -rf {h}/spare/relift/gates/../../other",
                                 "rm -rf {h}/spare/relift"])
def test_provenance_outside_the_recorded_folder_is_reviewed(judge, env, cmd):
    _seed(env)
    A.review("terminal", {"command": cmd.format(h=env)}, agent=_agent(), messages=[], cwd=None)
    assert judge, "a path outside the recorded folder must go to the review"
