"""Traced created paths (tools/created_paths.py): a Talaria device with the talaria-fstrack helper traces which
files the command's own processes created and adds them to the result (``trace`` and ``created_paths`` items
with source ``trace``). They are the strongest evidence; the command-pattern probe is only the fallback when a
command was not traced. Root-owned ones are never deleted by the tool: the agent runs sudo itself."""

from __future__ import annotations

import json
import os
import subprocess
import types
from pathlib import Path

import pytest

from tools import approval_automode as A
from tools import created_paths as cp


class Agent:
    def __init__(self, session_id="chat-1", subagent_id=None, parent=None, task_id="default"):
        self.session_id = session_id
        self._approval_review_root_session = "chat-1"
        self._inherited_conversation_id = "chat-1"
        self._subagent_id = subagent_id
        self._parent_subagent_id = parent
        self._current_task_id = task_id


def bash(home: Path, uid: str | None = None):
    def run(script: str):
        if uid is not None and script.strip() == "id -u":
            return 0, uid + "\n"
        p = subprocess.run(["bash", "-c", script], capture_output=True, text=True, check=False,
                           env={**os.environ, "HOME": str(home)})
        return p.returncode, p.stdout
    return run


@pytest.fixture()
def home(tmp_path, monkeypatch):
    from tools.terminal_tool_lifecycle import cleanup_all_environments
    monkeypatch.setenv("HERMES_HOME", str(tmp_path / "hermes"))
    h = tmp_path / "home"
    (h / ".cache" / "go-build").mkdir(parents=True)
    (h / "Projects" / "repo").mkdir(parents=True)
    cleanup_all_environments()
    yield h
    cleanup_all_environments()


def _traced(*items, lost=0, more=0, code=0, extra=(), incomplete=False):
    return {"returncode": code, "output": "", "trace": {"mode": "lsm", "more": more, "lost": lost,
                                                         "incomplete": incomplete},
            "created_paths": [{"dir": False, "size": 1, "uid": 1000, "sudo": False, "source": "trace", **i}
                              for i in items] + list(extra)}


def _probe(home, command, cwd=None, bound=None, owners=None):
    backend = bash(home)

    def run(script):
        if owners is not None and "stat -c %u" in script:
            return 0, "1000\n" + "".join(f"{uid}\t{path}\n" for path, uid in owners.items())
        return backend(script)

    probe = cp.CommandProbe(command, cwd, run, bound)
    probe.before()
    return probe


def test_traced_tops_are_recorded_at_any_depth(home):
    cmd = "sudo mkdir -p /opt/thing/x && make"
    result = _traced(
        {"path": f"{home}/.cache/lane", "dir": True, "size": 40},
        {"path": f"{home}/notes.txt"},
        {"path": f"{home}/Projects/new-repo", "dir": True},
        {"path": "/srv/work/out.bin"},
        {"path": "/opt/thing", "dir": True, "uid": 0, "sudo": True},
        {"path": f"{home}/.cache/go-build/ab", "dir": True},  # inside a tool's cache: noise
        {"path": "/var/lib/other/x"},
        extra=[{"path": f"{home}/.cache/pattern-only", "dir": True, "size": 4}])  # no source: not trace
    cp.record_command(Agent(), cmd, result, _probe(home, cmd, bound="/srv/work", owners={"/opt/thing": 0}))
    entries = {e["path"]: e for e in cp.load("chat-1")["entries"]}
    assert set(entries) == {f"{home}/.cache/lane", f"{home}/notes.txt", f"{home}/Projects/new-repo",
                            "/srv/work/out.bin", "/opt/thing", "/var/lib/other/x"}
    lane = entries[f"{home}/.cache/lane"]
    assert lane["source"] == "trace" and lane["tool"] == "terminal" and lane["exact"] is True
    assert lane["dir"] is True and lane["size"] == 40 and lane["command"] == cmd
    assert lane["uid"] == 1000 and lane["sudo"] is False
    assert entries["/opt/thing"]["uid"] == 0 and entries["/opt/thing"]["sudo"] is True
    assert set(cp.own_paths(Agent())) == set(entries)


def test_trace_records_unnamed_deep_worktree(home):
    parent = home / "spare/relift/lanes"
    parent.mkdir(parents=True)
    lane = parent / "new-lane"
    cmd = "bash create-lane.sh"
    probe = _probe(home, cmd)
    lane.mkdir()
    cp.record_command(Agent(), cmd, _traced({"path": str(lane), "dir": True}), probe)
    assert [(e["path"], e["source"]) for e in cp.load("chat-1")["entries"]] == [(str(lane), "trace")]


@pytest.mark.parametrize("size,want", [(4096, 4096), (-1, 0), ("big", 0), (True, 0), (None, 0)])
def test_trace_keeps_only_a_valid_size(home, size, want):
    lane = home / "spare/lanes/sized"
    lane.parent.mkdir(parents=True)
    cmd = "bash create-lane.sh"
    probe = _probe(home, cmd)
    lane.mkdir()
    cp.record_command(Agent(), cmd, _traced({"path": str(lane), "dir": True, "size": size}), probe)
    assert [e["size"] for e in cp.load("chat-1")["entries"]] == [want]


def test_trace_records_a_home_inside_a_temp_root(tmp_path, monkeypatch):
    home = tmp_path / "home"
    (home / ".cache").mkdir(parents=True)
    assert not cp._trace_excluded(str(home / ".cache/hx-check"), str(home))
    assert cp._trace_excluded("/tmp/scratch", str(home))
    assert cp._trace_excluded(str(home / ".cache/go-build/ab"), str(home))


@pytest.mark.parametrize("lost", [0, 1])
def test_trace_excludes_go_build_even_when_named(home, lost):
    path = home / ".cache/go-build/ab"
    cmd = f"mkdir {path}"
    probe = _probe(home, cmd)
    path.mkdir()
    cp.record_command(Agent(), cmd, _traced({"path": str(path), "dir": True}, lost=lost), probe)
    assert cp.own_paths(Agent()) == {}


@pytest.mark.parametrize("shown,more", [(500, 1500), (2000, 0)])
def test_trace_flood_caps_paths_without_claiming_existing_parent(home, monkeypatch, shown, more):
    parent = home / "Projects/repo"
    paths = [str(parent / f"file-{n:04d}") for n in range(shown)]
    agent = Agent(subagent_id="sa-build")
    cmd = "make"
    cp.record_command(agent, cmd, _traced(*[{"path": path} for path in paths], more=more),
                      _probe(home, cmd, bound=str(parent)))
    assert set(cp.own_paths(agent)) == set(paths[:500])
    monkeypatch.setattr(cp, "agent_run", lambda a: None)
    assert json.loads(cp.leftovers_tool("list", agent=agent))["trace_paths_omitted"] == 1500
    assert json.loads(cp.leftovers_tool("list", agent=Agent(subagent_id="sa-other"))).get(
        "trace_paths_omitted", 0) == 0


@pytest.mark.parametrize("lost", [0, 1])
def test_trace_excludes_paths_owned_by_other_users(home, lost):
    candidate = home / ".cache/foreign"
    cmd = f"mkdir {candidate}"
    probe = _probe(home, cmd, owners={candidate: 1234})
    candidate.mkdir()
    cp.record_command(Agent(), cmd, _traced({"path": str(candidate), "uid": 0, "sudo": True}, lost=lost), probe)
    assert cp.own_paths(Agent()) == {}


def test_trace_excludes_the_cache_root_but_not_a_similar_name(home):
    cache = home / ".cache/go-build"
    nearby = home / ".cache/go-build-notes/result"
    result = _traced({"path": str(cache), "dir": True}, {"path": str(nearby)})
    cp.record_command(Agent(), "make", result, _probe(home, "make"))
    assert cp.own_paths(Agent()) == {str(nearby): False}


def test_vanished_trace_does_not_claim_a_cache_path(home):
    scratch = home / ".cache/go-build/temp"
    cmd = f"mkdir {scratch} && rmdir {scratch}"
    result = _traced()
    result["vanished_paths"] = [{"path": str(scratch), "uid": 1000, "source": "trace"}]
    cp.record_command(Agent(), cmd, result, _probe(home, cmd))
    assert cp.own_paths(Agent()) == {}


def test_a_trace_replaces_the_pattern_probe(home):
    """With a trace the command's words do not record anything themselves: the pattern list is the fallback."""
    cmd = f"mkdir -p {home}/.cache/made"
    probe = _probe(home, cmd)
    subprocess.run(["bash", "-c", cmd], check=True)
    cp.record_command(Agent(), cmd, _traced(), probe)
    assert cp.load("chat-1")["entries"] == []


def test_without_a_trace_the_pattern_probe_records(home):
    cmd = f"mkdir -p {home}/.cache/made"
    probe = _probe(home, cmd)
    subprocess.run(["bash", "-c", cmd], check=True)
    cp.record_command(Agent(), cmd, {"returncode": 0, "output": "", "created_paths": [
        {"path": f"{home}/.cache/stray", "source": "trace"}]}, probe)
    assert [(e["path"], e["source"]) for e in cp.load("chat-1")["entries"]] == [(f"{home}/.cache/made", "command")]


def test_a_trace_that_lost_events_adds_the_pattern_items(home):
    cmd = f"mkdir -p {home}/.cache/made"
    probe = _probe(home, cmd)
    subprocess.run(["bash", "-c", cmd], check=True)
    cp.record_command(Agent(), cmd, _traced({"path": f"{home}/.cache/other", "dir": True}, lost=3), probe)
    assert sorted((e["path"], e["source"]) for e in cp.load("chat-1")["entries"]) == [
        (f"{home}/.cache/made", "command"), (f"{home}/.cache/other", "trace")]



def test_an_incomplete_trace_adds_the_pattern_items(home):
    cmd = f"mkdir -p {home}/.cache/made"
    probe = _probe(home, cmd)
    subprocess.run(["bash", "-c", cmd], check=True)
    cp.record_command(Agent(), cmd, _traced({"path": f"{home}/.cache/other", "dir": True}, incomplete=True), probe)
    assert sorted((e["path"], e["source"]) for e in cp.load("chat-1")["entries"]) == [
        (f"{home}/.cache/made", "command"), (f"{home}/.cache/other", "trace")]

def test_a_failed_traced_command_still_records_what_it_made(home):
    cp.record_command(Agent(), "make", _traced({"path": f"{home}/.cache/half", "dir": True}, code=2),
                      _probe(home, "make"))
    assert [e["path"] for e in cp.load("chat-1")["entries"]] == [f"{home}/.cache/half"]


def test_a_malformed_trace_item_is_skipped(home):
    result = _traced({"path": f"{home}/.cache/ok"}, {"path": "relative/x"}, {"path": f"{home}/bad\nname"},
                     {"path": f"{home}/.cache/s", "sudo": "yes", "uid": "0"})
    cp.record_command(Agent(), "make", result, _probe(home, "make"))
    entries = {e["path"]: e for e in cp.load("chat-1")["entries"]}
    assert set(entries) == {f"{home}/.cache/ok"}


def test_trace_entries_survive_a_reload(home):
    """A traced path the command's words never named is still proven: load() keeps it."""
    cp.record_command(Agent(), "make", _traced({"path": f"{home}/.cache/built", "dir": True}),
                      _probe(home, "make"))
    assert cp.purge_unproven()["dropped"] == 0
    assert [e["source"] for e in cp.load("chat-1")["entries"]] == ["trace"]


def test_a_root_owned_trace_is_not_deleted_by_the_tool(home, monkeypatch):
    agent = Agent()
    monkeypatch.setattr(cp, "agent_run", lambda a: bash(home, uid="1000"))
    root_dir = home / ".cache" / "rootbuild"
    root_dir.mkdir()
    zero = home / ".cache" / "zero"
    zero.mkdir()
    cp.record_command(agent, "sudo make", _traced({"path": str(root_dir), "dir": True, "uid": 0, "sudo": True},
                                                  {"path": str(zero), "dir": True, "uid": 0}),
                      _probe(home, "sudo make", owners={root_dir: 0}))
    out = cp.delete(agent, [str(root_dir), str(zero)])
    assert out["deleted"] == [] and set(out["refused"]) == {str(root_dir), str(zero)}
    for p in (root_dir, zero):
        why = out["refused"][str(p)]
        assert why.startswith("root-owned, needs sudo") and f"sudo rm -rf -- {p}" in why
        assert p.exists()
    assert all("decision" not in e for e in cp.load("chat-1")["entries"])
    assert sorted(e["path"] for e in cp.pending(agent)) == sorted([str(root_dir), str(zero)])
    rows = {r["path"]: r for r in json.loads(cp.leftovers_tool("list", agent=agent))["entries"]}
    assert rows[str(root_dir)]["sudo"] is True


def test_uid_0_is_not_sudo_for_a_root_backend(home, monkeypatch):
    agent = Agent()
    monkeypatch.setattr(cp, "agent_run", lambda a: bash(home, uid="0"))
    made = home / ".cache" / "asroot"
    made.mkdir()
    cp.record_command(agent, "make", _traced({"path": str(made), "dir": True, "uid": 0}), _probe(home, "make"))
    out = cp.delete(agent, [str(made)])
    assert out["deleted"] == [str(made)] and not made.exists()


# --- the approval review -------------------------------------------------------------------------------------

@pytest.fixture()
def judge():
    calls = []

    def complete(stage, system, user, max_tokens):
        calls.append(stage)
        return "<block>yes</block>" if stage == 1 else \
            "<block>yes</block><category>Irreversible Local Destruction</category><reason>not its own</reason>"

    A.set_complete_override(complete)
    yield calls
    A.set_complete_override(None)


def _review_agent(task, sid):
    return types.SimpleNamespace(session_id=sid, _current_task_id=task, _process_owner_task_ids={task},
                                 _approval_review_messages=[], _session_db=None, _subagent_id=None,
                                 _parent_subagent_id=None, _inherited_conversation_id="chat-1",
                                 _approval_review_root_session=None)


def test_deleting_an_own_traced_path_needs_no_card(judge, home, monkeypatch):
    monkeypatch.setenv("HOME", str(home))
    root = _review_agent("turn-root", "sess-root")
    traced = home / ".cache" / "rootbuild"
    written = home / ".cache" / "written"
    cp.record_command(root, "sudo make", _traced({"path": str(traced), "dir": True, "uid": 0, "sudo": True}),
                      _probe(home, "sudo make", owners={traced: 0}))
    cp.record(root, [{"path": str(written), "dir": True}], "write_file")
    for command in (f"rm -rf -- {traced}", f"sudo rm -rf -- {traced}", f"sudo -n rm -rf {traced}/sub",
                    f"sudo rm -rf -- {traced} {traced}/a"):
        assert A.review("terminal", {"command": command}, agent=root, cwd=None).decision == "allow", command
    assert judge == []
    # sudo only for a traced path; never for another chat's or an unrecorded one
    for command in (f"sudo rm -rf -- {written}", f"sudo rm -rf -- {home}/.cache/other",
                    f"sudo -u bob rm -rf -- {traced}", f"sudo rm -rf -- {home / '.cache'}"):
        assert A.review("terminal", {"command": command}, agent=root, cwd=None).decision == "block", command
    other = _review_agent("turn-x", "sess-x")
    other._inherited_conversation_id = "chat-2"
    assert A.review("terminal", {"command": f"sudo rm -rf -- {traced}"}, agent=other, cwd=None).decision == "block"


# --- delete by ~ and twice -----------------------------------------------------------------------------------

def test_a_traced_path_is_deleted_by_its_own_chat_named_with_a_tilde(home, monkeypatch):
    agent = Agent()
    monkeypatch.setattr(cp, "agent_run", lambda a: bash(home))
    made = home / ".cache" / "hx-check"
    (made).mkdir()
    (made / "x").write_text("1")
    cp.record_command(agent, "mkdir x", _traced({"path": str(made), "dir": True}), _probe(home, "mkdir x"))
    out = json.loads(cp.leftovers_tool("delete", paths=["~/.cache/hx-check"], agent=agent))
    assert out == {"ok": True, "deleted": [str(made)], "methods": {str(made): "rm"}, "refused": {}, "unknown": []}
    assert not made.exists()
    # a second delete finds it gone and says so, instead of calling it unproven
    again = json.loads(cp.leftovers_tool("delete", paths=["~/.cache/hx-check", str(made), "$HOME/.cache/hx-check"],
                                         agent=agent))
    assert again["ok"] is True and again["deleted"] == [] and again["refused"] == {}
    assert again["already_gone"] == [str(made)]


def test_another_chat_cannot_delete_a_traced_path_by_tilde(home, monkeypatch):
    agent = Agent()
    monkeypatch.setattr(cp, "agent_run", lambda a: bash(home))
    made = home / ".cache" / "hx-check"
    made.mkdir()
    cp.record_command(agent, "mkdir x", _traced({"path": str(made), "dir": True}), _probe(home, "mkdir x"))
    other = Agent(session_id="chat-2")
    other._approval_review_root_session = other._inherited_conversation_id = "chat-2"
    out = json.loads(cp.leftovers_tool("delete", paths=["~/.cache/hx-check", str(made)], agent=other))
    assert out["ok"] is False and out["deleted"] == [] and made.exists()
    assert set(out["refused"]) == {str(made)}


def test_the_disk_matches_the_delete_result(home, monkeypatch):
    agent = Agent()
    monkeypatch.setattr(cp, "agent_run", lambda a: bash(home))
    made = home / ".cache" / "hx-check"
    made.mkdir()
    cp.record_command(agent, "mkdir x", _traced({"path": str(made), "dir": True}), _probe(home, "mkdir x"))
    made.rmdir()
    made.mkdir()  # recreated by someone else after a delete would have run: still deletable, it is the same path
    out = cp.delete(agent, ["~/.cache/hx-check"])
    assert out["deleted"] == [str(made)] and not made.exists()
    made.mkdir()  # a new folder at a path already deleted by this chat is not claimed as gone
    out = cp.delete(agent, [str(made)])
    assert out["ok"] is False and out["deleted"] == [] and made.exists()
