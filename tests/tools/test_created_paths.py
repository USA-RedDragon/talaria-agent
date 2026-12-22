"""Paths the agents of a chat created (tools/created_paths.py): what each source records, and what it never
records (paths that existed before, paths outside the watched folders)."""

from __future__ import annotations

import json
import os
import subprocess
from pathlib import Path

import pytest

from agent.subagent_lifecycle import bind_subagent_parent
from tools import created_paths as cp


class Agent:
    def __init__(self, session_id="chat-1", subagent_id=None, parent=None, task_id="default"):
        self.session_id = session_id
        self._approval_review_root_session = "chat-1"
        self._inherited_conversation_id = "chat-1"
        self._subagent_id = subagent_id
        self._parent_subagent_id = parent
        self._current_task_id = task_id


def bash(home: Path):
    def run(script: str):
        p = subprocess.run(["bash", "-c", script], capture_output=True, text=True, check=False, env={**os.environ, "HOME": str(home)})
        return p.returncode, p.stdout
    return run


@pytest.fixture()
def home(tmp_path, monkeypatch):
    from tools.terminal_tool_lifecycle import cleanup_all_environments
    monkeypatch.setenv("HERMES_HOME", str(tmp_path / "hermes"))
    h = tmp_path / "home"
    (h / ".cache" / "old").mkdir(parents=True)
    (h / "Projects" / "repo").mkdir(parents=True)
    (h / "Projects" / "repo" / "a.txt").write_text("a")
    cleanup_all_environments()
    yield h
    cleanup_all_environments()


def test_command_candidates():
    got = cp.command_candidates(
        "cd /w && mkdir -p -m 700 a/b ~/x && git worktree add -b z ../wt origin/main && curl -o out.bin u "
        "> log.txt 2>/dev/null && go build --output=bin/t && echo hi >> $HOME/n.txt 2>&1; docker volume create v1",
        "/home/u/p")
    assert got["paths"] == [("abs", "/w/a/b"), ("home", "x"), ("abs", "/wt"), ("abs", "/w/log.txt"),
                            ("abs", "/w/out.bin"), ("abs", "/w/bin/t"), ("home", "n.txt")]
    assert got["volumes"] == ["v1"]
    assert cp.command_candidates("mktemp -d", None)["mktemp"]
    assert cp.command_candidates("echo $(mkdir x) > $OUT", "/w")["paths"] == [("abs", "/w/x")]


def test_watched_roots():
    home = "/home/u"
    assert cp.watched("/home/u/.cache/x", home, None)
    assert cp.watched("/home/u/Projects/r/f", home, None)
    assert cp.watched("/home/u/notes.txt", home, None)
    assert not cp.watched("/home/u/Documents/f", home, None)
    assert not cp.watched("/home/u/.cache", home, None)
    assert cp.watched("/srv/work/f", home, "/srv/work")
    assert not cp.watched("/etc/x", home, "/")
    assert not cp.watched("/home/u/Documents/f", home, home)


def test_command_probe_records_top_most_new_paths(home):
    agent = Agent()
    run = bash(home)
    cmd = (f"mkdir -p ~/.cache/x/y ~/.cache/old && printf 1234 > {home}/.cache/x/y/f && "
           f"echo b >> {home}/Projects/repo/a.txt && echo c > {home}/Projects/repo/new.txt && mkdir -p /proc/nope 2>/dev/null; true")
    probe = cp.CommandProbe(cmd, str(home / "Projects" / "repo"), run, None)
    probe.before()
    code, out = run(cmd)
    cp.record_command(agent, cmd, {"output": out, "returncode": code}, probe)
    entries = {e["path"]: e for e in cp.load("chat-1")["entries"]}
    assert set(entries) == {f"{home}/.cache/x", f"{home}/Projects/repo/new.txt"}
    x = entries[f"{home}/.cache/x"]
    assert x["dir"] and x["exact"] and x["by"] == "chat-1" and x["tool"] == "terminal" and x["size"] >= 4


def test_failed_command_records_nothing(home):
    run = bash(home)
    cmd = "mkdir -p ~/.cache/z && false"
    probe = cp.CommandProbe(cmd, None, run, None)
    probe.before()
    code, out = run(cmd)
    cp.record_command(Agent(), cmd, {"output": out, "returncode": code}, probe)
    assert cp.load("chat-1")["entries"] == []


def test_a_device_report_is_no_evidence(home):
    """A device's report of what appeared while a command ran names no process: none of it is recorded, shared
    or not (tests/tools/test_created_paths_no_leak.py)."""
    agent = Agent(session_id="child-s", subagent_id="sa-1", parent=None)
    result = {"returncode": 0, "output": "", "created_paths": [
        {"path": f"{home}/.cache/x", "dir": True, "size": 4},
        {"path": f"{home}/Projects/repo/out", "size": 2, "shared": True},
        {"more": 3},
    ]}
    cp.record_command(agent, "make", result, None)
    assert cp.load("chat-1")["entries"] == []
    assert cp.own_paths(agent) == {}


def test_record_retains_the_first_creator_of_an_overlapping_path(home):
    cp.record(Agent(subagent_id="sa-1"), [{"path": "/w/.cache/a/b"}], "terminal")
    cp.record(Agent(), [{"path": "/w/.cache/a", "dir": True}, {"path": "/"}], "terminal")
    paths = {e["path"]: e["by"] for e in cp.load("chat-1")["entries"]}
    assert paths == {"/w/.cache/a": "chat-1", "/w/.cache/a/b": "sa-1"}
    cp.record(Agent(subagent_id="sa-2"), [{"path": "/w/.cache/a"}], "terminal")
    assert {e["path"]: e["by"] for e in cp.load("chat-1")["entries"]} == paths


def test_write_file_records_the_top_most_new_folder(home, monkeypatch):
    from tools.registry import registry
    import model_tools
    monkeypatch.setenv("HOME", str(home))
    monkeypatch.setenv("TERMINAL_ENV", "local")
    target = home / ".cache" / "new" / "deep" / "f.txt"
    existing = home / "Projects" / "repo" / "a.txt"
    agent = Agent(subagent_id="sa-1")
    with bind_subagent_parent(agent):
        out = json.loads(registry.dispatch("write_file", {"path": str(target), "content": "hello"}, task_id="t-wf"))
        assert not out.get("error"), out
        registry.dispatch("read_file", {"path": str(existing)}, task_id="t-wf")
        out = json.loads(registry.dispatch("write_file", {"path": str(existing), "content": "b"}, task_id="t-wf"))
        assert not out.get("error"), out
    entries = cp.load("chat-1")["entries"]
    assert [(e["path"], e["dir"], e["tool"], e["by"]) for e in entries] == [
        (str(home / ".cache" / "new"), True, "write_file", "sa-1")]


def test_terminal_tool_records_command_patterns(home, monkeypatch):
    from tools.registry import registry
    import model_tools
    monkeypatch.setenv("HOME", str(home))
    monkeypatch.setenv("TERMINAL_ENV", "local")
    agent = Agent()
    with bind_subagent_parent(agent):
        out = json.loads(registry.dispatch("terminal", {"command": f"mkdir -p {home}/.cache/x/y"}, task_id="t-term"))
    assert out.get("exit_code") == 0, out
    assert [e["path"] for e in cp.load("chat-1")["entries"]] == [str(home / ".cache" / "x")]


def test_pending_follows_the_subagent_tree(home, monkeypatch):
    root, child, grandchild = Agent(), Agent(subagent_id="sa-1"), Agent(subagent_id="sa-2", parent="sa-1")
    sibling = Agent(subagent_id="sa-3")
    cp.record(root, [{"path": "/w/.cache/r"}], "terminal")
    cp.record(child, [{"path": "/w/.cache/c"}], "terminal")
    cp.record(grandchild, [{"path": "/w/.cache/g"}], "terminal")
    cp.record(sibling, [{"path": "/w/.cache/s"}], "terminal")
    paths = lambda a: sorted(e["path"] for e in cp.pending(a))
    assert paths(grandchild) == ["/w/.cache/g"]
    assert paths(child) == ["/w/.cache/c"] and paths(root) == ["/w/.cache/r"]
    for a in (grandchild, child, sibling):
        cp.mark_finished(a)
    assert paths(child) == ["/w/.cache/c", "/w/.cache/g"]
    assert paths(root) == ["/w/.cache/c", "/w/.cache/g", "/w/.cache/r", "/w/.cache/s"]
    monkeypatch.setattr(cp, "_running_subagents", lambda: {"sa-3", "sa-2"})
    assert paths(root) == ["/w/.cache/c", "/w/.cache/r"]
    assert cp.decide(child, ["/w/.cache/c"], "keep", "the build output the user asked for")["ok"]
    monkeypatch.setattr(cp, "_running_subagents", set)
    assert paths(child) == ["/w/.cache/g"]


def test_refresh_marks_gone_paths(home):
    agent = Agent()
    gone, kept = home / ".cache" / "gone", home / ".cache" / "kept"
    kept.mkdir()
    (kept / "f").write_text("x" * 10)
    cp.record(agent, [{"path": str(gone)}, {"path": str(kept), "dir": True}], "terminal")
    left = cp.refresh(agent, bash(home), cp.pending(agent))
    assert [e["path"] for e in left] == [str(kept)]
    assert [e["path"] for e in cp.load("chat-1")["entries"] if not e["exists"]] == [str(gone)]
    # a path the chat made stays its own when it is gone: a later delete of that name is the chat's too
    assert cp.own_paths(agent) == {str(gone): False, str(kept): True}


def test_leftovers_tool(home, monkeypatch):
    monkeypatch.setattr(cp, "agent_run", lambda _a: None)  # the paths are made up: no backend to settle them on
    agent = Agent()
    cp.record(agent, [{"path": "/w/.cache/a", "size": 5}, {"path": "/w/.cache/b", "size": 50}], "terminal")
    listed = json.loads(cp.leftovers_tool("list", agent=agent))
    assert [e["path"] for e in listed["entries"]] == ["/w/.cache/b", "/w/.cache/a"]
    assert not json.loads(cp.leftovers_tool("keep", paths=["/w/.cache/a"], agent=agent))["ok"]
    out = json.loads(cp.leftovers_tool("hand_over", paths=["/w/.cache/a", "/nope"], reason="a cache the user may want",
                                       agent=agent))
    assert out == {"ok": True, "decided": ["/w/.cache/a"], "unknown": ["/nope"]}
    assert cp.load("chat-1")["entries"][0]["decision"]["action"] == "keep"
    assert [e["path"] for e in cp.pending(agent)] == ["/w/.cache/b"]


def test_notice_text_lists_sizes_and_creators():
    item = {"path": "/w/.cache/a", "dir": True, "size": 3 << 20, "by": "sa-9", "tool": "terminal",
            "command": "git worktree add /w/.cache/a", "time": 0}
    text = cp.notice_text([item], "chat-1", {"sa-9": "Build file tracking for the hub"})
    assert text.startswith(cp.NOTICE_TITLE)
    assert "/w/.cache/a/ (3.0 MB" in text and "by Build file tracking for the hub; git worktree add" in text
    assert "sa-9" not in cp.notice_text([item], "chat-1") and "by a subagent" in cp.notice_text([item], "chat-1")


def test_subagent_task_names_are_kept(home):
    child = Agent(subagent_id="sa-1")
    child._delegate_goal = "Build file tracking\nwith many details"
    cp.record(child, [{"path": "/w/.cache/n"}], "terminal")
    assert cp.load("chat-1")["names"] == {"sa-1": "Build file tracking"}


def test_old_undecided_hand_overs_are_undecided_again(home):
    cp._save("chat-1", {"chat": "chat-1", "tree": {}, "entries": [
        {"path": "/w/.cache/a", "by": "chat-1", "exists": True, "source": "file_tool",
         "decision": {"action": "hand_over", "reason": "the agent finished without deciding"}},
        {"path": "/w/.cache/b", "by": "chat-1", "exists": True, "source": "file_tool",
         "decision": {"action": "hand_over", "reason": "a cache the user may want"}}]})
    assert [e["path"] for e in cp.pending(Agent())] == ["/w/.cache/a"]


def test_git_dash_c_worktree_add():
    got = cp.command_candidates("git -C ~/.cache/hx-rewind worktree add ~/.cache/hx-upload/talaria -b x origin/main", "/w")
    assert got["paths"] == [("home", ".cache/hx-upload/talaria")]
    got = cp.command_candidates("git -C /r worktree add ../wt", "/w")
    assert got["paths"] == [("abs", "/wt")]


def test_files_inside_a_recorded_dir_are_covered_by_it(home):
    agent = Agent()
    cp.record(agent, [{"path": "/w/.cache/up/talaria/a.go"}, {"path": "/w/.cache/up/roll.sh"}], "write_file")
    cp.record(agent, [{"path": "/w/.cache/up", "dir": True}], "terminal")
    assert [e["path"] for e in cp.pending(agent)] == ["/w/.cache/up"]
    data = cp.load("chat-1")
    data["entries"].append({"path": "/w/.cache/up/late.txt", "by": "chat-1", "exists": True})
    cp._save("chat-1", data)
    assert [e["path"] for e in cp.pending(agent)] == ["/w/.cache/up"]


def test_a_keep_until_later_is_not_a_decision(home):
    agent = Agent()
    cp.record(agent, [{"path": "/w/.cache/up", "dir": True}], "terminal")
    out = cp.decide(agent, ["/w/.cache/up"], "keep", "needed until the rollout finishes; will be removed after")
    assert not out["ok"] and "for good" in out["error"]
    data = cp.load("chat-1")
    data["entries"][0]["decision"] = {"action": "keep", "reason": "kept until the rollout finishes"}
    cp._save("chat-1", data)
    assert [e["path"] for e in cp.pending(agent)] == ["/w/.cache/up"]
    assert "not a decision" in cp.notice_text(cp.pending(agent), "chat-1")
    assert cp.decide(agent, ["/w/.cache/up"], "keep", "the release worktree the user asked for")["ok"]
    assert cp.pending(agent) == []


def test_the_users_keep_on_a_card_does_not_hide_a_path_from_its_agent(home):
    agent = Agent(subagent_id="sa-1")
    cp.record(agent, [{"path": "/w/.cache/tidy", "dir": True}], "terminal")
    cp.user_mark("chat-1", ["/w/.cache/tidy"], kept=True)
    assert [e["path"] for e in cp.pending(agent)] == ["/w/.cache/tidy"]


def test_a_running_subagents_paths_are_not_its_parents(home):
    root, kid = Agent(), Agent(subagent_id="sa-0-472a75b5")
    cp.record(kid, [{"path": "/w/.cache/hx-agentsend", "dir": True}], "terminal")
    assert cp.pending(root) == []
    assert [e["path"] for e in cp.pending(kid)] == ["/w/.cache/hx-agentsend"]
    cp.mark_finished(kid)
    assert [e["path"] for e in cp.pending(root)] == ["/w/.cache/hx-agentsend"]
