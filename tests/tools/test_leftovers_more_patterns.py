"""A clone proves what it created, and the leftovers tool never waits on a card.

Invariants:
  1. ``git clone`` and ``gh repo clone`` name the folder they make (the one given, else the repository's name),
     against the command's own folder (``cd X && ...``); the probe still needs it absent before and present after.
  2. The ``leftovers`` tool is never reviewed by the smart-approval judge and never raises a card: it refuses at once
     what is not proven made by this chat, and a recorded path it refuses stays on the Leftovers page with the reason.
  3. Entries written before the rule are proven by their command when read.
"""

from __future__ import annotations

import json
import os
import subprocess
from pathlib import Path
from types import SimpleNamespace

import pytest

from tools import approval as approval_module
from tools import approval_automode as AM
from tools import approval_context
from tools import created_paths as cp


def A(chat="chat-1", subagent_id=None, parent=None):
    return SimpleNamespace(
        session_id="S-" + chat, _inherited_conversation_id=chat, _subagent_id=subagent_id,
        _parent_subagent_id=parent, _current_task_id="t-" + (subagent_id or chat), _current_turn_id="turn-1",
        _delegate_goal="", _approval_review_root_session=chat)


def bash(home: Path):
    def run(script: str):
        p = subprocess.run(["bash", "-c", script], capture_output=True, text=True, check=False,
                           env={**os.environ, "HOME": str(home)}, cwd=str(home))
        return p.returncode, p.stdout
    return run


@pytest.fixture()
def home(tmp_path, monkeypatch):
    from tools.terminal_tool_lifecycle import cleanup_all_environments
    monkeypatch.setenv("HERMES_HOME", str(tmp_path / "hermes"))
    monkeypatch.setattr(cp, "_running_subagents", set)
    monkeypatch.setattr(cp, "agent_run", lambda _agent: bash(tmp_path / "home"))
    h = tmp_path / "home"
    (h / ".cache").mkdir(parents=True)
    (h / "Projects").mkdir()
    cleanup_all_environments()
    yield h
    cleanup_all_environments()


def paths(command, cwd="/home/u/Projects"):
    return cp.command_candidates(command, cwd)["paths"]


def run_command(agent, home, command, cwd=None):
    run = bash(home)
    probe = cp.CommandProbe(command, cwd or str(home), run, None)
    probe.before()
    code, out = run(command)
    cp.record_command(agent, command, {"output": out, "returncode": code}, probe)
    return code


def recorded(chat="chat-1"):
    return {e["path"] for e in cp.load(chat)["entries"]}


def tool(agent, action, paths=None, reason=""):
    return json.loads(cp.leftovers_tool(action, paths=paths, reason=reason, agent=agent))


# --- the patterns -------------------------------------------------------------------------------------------

@pytest.mark.parametrize("command,want", [
    ("git clone git@github.com:o/repo-guard.git", [("abs", "/home/u/Projects/repo-guard")]),
    ("git clone -q --depth 1 -b main https://github.com/o/r.git ~/.cache/x", [("home", ".cache/x")]),
    ("git clone -o up https://github.com/o/r/", [("abs", "/home/u/Projects/r")]),
    ("git -C ~/.cache clone https://h/o/r.git y", [("home", ".cache/y")]),
    ("cd ~/.cache/rg-rs && git clone -q git@github.com:o/a.git && git clone -q u ref",
     [("home", ".cache/rg-rs/a"), ("home", ".cache/rg-rs/ref")]),
    ("gh repo clone o/r", [("abs", "/home/u/Projects/r")]),
    ("gh repo clone o/r ~/.cache/z -- --depth 1", [("home", ".cache/z")]),
    ("git status", []),
    ("curl -o out.bin u", [("abs", "/home/u/Projects/out.bin")]),
])
def test_the_command_names_what_it_makes(command, want):
    assert paths(command) == want


def test_a_relative_target_after_cd_into_home_resolves():
    assert paths("cd ~/.cache/x && touch y && curl -o z u", "/w") == [("home", ".cache/x/z")]


# --- the probe: absent before, present after, the command succeeded --------------------------------------

def make_repo(home) -> Path:
    src = home / "Projects" / "srcrepo"
    src.mkdir()
    for args in (["init", "-q"], ["config", "user.email", "t@t"], ["config", "user.name", "t"]):
        subprocess.run(["git", "-C", str(src), *args], check=True, capture_output=True)
    (src / "f").write_text("x")
    subprocess.run(["git", "-C", str(src), "add", "f"], check=True, capture_output=True)
    subprocess.run(["git", "-C", str(src), "commit", "-qm", "c"], check=True, capture_output=True)
    return src


def test_a_clone_is_recorded_and_its_parent_deletes_it_without_a_card(home):
    agent = A()
    src = make_repo(home)
    assert run_command(agent, home, f"git clone -q {src} ~/.cache/x") == 0
    assert recorded() == {str(home / ".cache" / "x")}
    out = tool(agent, "delete", [str(home / ".cache" / "x")])
    assert out["ok"] and out["deleted"] == [str(home / ".cache" / "x")]
    assert not (home / ".cache" / "x").exists()


def test_a_clone_into_an_existing_folder_is_not_recorded(home):
    agent = A()
    src = make_repo(home)
    (home / ".cache" / "x").mkdir()
    # git refuses a non-empty target; an empty one is allowed and was not made by the command
    assert run_command(agent, home, f"git clone -q {src} ~/.cache/x") == 0
    assert recorded() == set()


def test_a_failed_clone_records_nothing(home):
    assert run_command(A(), home, "git clone -q /nonexistent/nowhere ~/.cache/x") != 0
    assert recorded() == set()


def test_clone_with_a_default_folder_after_cd(home):
    agent = A()
    src = make_repo(home)
    assert run_command(agent, home, f"mkdir -p ~/.cache/rg-rs && cd ~/.cache/rg-rs && git clone -q {src} && "
                                    f"git clone -q {src} ref") == 0
    assert recorded() == {str(home / ".cache" / "rg-rs")}
    assert tool(agent, "delete", [str(home / ".cache" / "rg-rs")])["ok"]


# --- the leftovers tool never waits on a card -------------------------------------------------------------

@pytest.fixture()
def reviewed(monkeypatch):
    cfg = {"mode": "smart", "smart_provenance": True}
    monkeypatch.setattr(approval_context, "_get_approval_config", lambda: cfg)
    monkeypatch.setattr(approval_context, "_get_approval_mode", lambda: "smart")
    monkeypatch.setattr(approval_module, "_YOLO_MODE_FROZEN", False)
    monkeypatch.setenv("HERMES_EXEC_ASK", "1")
    monkeypatch.setenv("HERMES_SESSION_KEY", "leftovers-card-test")
    monkeypatch.delenv("HERMES_CRON_SESSION", raising=False)
    approval_module.clear_session("leftovers-card-test")
    calls, asked = [], []

    def complete(stage, system, user, max_tokens):
        calls.append(stage)
        return "<block>yes</block>"

    def human(*a, **k):
        asked.append(k)
        return {"approved": False, "message": "BLOCKED: denied by the user."}

    AM.set_complete_override(complete)
    monkeypatch.setattr(approval_module, "_human_decision", human)
    yield calls, asked
    AM.set_complete_override(None)


@pytest.mark.parametrize("args", [
    {"action": "delete", "paths": ["/home/u/.cache/rg-rs"]},
    {"action": "hand_over", "paths": ["/home/u/.cache/rg-rs"], "reason": "r"},
    {"action": "keep", "paths": ["/home/u/.cache/rg-rs"], "reason": "r"},
    {"action": "list"},
])
def test_no_leftovers_call_is_reviewed_or_asked(reviewed, args):
    calls, asked = reviewed
    assert approval_module.check_tool_provenance("leftovers", args) is None
    assert calls == [] and asked == []


def test_other_tools_are_still_reviewed(reviewed):
    calls, asked = reviewed
    approval_module.check_tool_provenance("agent_send", {"to": "parent", "text": "hi"})
    assert calls and asked


def test_an_unproven_path_is_refused_at_once(home):
    agent = A()
    mine_not_proven = home / ".cache" / "unproven"
    mine_not_proven.mkdir()
    out = tool(agent, "delete", [str(mine_not_proven)])
    assert not out["ok"] and out["deleted"] == []
    assert "not proven" in out["refused"][str(mine_not_proven)]
    assert mine_not_proven.exists()


def test_another_chats_path_is_still_refused(home):
    other = A("chat-2")
    mine = A("chat-1")
    d = home / ".cache" / "theirs"
    d.mkdir()
    cp.record(other, [{"path": str(d), "dir": True, "size": 1}], "terminal", f"mkdir {d}")
    out = tool(mine, "delete", [str(d)])
    assert not out["ok"] and out["deleted"] == []
    assert str(d) in out["refused"] and "not proven" in out["refused"][str(d)]
    assert d.exists()


def test_a_path_the_tool_cannot_delete_is_kept_with_the_reason(home):
    agent = A()
    d = home / ".cache" / "held"
    d.mkdir()
    (d / "child").mkdir()
    cp.record(agent, [{"path": str(d), "dir": True, "size": 1}], "terminal", f"mkdir {d}")
    cp.record(A("chat-1", subagent_id="sa-1", parent=None), [{"path": str(d / "child"), "dir": True}], "terminal",
              f"mkdir {d}/child")
    # a subagent's entry inside it is in the lane; make it refuse by a path the home rule holds
    e = next(x for x in cp.load("chat-1")["entries"] if x["path"] == str(d))
    e["exact"] = False
    data = cp.load("chat-1")
    for x in data["entries"]:
        if x["path"] == str(d):
            x["exact"] = False
    cp._save("chat-1", data)
    out = tool(agent, "delete", [str(d)])
    assert not out["ok"] and str(d) in out["refused"]
    entry = next(x for x in cp.load("chat-1")["entries"] if x["path"] == str(d))
    assert entry["decision"]["action"] == "keep"
    assert out["refused"][str(d)] in entry["decision"]["reason"]
    assert entry["decision"]["handed_over"] is True


# --- records written before the patterns existed -------------------------------------------------------

def test_an_old_entry_is_proven_by_its_clone_command(home):
    key = "chat-1"
    cp._save(key, {"chat": key, "tree": {}, "names": {}, "entries": [
        {"path": str(home / ".cache" / "rg-rs" / "ref"), "by": key, "tool": "terminal", "time": 1, "size": 1,
         "dir": True, "exists": True, "exact": True,
         "command": f"cd {home}/.cache/rg-rs && git clone -q git@github.com:o/m.git ref"},
        {"path": str(home / ".cache" / "m"), "by": key, "tool": "terminal", "time": 1, "size": 1, "dir": True,
         "exists": True, "exact": True, "command": "git clone -q git@github.com:o/m.git ~/.cache/m"},
        {"path": str(home / ".cache" / "nope"), "by": key, "tool": "terminal", "time": 1, "size": 1, "dir": True,
         "exists": True, "exact": True, "command": "git clone -q git@github.com:o/m.git ~/.cache/other"},
    ]})
    got = {e["path"]: e["source"] for e in cp.load(key)["entries"]}
    assert got == {str(home / ".cache" / "rg-rs" / "ref"): "command", str(home / ".cache" / "m"): "command"}
