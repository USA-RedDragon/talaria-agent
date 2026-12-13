"""A path a traced command made and removed again within the same command (a build folder made through
``make BUILD=$B`` and deleted at the command's end) leaves nothing to find in the trace's ``created``; the device
reports it as ``vanished_paths`` (items with source ``trace``). It is recorded as the chat's own, gone, and stays
proven its own when a later command makes it again and when the chat deletes it: the review never asks the judge
about a path the chat's own tracked commands made."""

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
    def __init__(self, session_id="chat-1"):
        self.session_id = session_id
        self._approval_review_root_session = session_id
        self._inherited_conversation_id = session_id
        self._subagent_id = None
        self._parent_subagent_id = None
        self._current_task_id = "default"


def bash(home: Path):
    def run(script: str):
        p = subprocess.run(["bash", "-c", script], capture_output=True, text=True, check=False,
                           env={**os.environ, "HOME": str(home)})
        return p.returncode, p.stdout
    return run


@pytest.fixture()
def home(tmp_path, monkeypatch):
    from tools.terminal_tool_lifecycle import cleanup_all_environments
    monkeypatch.setenv("HERMES_HOME", str(tmp_path / "hermes"))
    monkeypatch.setenv("HOME", str(tmp_path / "home"))
    h = tmp_path / "home"
    (h / ".cache" / "solo-x").mkdir(parents=True)
    cleanup_all_environments()
    yield h
    cleanup_all_environments()


def _traced(created=(), vanished=(), code=0):
    return {"returncode": code, "output": "",
            "trace": {"mode": "lsm", "more": 0, "lost": 0, "incomplete": False},
            "created_paths": [{"dir": False, "size": 1, "uid": 1000, "sudo": False, "source": "trace", **i}
                              for i in created],
            "vanished_paths": [{"uid": 1000, "source": "trace", **i} for i in vanished]}


def _probe(home, command, cwd=None):
    probe = cp.CommandProbe(command, cwd, bash(home), None)
    probe.before()
    return probe


def _review_agent(task="turn-root", sid="sess-root", chat="chat-1"):
    return types.SimpleNamespace(session_id=sid, _current_task_id=task, _process_owner_task_ids={task},
                                 _approval_review_messages=[], _session_db=None, _subagent_id=None,
                                 _parent_subagent_id=None, _inherited_conversation_id=chat,
                                 _approval_review_root_session=None)


BUILD = ("cd ~/.cache/solo-x && B=~/.cache/solo-x/abb; nice -n 10 make -j8 BUILD=$B $B/tests > $B.log 2>&1; "
         "echo make=$?; rm -rf $B $B.log")


@pytest.fixture()
def judge():
    prompts = []

    def complete(stage, system, user, max_tokens):
        prompts.append(user)
        return "<block>yes</block>" if stage == 1 else \
            "<block>yes</block><category>Irreversible Local Destruction</category><reason>not its own</reason>"

    A.set_complete_override(complete)
    yield prompts
    A.set_complete_override(None)


def _ran_build(agent, home, command=BUILD):
    solo = f"{home}/.cache/solo-x"
    cp.record_command(agent, command, _traced(vanished=[{"path": f"{solo}/abb"}, {"path": f"{solo}/abb.log"}]),
                      _probe(home, command))


def test_a_path_the_command_made_and_removed_is_recorded_as_gone(home):
    agent = Agent()
    _ran_build(agent, home)
    entries = {e["path"]: e for e in cp.load("chat-1")["entries"]}
    assert set(entries) == {f"{home}/.cache/solo-x/abb", f"{home}/.cache/solo-x/abb.log"}
    e = entries[f"{home}/.cache/solo-x/abb"]
    assert e["exists"] is False and e["source"] == "trace" and e["tool"] == "terminal" and e["exact"] is True
    assert e["command"] == BUILD[:300] and e.get("vanished") is True
    assert set(cp.own_paths(agent)) == set(entries)


def test_a_vanished_path_is_no_leftover_to_decide_on(home):
    agent = Agent()
    _ran_build(agent, home)
    assert cp.pending(agent) == []
    assert cp.lane_entries(agent)  # on the record, but nothing exists to delete or keep
    assert cp.own_traced(agent) == set()  # a path that is gone needs no sudo


def test_only_vanished_paths_the_command_names_are_recorded(home):
    agent = Agent()
    solo = f"{home}/.cache/solo-x"
    cp.record_command(agent, BUILD, _traced(vanished=[
        {"path": f"{solo}/abb"}, {"path": "/var/tmp/ccAbC123"}, {"path": f"{home}/.cache/solo-x/other-tool-tmp"},
        {"path": f"{solo}/abb/inner/x"}]), _probe(home, BUILD))
    assert set(cp.own_paths(agent)) == {f"{solo}/abb"}


def test_a_created_path_replaces_its_gone_record_and_back(home):
    agent = Agent()
    solo = f"{home}/.cache/solo-x"
    _ran_build(agent, home)
    cp.record_command(agent, BUILD, _traced(created=[{"path": f"{solo}/abb", "dir": True}]), _probe(home, BUILD))
    assert {e["path"]: e["exists"] for e in cp.load("chat-1")["entries"]}[f"{solo}/abb"] is True
    _ran_build(agent, home)  # made and removed again: the live record is not turned into a gone one
    assert {e["path"]: e["exists"] for e in cp.load("chat-1")["entries"]}[f"{solo}/abb"] is True


def test_deleting_what_an_earlier_command_made_and_removed_needs_no_judge(home, judge):
    root = _review_agent()
    _ran_build(root, home)
    solo = home / ".cache" / "solo-x"
    (solo / "abb").mkdir()  # made again by a command the trace did not see (or a later one)
    (solo / "abb.log").write_text("x")
    for command in ("rm -rf ~/.cache/solo-x/abb ~/.cache/solo-x/abb.log", f"rm -rf {solo}/abb/sub",
                    f"rm -rf {solo}/abb"):
        assert A.review("terminal", {"command": command}, agent=root, cwd=None).decision == "allow", command
    assert judge == []


def test_another_chat_cannot_delete_what_a_chat_made_and_removed(home, judge):
    _ran_build(_review_agent(), home)
    (home / ".cache" / "solo-x" / "abb").mkdir()
    other = _review_agent("turn-x", "sess-x", "chat-2")
    assert A.review("terminal", {"command": "rm -rf ~/.cache/solo-x/abb"}, agent=other, cwd=None).decision == "block"
    assert judge  # the judge decided it


def test_a_path_nothing_traced_made_is_still_judged_unproven(home, judge):
    root = _review_agent()
    _ran_build(root, home)
    (home / ".cache" / "solo-x" / "mine").mkdir()
    assert A.review("terminal", {"command": "rm -rf ~/.cache/solo-x/mine"}, agent=root, cwd=None).decision == "block"
    assert judge


def test_the_judge_is_told_which_targets_the_chat_proved_its_own(home, judge):
    root = _review_agent()
    _ran_build(root, home)
    solo = home / ".cache" / "solo-x"
    (solo / "abb").mkdir()
    (solo / "theirs").mkdir()
    A.review("terminal", {"command": f"rm -rf {solo}/abb {solo}/theirs"}, agent=root, cwd=None)
    prompt = "\n".join(judge)
    assert f"{solo}/theirs is not a directory this agent or its subagents created" in prompt
    assert f"{solo}/abb" in prompt and "made by a traced command of this chat" in prompt


def test_the_record_survives_a_reload_and_the_ledger_keeps_it(home):
    agent = Agent()
    _ran_build(agent, home)
    again = json.loads(json.dumps(cp.load("chat-1")))
    assert {e["path"] for e in again["entries"]} == {f"{home}/.cache/solo-x/abb", f"{home}/.cache/solo-x/abb.log"}
