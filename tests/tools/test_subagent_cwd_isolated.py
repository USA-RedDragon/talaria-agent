"""A subagent's terminal cd never moves its parent chat's working directory.

A delegate child runs in a copy of its parent's context, so the gateway session key
the terminal tool reads is the parent's. The cwd record is keyed by that session key:
the child's cd was written into the parent's record, and the parent's next command
started in a folder the child had since removed.
"""
import json
import os

import pytest

import tools.terminal_tool as tt
from agent.delegation_context import delegated_child_context
from tools.approval_context import reset_current_session_key, set_current_session_key
from tools.terminal_tool import terminal_tool
from tools.terminal_tool_lifecycle import cleanup_vm

pytestmark = pytest.mark.platforms("linux")

GATEWAY_KEY = "agent:main:chat-1"


@pytest.fixture(autouse=True)
def _local(monkeypatch, tmp_path):
    monkeypatch.setenv("HERMES_HOME", str(tmp_path / "home"))
    monkeypatch.setenv("TERMINAL_ENV", "local")
    monkeypatch.setattr(tt, "_session_cwd", {})
    token = set_current_session_key(GATEWAY_KEY)
    yield
    reset_current_session_key(token)
    for task in ("parent-task", "child-task"):
        cleanup_vm(task)


def _run(command, task_id, **kw):
    return json.loads(terminal_tool(command, task_id=task_id, timeout=30, **kw))


def _child(command, task_id="child-task"):
    with delegated_child_context("child-session", "work in a scratch folder"):
        return _run(command, task_id)


def test_child_cd_does_not_move_the_parent(tmp_path):
    mine, scratch = tmp_path / "mine", tmp_path / "scratch"
    mine.mkdir()
    scratch.mkdir()
    _run(f"cd {mine}", "parent-task")
    assert tt.get_session_cwd(GATEWAY_KEY) == str(mine)

    _child(f"cd {scratch} && pwd")

    assert tt.get_session_cwd(GATEWAY_KEY) == str(mine)
    out = _run("pwd", "parent-task")["output"].strip()
    assert os.path.realpath(out) == os.path.realpath(str(mine))


def test_parent_next_command_survives_the_child_removing_its_folder(tmp_path):
    mine, scratch = tmp_path / "mine", tmp_path / "scratch"
    mine.mkdir()
    scratch.mkdir()
    _run(f"cd {mine}", "parent-task")

    _child(f"cd {scratch}")
    _child(f"cd {tmp_path} && rm -rf {scratch}")

    r = _run("pwd", "parent-task")
    assert r["exit_code"] == 0
    assert os.path.realpath(r["output"].strip()) == os.path.realpath(str(mine))


def test_child_keeps_its_own_cwd_between_commands(tmp_path):
    scratch = tmp_path / "scratch"
    scratch.mkdir()
    _child(f"cd {scratch}")
    out = _child("pwd")["output"].strip()
    assert os.path.realpath(out) == os.path.realpath(str(scratch))
    assert tt.get_session_cwd("child-task") == str(scratch)


def test_child_starts_where_the_parent_was(tmp_path):
    mine = tmp_path / "mine"
    mine.mkdir()
    _run(f"cd {mine}", "parent-task")
    tt.record_session_cwd("child-task", tt.get_session_cwd(GATEWAY_KEY))
    out = _child("pwd")["output"].strip()
    assert os.path.realpath(out) == os.path.realpath(str(mine))


def test_parent_cd_does_not_move_the_child(tmp_path):
    a, b = tmp_path / "a", tmp_path / "b"
    a.mkdir()
    b.mkdir()
    _child(f"cd {a}")
    _run(f"cd {b}", "parent-task")
    out = _child("pwd")["output"].strip()
    assert os.path.realpath(out) == os.path.realpath(str(a))


def test_a_background_child_command_starts_in_the_childs_folder(tmp_path):
    scratch = tmp_path / "scratch"
    scratch.mkdir()
    _child(f"cd {scratch}")
    with delegated_child_context("child-session", "x"):
        r = json.loads(terminal_tool("pwd", task_id="child-task", background=True, timeout=30))
    assert r["exit_code"] == 0
    assert tt.get_session_cwd(GATEWAY_KEY) is None


def test_a_child_is_seeded_from_the_chats_record_not_the_default(tmp_path):
    mine = tmp_path / "mine"
    mine.mkdir()
    _run(f"cd {mine}", "parent-task")
    assert tt.get_session_cwd("parent-task") is None
    assert tt.get_task_session_cwd("parent-task") == str(mine)


def test_a_child_reads_its_own_record(tmp_path):
    mine, scratch = tmp_path / "mine", tmp_path / "scratch"
    mine.mkdir()
    scratch.mkdir()
    _run(f"cd {mine}", "parent-task")
    _child(f"cd {scratch}")
    with delegated_child_context("child-session", "x"):
        assert tt.get_task_session_cwd("child-task") == str(scratch)
    assert tt.get_task_session_cwd("parent-task") == str(mine)
