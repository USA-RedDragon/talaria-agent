"""Deleting what the chat's own agents created needs no card: the approval review reads the chat's created-paths
record (tools/created_paths.py), which also holds what subagents created with the file tools and proven command
patterns, and survives a restart. A device's report of what appeared while a command ran is not on it. Paths nobody recorded, parents of them and paths known to be gone still go to the
judge."""

from __future__ import annotations

import json
import types

import pytest

from tools import approval_automode as A
from tools import created_paths as cp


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


@pytest.fixture()
def home(tmp_path, monkeypatch):
    from tools.terminal_tool_lifecycle import cleanup_all_environments
    h = tmp_path / "home"
    (h / ".cache").mkdir(parents=True)
    (h / "Projects" / "repo").mkdir(parents=True)
    monkeypatch.setenv("HOME", str(h))
    monkeypatch.setenv("HERMES_HOME", str(tmp_path / "hermes"))
    monkeypatch.setenv("TERMINAL_ENV", "local")
    cleanup_all_environments()
    yield h
    cleanup_all_environments()


def _agent(task, sid, subagent_id=None):
    return types.SimpleNamespace(session_id=sid, _current_task_id=task, _process_owner_task_ids={task},
                                 _approval_review_messages=[], _session_db=None, _subagent_id=subagent_id,
                                 _parent_subagent_id=None, _inherited_conversation_id="chat-1",
                                 _approval_review_root_session="sess-root" if subagent_id else None)


def test_subagent_written_dir_is_deletable_by_its_parent_without_a_card(judge, home):
    from agent.subagent_lifecycle import bind_subagent_parent
    from tools.registry import registry
    import model_tools

    child = _agent("sa-0-kid", "sess-kid", subagent_id="sa-0-kid")
    made = home / ".cache" / "lane" / "out"
    with bind_subagent_parent(child):
        out = json.loads(registry.dispatch("write_file", {"path": str(made / "notes.md"), "content": "x"},
                                           task_id="sa-0-kid"))
    assert not out.get("error"), out
    assert [e["path"] for e in cp.load("chat-1")["entries"]] == [str(home / ".cache" / "lane")]

    root = _agent("turn-root", "sess-root")
    for target in (home / ".cache" / "lane", made, made / "notes.md"):
        assert A.review("terminal", {"command": f"rm -rf {target}"}, agent=root, cwd=None).decision == "allow"
    assert judge == []

    assert A.review("terminal", {"command": f"rm -rf {home / '.cache'}"}, agent=root, cwd=None).decision == "block"
    assert A.review("terminal", {"command": f"rm -rf {home / 'Projects' / 'repo'}"}, agent=root,
                    cwd=None).decision == "block"
    other_chat = _agent("turn-x", "sess-x")
    other_chat._inherited_conversation_id = "chat-2"
    assert A.review("terminal", {"command": f"rm -rf {home / '.cache' / 'lane'}"}, agent=other_chat,
                    cwd=None).decision == "block"


def test_a_device_reported_dir_goes_to_the_judge(judge, home):
    """A device's report of what appeared while a command ran is no evidence the chat made it: deleting such a
    path is the judge's call, shared or not."""
    child = _agent("sa-0-kid", "sess-kid", subagent_id="sa-0-kid")
    cp.record_command(child, "make", {"returncode": 0, "output": "", "created_paths": [
        {"path": f"{home}/.cache/x", "dir": True, "size": 4},
        {"path": f"{home}/.cache/maybe", "dir": True, "size": 4, "shared": True}]}, None)
    root = _agent("turn-root", "sess-root")
    for p in ("x", "maybe"):
        assert A.review("terminal", {"command": f"rm -rf {home}/.cache/{p}"}, agent=root, cwd=None).decision == "block"
    assert judge
