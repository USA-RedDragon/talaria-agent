"""Smart approval: a lane's edits to tracked files inside a git worktree it created, on a branch it created, are
its own work and need no card. The main checkout, another lane's worktree, a worktree on a branch nobody in the
lane created, and instruction files stay with the judge."""

from __future__ import annotations

import subprocess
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


def _git(cwd, *args):
    subprocess.run(["git", "-C", str(cwd), "-c", "user.email=t@t", "-c", "user.name=t", *args],
                   check=True, capture_output=True)


@pytest.fixture()
def world(tmp_path, monkeypatch):
    home = tmp_path / "home"
    repo = home / "Projects" / "relift"
    (home / ".cache").mkdir(parents=True)
    repo.mkdir(parents=True)
    monkeypatch.setenv("HOME", str(home))
    monkeypatch.setenv("HERMES_HOME", str(tmp_path / "hermes"))
    _git(repo, "init", "-q", "-b", "main")
    (repo / "lib.rs").write_text("fn main() {}\n")
    _git(repo, "add", "lib.rs")
    _git(repo, "commit", "-q", "-m", "init")
    return home, repo


def _agent(subagent_id=None):
    return types.SimpleNamespace(session_id="sess-" + (subagent_id or "root"), _current_task_id=subagent_id or "turn",
                                 _process_owner_task_ids={subagent_id or "turn"}, _approval_review_messages=[],
                                 _session_db=None, _subagent_id=subagent_id, _parent_subagent_id=None,
                                 _inherited_conversation_id="chat-1",
                                 _approval_review_root_session="sess-root" if subagent_id else None)


def _worktree(home, repo, agent, name, branch="frame-slot-tables", flag="-b", record=True):
    wt = home / "spare" / "lanes" / name / "wt-tables"
    wt.parent.mkdir(parents=True, exist_ok=True)
    _git(repo, "worktree", "add", "-q", *([flag] if flag else []), branch, str(wt)) if flag else \
        _git(repo, "worktree", "add", "-q", str(wt), branch)
    if record:
        cp.record(agent, [{"path": str(wt), "dir": True}], "terminal",
                  command=f"git -C {repo} worktree add {flag} {branch} {wt}".replace("add  ", "add "))
    return wt


def _edit(path, agent, tool="write_file"):
    args = {"path": str(path), "content": "x"} if tool == "write_file" else \
        {"path": str(path), "old_string": "a", "new_string": "b"}
    return A.review(tool, args, agent=agent, cwd=None)


@pytest.mark.parametrize("tool", ["write_file", "patch"])
def test_edit_in_the_lanes_own_worktree_on_its_own_branch_is_allowed(judge, world, tool):
    home, repo = world
    lane = _agent("sa-0-m4")
    wt = _worktree(home, repo, lane, "windows-m4")
    for rel in ("lib.rs", "src/consts.rs"):
        assert _edit(wt / rel, lane, tool).decision == "allow"
    assert judge == []


def test_a_lane_below_the_owner_may_edit_but_the_parent_s_sibling_may_not(judge, world):
    home, repo = world
    owner = _agent("sa-0-m4")
    wt = _worktree(home, repo, owner, "windows-m4")
    sibling = _agent("sa-1-other")
    assert _edit(wt / "lib.rs", sibling).decision != "allow"


def test_another_lanes_worktree_still_asks(judge, world):
    home, repo = world
    other = _agent("sa-1-other")
    wt = _worktree(home, repo, other, "other", branch="their-branch")
    me = _agent("sa-0-m4")
    assert _edit(wt / "lib.rs", me).decision != "allow"


def test_the_main_checkout_still_asks(judge, world):
    home, repo = world
    lane = _agent("sa-0-m4")
    _worktree(home, repo, lane, "windows-m4")
    assert _edit(repo / "lib.rs", lane).decision != "allow"


def test_a_worktree_on_a_branch_the_lane_did_not_create_asks(judge, world):
    home, repo = world
    _git(repo, "branch", "existing")
    lane = _agent("sa-0-m4")
    wt = _worktree(home, repo, lane, "windows-m4", branch="existing", flag="")
    assert _edit(wt / "lib.rs", lane).decision != "allow"


def test_a_worktree_the_lane_did_not_create_asks(judge, world):
    home, repo = world
    lane = _agent("sa-0-m4")
    wt = _worktree(home, repo, lane, "windows-m4", record=False)
    assert _edit(wt / "lib.rs", lane).decision != "allow"


def test_instruction_files_and_git_internals_in_an_own_worktree_still_ask(judge, world):
    home, repo = world
    lane = _agent("sa-0-m4")
    wt = _worktree(home, repo, lane, "windows-m4")
    assert _edit(wt / "AGENTS.md", lane).decision != "allow"
    assert _edit(wt / ".git", lane).decision != "allow"
    assert _edit(wt / ".git" / "hooks" / "pre-commit", lane).decision != "allow"
    assert _edit(wt / ".env", lane).decision != "allow"


def test_a_path_that_climbs_out_of_the_worktree_asks(judge, world):
    home, repo = world
    lane = _agent("sa-0-m4")
    wt = _worktree(home, repo, lane, "windows-m4")
    assert _edit(wt / ".." / ".." / "x.rs", lane).decision != "allow"
    assert _edit(wt / ".." / ".." / ".." / ".." / ".." / "Projects" / "relift" / "lib.rs", lane).decision != "allow"
