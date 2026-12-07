"""``git_probe.branch`` feeds every session open; a plain branch checkout must cost no ``git`` spawn."""

import subprocess

import pytest

from tui_gateway import git_probe


def _git(cwd, *args):
    subprocess.run(["git", "-C", str(cwd), *args], check=True, capture_output=True,
                   env={"GIT_AUTHOR_NAME": "t", "GIT_AUTHOR_EMAIL": "t@t", "GIT_COMMITTER_NAME": "t",
                        "GIT_COMMITTER_EMAIL": "t@t", "PATH": "/usr/bin:/bin", "HOME": str(cwd)})


@pytest.fixture
def repo(tmp_path):
    r = tmp_path / "repo"
    r.mkdir()
    _git(r, "init", "-q", "-b", "main")
    _git(r, "commit", "-q", "--allow-empty", "-m", "x")
    return r


@pytest.fixture
def spawns(monkeypatch):
    calls = []
    real = git_probe.run_git
    monkeypatch.setattr(git_probe, "run_git", lambda cwd, *a: (calls.append(a), real(cwd, *a))[1])
    return calls


def test_branch_costs_no_git_spawn_for_a_plain_checkout(repo, spawns):
    sub = repo / "a" / "b"
    sub.mkdir(parents=True)
    for cwd in (repo, sub) * 25:
        assert git_probe.branch(str(cwd)) == "main"
    assert spawns == []


def test_branch_follows_a_checkout(repo, spawns):
    assert git_probe.branch(str(repo)) == "main"
    _git(repo, "checkout", "-q", "-b", "feature/x")
    assert git_probe.branch(str(repo)) == "feature/x"
    assert spawns == []


def test_linked_worktree(repo, tmp_path, spawns):
    wt = tmp_path / "wt"
    _git(repo, "worktree", "add", "-q", "-b", "wt-branch", str(wt))
    assert git_probe.branch(str(wt)) == "wt-branch"
    assert spawns == []


def test_detached_head_still_asks_git(repo, spawns):
    _git(repo, "checkout", "-q", "--detach")
    got = git_probe.branch(str(repo))
    assert got and len(got) >= 7 and got != "main"
    assert spawns, "a detached HEAD needs git's short id"


def test_outside_a_repo_is_empty(tmp_path):
    assert git_probe.branch(str(tmp_path)) == ""
