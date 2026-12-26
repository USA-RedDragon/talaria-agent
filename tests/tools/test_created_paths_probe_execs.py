"""A terminal command's created-paths probes cost one backend exec before it and at most one after it, and record
exactly what the separate probes recorded."""

from __future__ import annotations

import os
import subprocess
from pathlib import Path

import pytest

from tools import created_paths as cp


class Agent:
    def __init__(self):
        self.session_id = "chat-1"
        self._approval_review_root_session = "chat-1"
        self._inherited_conversation_id = "chat-1"
        self._subagent_id = None
        self._parent_subagent_id = None
        self._current_task_id = "default"


class Counted:
    def __init__(self, home: Path):
        self.home = home
        self.scripts: list[str] = []

    def __call__(self, script: str):
        self.scripts.append(script)
        p = subprocess.run(["bash", "-c", script], capture_output=True, text=True, check=False,
                           env={**os.environ, "HOME": str(self.home)})
        return p.returncode, p.stdout


@pytest.fixture()
def home(tmp_path, monkeypatch):
    monkeypatch.setenv("HERMES_HOME", str(tmp_path / "hermes"))
    h = tmp_path / "home"
    (h / "Projects" / "repo").mkdir(parents=True)
    (h / ".cache").mkdir()
    return h


def run_command(home: Path, cmd: str, cwd: str | None = None):
    run = Counted(home)
    probe = cp.CommandProbe(cmd, cwd or str(home / "Projects" / "repo"), run, None)
    probe.before()
    before = len(run.scripts)
    code, out = subprocess.run(["bash", "-c", cmd], capture_output=True, text=True, check=False,
                               env={**os.environ, "HOME": str(home)}).returncode, ""
    cp.record_command(Agent(), cmd, {"output": out, "returncode": code}, probe)
    return before, len(run.scripts) - before, {e["path"]: e for e in cp.load("chat-1")["entries"]}


def test_new_tree_takes_one_exec_before_and_one_after(home):
    before, after, entries = run_command(home, f"mkdir -p {home}/Projects/n1/a/b")
    assert (before, after) == (1, 1)
    assert set(entries) == {f"{home}/Projects/n1"}
    assert entries[f"{home}/Projects/n1"]["dir"] is True


def test_shared_parent_records_only_the_target(home):
    before, after, entries = run_command(home, f"mkdir -p {home}/Projects/n2/a && touch {home}/Projects/n2/other")
    assert (before, after) == (1, 1)
    assert set(entries) == {f"{home}/Projects/n2/a"}


def test_several_targets_and_a_file(home):
    cmd = (f"mkdir -p {home}/Projects/n3/x {home}/Projects/n4/y/z && echo hi > {home}/Projects/repo/new.txt && "
           f"echo b >> {home}/Projects/repo/new2.txt")
    before, after, entries = run_command(home, cmd)
    assert (before, after) == (1, 1)
    assert set(entries) == {f"{home}/Projects/n3", f"{home}/Projects/n4", f"{home}/Projects/repo/new.txt",
                            f"{home}/Projects/repo/new2.txt"}
    assert entries[f"{home}/Projects/repo/new.txt"]["size"] == 3
    assert entries[f"{home}/Projects/repo/new.txt"]["dir"] is False


def test_existing_paths_record_nothing(home):
    (home / "Projects" / "repo" / "old.txt").write_text("x")
    before, after, entries = run_command(home, f"echo y > {home}/Projects/repo/old.txt")
    assert before == 1 and after == 0
    assert entries == {}


def test_failed_command_needs_no_exec_after(home):
    before, after, entries = run_command(home, f"mkdir -p {home}/Projects/n5 && false")
    assert (before, after) == (1, 0)
    assert entries == {}


def test_home_relative_paths_still_record(home):
    before, after, entries = run_command(home, "mkdir -p ~/.cache/hx/y && mkdir -p ~/Projects/hr/z")
    assert (before, after) == (1, 1)
    assert set(entries) == {f"{home}/.cache/hx", f"{home}/Projects/hr"}


def test_mktemp_output_is_recorded(home):
    run = Counted(home)
    cmd = f"mktemp -d -p {home}/Projects"
    probe = cp.CommandProbe(cmd, str(home), run, None)
    probe.before()
    p = subprocess.run(["bash", "-c", cmd], capture_output=True, text=True, check=False,
                       env={**os.environ, "HOME": str(home)})
    n = len(run.scripts)
    cp.record_command(Agent(), cmd, {"output": p.stdout, "returncode": p.returncode}, probe)
    assert len(run.scripts) - n == 1
    assert set(e["path"] for e in cp.load("chat-1")["entries"]) == {p.stdout.strip()}


def test_paths_outside_the_watched_folders_are_not_probed_for(home, tmp_path):
    other = tmp_path / "elsewhere"
    other.mkdir()
    _before, after, entries = run_command(home, f"mkdir -p {other}/x")
    assert after == 0 and entries == {}


def test_unreadable_reply_records_nothing(home):
    calls = []

    def run(script):
        calls.append(script)
        return (0, f"H\t{home}\nDONE\n") if len(calls) == 1 else (0, "garbage")
    cmd = f"mkdir -p {home}/Projects/n6/a"
    probe = cp.CommandProbe(cmd, str(home), run, None)
    probe.before()
    assert probe.missing == {}
    probe.missing = {f"{home}/Projects/n6/a": f"{home}/Projects/n6"}
    assert probe.after({"returncode": 0, "output": ""}) == []
