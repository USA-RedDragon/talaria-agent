"""A chat's created paths hold only what its own agents provably made (tools/created_paths.py): what its file
tools wrote and what a command's own words name, absent before the command and present after it. A device's
report of the paths that appeared while a command ran is no evidence (inotify names no process), so another
chat's files, the user's and a build's are never recorded, listed, offered to delete or passed by the approval
review. Records from the device watcher (talaria v0.32.18 to v0.32.23) are dropped."""

from __future__ import annotations

import json
import os
import subprocess
import threading
import time
import types
from pathlib import Path
from types import SimpleNamespace

import pytest

from tools import created_paths as cp


def Agent(chat, subagent_id=None):
    return SimpleNamespace(
        session_id="S-" + chat, _inherited_conversation_id=chat, _subagent_id=subagent_id,
        _parent_subagent_id=None, _current_task_id="t-" + (subagent_id or chat), _delegate_goal="")


def bash(home: Path):
    def run(script: str):
        p = subprocess.run(["bash", "-c", script], capture_output=True, text=True, check=False,
                           env={**os.environ, "HOME": str(home)})
        return p.returncode, p.stdout
    return run


@pytest.fixture()
def home(tmp_path, monkeypatch):
    monkeypatch.setenv("HERMES_HOME", str(tmp_path / "hermes"))
    monkeypatch.setattr(cp, "_running_subagents", set)
    h = tmp_path / "home"
    (h / ".cache").mkdir(parents=True)
    (h / "Projects" / "repo").mkdir(parents=True)
    monkeypatch.setattr(cp, "agent_run", lambda _agent: bash(h))
    return h


def run_command(agent, home, command, cwd=None, report=()):
    """One terminal command of ``agent`` as the terminal tool runs it: probe, run, record. ``report`` is what an
    older device's watcher sent with the result."""
    run = bash(home)
    probe = cp.CommandProbe(command, cwd, run, None)
    probe.before()
    code, out = run(command)
    result = {"output": out, "returncode": code,
              "created_paths": [{"path": str(p), "dir": True, "size": 1} for p in report]}
    cp.record_command(agent, command, result, probe)
    return code


def paths(chat):
    return {e["path"] for e in cp.load(chat)["entries"] if e.get("exists", True)}


def listed(agent):
    return {r["path"] for r in json.loads(cp.leftovers_tool("list", agent=agent))["entries"]}


def test_a_device_report_alone_records_nothing(home):
    agent = Agent("chat-a")
    cp.record_command(agent, "make", {"returncode": 0, "output": "", "created_paths": [
        {"path": f"{home}/.cache/x", "dir": True, "size": 4},
        {"path": f"{home}/Projects/repo/out", "size": 2, "shared": True}]}, None)
    assert cp.load("chat-a")["entries"] == []
    assert cp.own_paths(agent) == {}


def test_two_chats_running_commands_at_once_each_see_only_their_own(home):
    a, b = Agent("chat-a"), Agent("chat-b")
    mine_a, mine_b = home / ".cache" / "a-out", home / "Projects" / "b-out"
    # Each device report holds both, as a watcher saw them while both commands ran.
    both = (mine_a, mine_b)
    go = threading.Barrier(2)
    codes = {}

    def lane(agent, cmd, key):
        go.wait()
        codes[key] = run_command(agent, home, cmd, report=both)

    ts = [threading.Thread(target=lane, args=(a, f"sleep 0.3 && mkdir -p {mine_a}/deep && sleep 0.3", "a")),
          threading.Thread(target=lane, args=(b, f"sleep 0.3 && mkdir -p {mine_b} && sleep 0.3", "b"))]
    for t in ts:
        t.start()
    for t in ts:
        t.join(30)
    assert codes == {"a": 0, "b": 0}
    assert paths("chat-a") == {str(mine_a)}
    assert paths("chat-b") == {str(mine_b)}
    assert listed(a) == {str(mine_a)} and listed(b) == {str(mine_b)}
    assert {e["path"] for e in cp.pending(a)} == {str(mine_a)}
    assert {e["path"] for e in cp.pending(b)} == {str(mine_b)}
    assert set(cp.own_paths(a)) == {str(mine_a)} and set(cp.own_paths(b)) == {str(mine_b)}
    assert cp.notice_text(cp.pending(a), "chat-a").count(str(mine_b)) == 0
    out = cp.delete(a, [str(mine_b)])
    assert out["unknown"] == [str(mine_b)] and mine_b.exists()


def test_a_non_agent_process_during_a_command_is_never_recorded(home):
    agent = Agent("chat-a")
    editor = home / ".cache" / "editor-swap"
    theirs = home / ".cache" / "shared" / "theirs"

    def jacob():
        time.sleep(0.2)
        editor.write_text("x")
        theirs.mkdir(parents=True)

    t = threading.Thread(target=jacob)
    t.start()
    cmd = f"sleep 0.6 && mkdir -p {home}/.cache/shared/mine"
    assert run_command(agent, home, cmd, report=(editor, home / ".cache" / "shared")) == 0
    t.join(10)
    # ~/.cache/shared was absent before the command, but it now holds another process's folder: only the
    # command's own target is recorded.
    assert paths("chat-a") == {f"{home}/.cache/shared/mine"}


def test_mkdir_p_records_the_top_most_new_folder_when_it_holds_only_the_target(home):
    agent = Agent("chat-a")
    assert run_command(agent, home, f"mkdir -p {home}/.cache/x/y/z") == 0
    assert paths("chat-a") == {f"{home}/.cache/x"}


def test_a_redirect_records_only_its_own_file(home):
    agent = Agent("chat-a")
    other = home / ".cache" / "newdir"

    def someone():
        time.sleep(0.2)
        other.mkdir()
        (other / "theirs").write_text("t")

    t = threading.Thread(target=someone)
    t.start()
    assert run_command(agent, home, f"sleep 0.5; echo x > {other}/out") == 0
    t.join(10)
    assert paths("chat-a") == {f"{other}/out"}


def _legacy_store(home, chat="chat-a"):
    h = str(home)
    now = time.time()

    def e(path, tool="terminal", command="make", **kw):
        return {"path": path, "by": chat, "tool": tool, "command": command, "time": now, "size": 1, "dir": True,
                "exists": True, "checked": now, "exact": True, **kw}

    entries = [
        e(f"{h}/.cache/watcher-only"),
        e(f"{h}/Projects/other/docs", command="cargo test"),
        e(f"{h}/.cache/shared-one", exact=False),
        e(f"{h}/.cache/gone-watcher", exists=False, deleted_by=chat),
        e(f"{h}/.cache/y", command=f"mkdir -p {h}/.cache/y/z"),
        e(f"{h}/Projects/repo/build", command="mkdir build"),
        e(f"{h}/.cache/wt", command="git -C ~/r worktree add ~/.cache/wt -b x origin/main"),
        e(f"{h}/.cache/note.md", tool="write_file", command=""),
        e(f"{h}/.cache/p", tool="patch", command=""),
        e(f"{h}/.cache/tmp.abc", command="mktemp -d ~/.cache/tmp.XXX"),
        e(f"{h}/out.log", command="make > ~/out.log"),
        e(f"{h}/.cache/sub", command="mkdir -p ~/.cache/other/x"),
        e(f"{h}/.cache/site/gen", command="mkdir -p ~/.cache/site/gen && cat > ~/.cache/site/gen/g.sh <<'EOF'\n#!/bin/sh\n# it's cut"),
        e("docker-volume:v1", command="docker volume create v1", kind="volume"),
    ]
    data = {"chat": chat, "entries": entries, "tree": {}, "names": {}}
    d = cp.store_dir()
    d.mkdir(parents=True, exist_ok=True)
    (d / f"{chat}.json").write_text(json.dumps(data))
    return h


PROVEN = {".cache/site/gen", ".cache/y", "Projects/repo/build", ".cache/wt", ".cache/note.md", ".cache/p", ".cache/tmp.abc",
          "out.log"}


def test_watcher_records_are_dropped_on_read_and_purged(home):
    h = _legacy_store(home)
    want = {f"{h}/{p}" for p in PROVEN} | {"docker-volume:v1"}
    assert {e["path"] for e in cp.load("chat-a")["entries"]} == want
    _legacy_store(home, "chat-b")
    counts = cp.purge_unproven()
    assert counts == {"chats": 2, "changed": 2, "kept": 2 * len(want), "dropped": 2 * 5}
    raw = json.loads((cp.store_dir() / "chat-a.json").read_text())
    assert {e["path"] for e in raw["entries"]} == want
    assert all(e.get("source") in ("file_tool", "command") for e in raw["entries"])
    assert cp.purge_unproven() == {"chats": 2, "changed": 0, "kept": 2 * len(want), "dropped": 0}


def test_a_watcher_record_never_lets_a_chat_delete_without_a_card(home, monkeypatch):
    from tools import approval_automode as A
    calls = []

    def complete(stage, system, user, max_tokens):
        calls.append(stage)
        return "<block>yes</block>" if stage == 1 else \
            "<block>yes</block><category>Irreversible Local Destruction</category><reason>not its own</reason>"

    monkeypatch.setenv("HOME", str(home))
    h = _legacy_store(home)
    other = Path(f"{h}/Projects/other/docs")
    other.mkdir(parents=True)
    agent = types.SimpleNamespace(session_id="S-chat-a", _current_task_id="t", _process_owner_task_ids={"t"},
                                  _approval_review_messages=[], _session_db=None, _subagent_id=None,
                                  _parent_subagent_id=None, _inherited_conversation_id="chat-a",
                                  _approval_review_root_session=None)
    assert str(other) not in cp.own_paths(agent)
    A.set_complete_override(complete)
    try:
        assert A.review("terminal", {"command": f"rm -rf {other}"}, agent=agent, cwd=None).decision == "block"
    finally:
        A.set_complete_override(None)
    assert calls
    out = cp.delete(agent, [str(other)])
    assert out["unknown"] == [str(other)] and other.exists()
