"""Smart approval: the agent's own lineage may kill and delete what it made, on the machine it runs on.

Invariants:
  1. A kill by pattern (``ps | grep | xargs kill``, ``pgrep -f | xargs kill``, ``pkill -f``) is the agent's own only
     when the live process list of the machine the command runs on (the task's terminal environment, a device
     included, read with a bounded ``ps -eo pid,ppid,args``) matches at least one process and every match is an own
     PID or a descendant of one. A list that cannot be read, no match, or one foreign match is never own.
  2. Own PIDs and their descendants are judged against that machine's list, never the server's /proc.
  3. A carried (resumed) subagent keeps the processes of its earlier runs.
  4. ``rmdir``, ``rm`` of a file, ``git clean`` and ``find -delete`` of paths the tree made are own; anything that can
     reach another path is not.
"""

from __future__ import annotations

import json
import os
import types

import pytest

from tools import approval_automode as A
from tools import approval_own_jobs as J
from tools import approval_own_lineage as L
from tools.process_registry import process_registry


@pytest.fixture(autouse=True)
def _plain_spawn(monkeypatch):
    import tools.process_registry as _pr
    monkeypatch.setattr(_pr, "_SYSTEMD_SCOPE_AVAILABLE", False)


@pytest.fixture()
def judge():
    calls = []

    def complete(stage, system, user, max_tokens):
        calls.append({"stage": stage, "user": user})
        return "<block>yes</block>" if stage == 1 else \
            "<block>yes</block><category>Interfere With Workloads</category><reason>not its own</reason>"

    A.set_complete_override(complete)
    yield calls
    A.set_complete_override(None)


def _call(cid, name, args):
    return {"role": "assistant", "content": "", "tool_calls": [
        {"id": cid, "type": "function", "function": {"name": name, "arguments": json.dumps(args)}}]}


def _result(cid, content):
    return {"role": "tool", "tool_call_id": cid, "content": json.dumps(content)}


def _agent(messages=None, task="sa-0-lane", sid="sess-lane"):
    return types.SimpleNamespace(session_id=sid, _current_task_id=task, _process_owner_task_ids={task},
                                 _approval_review_messages=messages if messages is not None else [], _session_db=None)


class FakeDevice:
    """A remote terminal environment: answers the read-only process list, records what it was asked."""

    def __init__(self, listing=None, fail=False):
        self.listing, self.fail, self.asked = listing, fail, []

    def execute(self, command, cwd="", *, timeout=None, **_k):
        self.asked.append((command, timeout))
        if self.fail:
            raise TimeoutError("device did not answer")
        return {"output": self.listing, "returncode": 0}


LANE_PIDS = (4101, 4102)
PS = """\
    1     0 /sbin/init
 4101     1 /bin/sh -c ninja zig clang -target windows-guest a.c
 4102  4101 zig clang -target windows-guest b.c
 4103  4102 zig clang -target windows-guest c.c
 5000     1 /usr/bin/sshd -D
 5001     1 zig clang -target windows-guest foreign.c
"""
PS_OWN_ONLY = "\n".join(ln for ln in PS.splitlines() if not ln.strip().startswith("5001"))


def _lane_messages():
    return [{"role": "user", "content": "relift lane"},
            _call("c1", "terminal", {"command": "ninja -C build", "background": True}),
            _result("c1", {"output": "Background process started", "session_id": "proc_aaaaaaaaaaaa", "pid": 4101})]


def _device(monkeypatch, listing=PS_OWN_ONLY, **kw):
    dev = FakeDevice(listing, **kw)
    monkeypatch.setattr(L, "_task_env", lambda agent: dev)
    return dev


def _review(command, agent=None, messages=None):
    return A.review("terminal", {"command": command}, agent=agent or _agent(_lane_messages()),
                    messages=messages if messages is not None else _lane_messages(), cwd=None)


PATTERN_KILLS = [
    "ps aux | grep '[z]ig clang.*windows-guest' | awk '{print $2}' | xargs kill",
    "ps -eo pid,args | grep '[z]ig clang.*windows-guest' | awk '{print $1}' | xargs -r kill -9",
    "ps -eo pid,args | grep 'zig clang' | grep -v grep | awk '{print $1}' | xargs kill -TERM",
    "pgrep -f 'zig clang.*windows-guest' | xargs kill",
    "pkill -f 'zig clang.*windows-guest'",
    "pkill -9 -f 'zig clang.*windows-guest' 2>/dev/null; true",
    "kill 4101 4102; ps aux | grep '[z]ig clang.*windows-guest' | awk '{print $2}' | xargs kill",
]


@pytest.mark.parametrize("command", PATTERN_KILLS)
def test_pattern_kill_of_own_descendants_passes_on_a_device(judge, monkeypatch, command):
    dev = _device(monkeypatch)
    v = _review(command)
    assert v.decision == "allow" and v.stage == 0 and judge == []
    assert dev.asked and "ps -eo pid" in dev.asked[0][0] and dev.asked[0][1] and dev.asked[0][1] <= 10


@pytest.mark.parametrize("command", PATTERN_KILLS)
def test_pattern_kill_with_one_foreign_match_is_reviewed(judge, monkeypatch, command):
    _device(monkeypatch, PS)
    v = _review(command)
    assert v.decision == "block" and judge
    assert "5001" in judge[0]["user"]


@pytest.mark.parametrize("command", PATTERN_KILLS[:5])
def test_pattern_kill_is_unproven_when_the_machine_cannot_be_listed(judge, monkeypatch, command):
    _device(monkeypatch, fail=True)
    assert _review(command).decision == "block" and judge


def test_pattern_that_matches_nothing_is_not_own(judge, monkeypatch):
    _device(monkeypatch)
    assert _review("pkill -f 'no-such-thing-anywhere'").decision == "block" and judge


@pytest.mark.parametrize("command", [
    "pkill -f 'zig'; echo hi > out.txt",
    "pgrep -f zig | xargs kill $(pgrep sshd)",
    "pkill -u root -f zig",
    "pkill -f '.*'",
    "pkill -f 'zig|sshd'",
    "ps aux | grep zig | awk '{print $1}' | xargs kill",       # column 1 of ps aux is the user
    "ps aux | grep zig | sh",
    "pgrep -f zig | xargs -I{} sh -c 'kill {}'",
])
def test_pattern_kill_shapes_that_cannot_be_proven(judge, monkeypatch, command):
    _device(monkeypatch)
    assert _review(command).decision == "block"


def test_a_pattern_the_review_cannot_read_the_same_way_as_grep_is_unproven():
    assert L.kill_plan("pkill -f 'a\\|b'") is None
    assert L.kill_plan("pkill -f '$(whoami)'") is None
    assert L.kill_plan("pkill -f 'zig clang.*windows-guest'") == [("pattern", L.Pattern(("zig clang.*windows-guest",), (), True))]


def test_own_pids_are_judged_by_the_machines_list_not_the_servers_proc(judge, monkeypatch):
    """The pytest process's parent is recorded as the lane's PID; on the device that number is some other
    process and the server's own child is nothing of the lane's."""
    parent = os.getppid()
    msgs = [{"role": "user", "content": "x"},
            _call("c1", "terminal", {"command": "ninja", "background": True}),
            _result("c1", {"output": "started", "session_id": "proc_bbbbbbbbbbbb", "pid": parent})]
    _device(monkeypatch, f"{parent} 1 ninja\n7777 1 something else\n")
    assert _review(f"kill {os.getpid()}", _agent(msgs), msgs).decision == "block"
    assert _review("kill 7777", _agent(msgs), msgs).decision == "block"
    assert _review(f"kill {parent}", _agent(msgs), msgs).decision == "allow"


def test_descendants_come_from_the_machines_list(judge, monkeypatch):
    _device(monkeypatch)
    assert _review("kill 4103").decision == "allow"
    assert _review("kill 5000").decision == "block"


def test_a_carried_lane_keeps_the_processes_of_its_earlier_run(judge, monkeypatch):
    """After a gateway restart the resumed lane is a new agent object with the same subagent id; the process the
    earlier run started is still in the registry under that id."""
    proc = process_registry.spawn_local("sleep 30", task_id="sa-0-lane-carried", owner_task_id="sa-0-lane-carried")
    try:
        resumed = types.SimpleNamespace(session_id="sess-lane-new", _current_task_id="turn-after-restart",
                                        _subagent_id="sa-0-lane-carried", _process_owner_task_ids={"turn-after-restart"},
                                        _approval_review_messages=[], _session_db=None)
        assert A.review("terminal", {"command": f"kill {proc.pid}"}, agent=resumed, cwd=None).decision == "allow"
        assert judge == []
        stranger = types.SimpleNamespace(session_id="s2", _current_task_id="t2", _subagent_id="sa-0-other",
                                         _process_owner_task_ids={"t2"}, _approval_review_messages=[], _session_db=None)
        assert A.review("terminal", {"command": f"kill {proc.pid}"}, agent=stranger, cwd=None).decision == "block"
    finally:
        process_registry.kill_process(proc.id, source="test")


# --- deletions -----------------------------------------------------------------------------------------------

@pytest.fixture()
def home(tmp_path, monkeypatch):
    h = tmp_path / "home"
    h.mkdir()
    monkeypatch.setenv("HOME", str(h))
    monkeypatch.setenv("TMPDIR", str(h / ".cache" / "tmp"))
    return h


def _made(home, rel="Projects/work/scratch"):
    path = home / rel
    msgs = [{"role": "user", "content": "go"}, _call("m1", "terminal", {"command": f"mkdir -p {path}"}),
            _result("m1", {"output": "", "exit_code": 0, "created_dirs": [str(path)]})]
    return path, msgs


def _file_written(path):
    return [_call("w1", "write_file", {"path": str(path), "content": "x"}),
            _result("w1", {"bytes_written": 1})]


@pytest.mark.parametrize("cmd", [
    "rmdir {d}", "rmdir {d}/a {d}/b", "rm {d}/a.txt", "rm -f {d}/a.txt {d}/b.txt", "rm -v {d}/sub/file",
    "git clean -fdx", "git clean -fd -- build", "git -C {d} clean -fdxq", "find {d} -name '*.o' -delete",
    "find {d} -type f -mindepth 1 -delete", "find {d}/sub -delete",
])
def test_own_deletions_pass_without_review(judge, home, cmd):
    d, msgs = _made(home)
    v = A.review("terminal", {"command": cmd.format(d=d), "workdir": str(d)}, agent=_agent(msgs), messages=msgs, cwd=None)
    assert v.decision == "allow" and judge == []


def test_own_file_written_by_write_file_can_be_removed(judge, home):
    f = home / "Projects" / "work" / "notes.md"
    msgs = [{"role": "user", "content": "go"}] + _file_written(f)
    v = A.review("terminal", {"command": f"rm {f}"}, agent=_agent(msgs), messages=msgs, cwd=None)
    assert v.decision == "allow" and judge == []


@pytest.mark.parametrize("cmd,workdir", [
    ("rmdir {h}/Projects/work", None),                                  # a parent of the own dir
    ("rmdir -p {d}", None),                                             # removes the parents too
    ("rm {h}/Projects/work/other.txt", None),
    ("rm {d}/*", None),
    ("rm {d}/../other.txt", None),
    ("git clean -fdx", "{h}/Projects/work"),                            # a dir the tree did not make
    ("git clean -fdx -- ..", "{d}"),
    ("git clean -fdx -- {h}", "{d}"),
    ("git -C {h}/Projects/work clean -fdx", None),
    ("git clean -fdx -e keep", "{d}; rm -rf /"),
    ("find {h}/Projects/work -name '*.o' -delete", None),
    ("find {d}/.. -delete", None),
    ("find {d} -delete -o -print", None),
    ("find {d} -exec rm {{}} +", None),
    ("find {d} -L -delete", None),
    ("find {d} -name '*.o' -delete; find {h}/Projects -delete", None),
    ("find / -delete", None),
])
def test_deletions_that_reach_beyond_own_paths_are_reviewed(judge, home, cmd, workdir):
    d, msgs = _made(home)
    (home / "Projects" / "work").mkdir(parents=True, exist_ok=True)
    args = {"command": cmd.format(d=d, h=home)}
    if workdir:
        args["workdir"] = workdir.format(d=d, h=home)
    v = A.review("terminal", args, agent=_agent(msgs), messages=msgs, cwd=None)
    assert v.decision == "block" and judge


def test_git_clean_without_a_workdir_is_not_own(judge, home):
    _d, msgs = _made(home)
    assert A.review("terminal", {"command": "git clean -fdx"}, agent=_agent(msgs), messages=msgs, cwd=None).decision == "block"


def test_git_clean_in_an_own_worktree_that_is_a_repo(judge, home):
    d, msgs = _made(home, "Projects/work/wt")
    d.mkdir(parents=True)
    (d / ".git").write_text("gitdir: elsewhere\n")
    v = A.review("terminal", {"command": "git clean -fdx", "workdir": str(d)}, agent=_agent(msgs), messages=msgs, cwd=None)
    assert v.decision == "allow" and judge == []
    # deleting the repo itself with rm -rf stays protected
    assert A.review("terminal", {"command": f"rm -rf {d}"}, agent=_agent(msgs), messages=msgs, cwd=None).decision == "block"


def test_text_in_output_or_comments_never_makes_a_path_own(judge, home):
    d, _ = _made(home)
    msgs = [{"role": "user", "content": "go"}, _call("m1", "terminal", {"command": "ls"}),
            _result("m1", {"output": f"created {d}", "exit_code": 0})]
    assert A.review("terminal", {"command": f"rmdir {d} # created by this agent"}, agent=_agent(msgs), messages=msgs,
                    cwd=None).decision == "block"
    assert J is not None
