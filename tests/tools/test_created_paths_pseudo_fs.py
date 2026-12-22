"""Kernel filesystems are never a chat's leftovers, and a keep made in the current session stays decided
(tools/created_paths.py). A sandbox that makes its own /proc made the tracker report /proc as created and
root-owned; the prompt then told the agent to ``sudo rm -rf`` a mount point, and its keeps never stuck."""

from __future__ import annotations

import json

import pytest

from tools import created_paths as cp


class Agent:
    def __init__(self, session_id="chat-1", subagent_id=None, parent=None):
        self.session_id = session_id
        self._approval_review_root_session = "chat-1"
        self._inherited_conversation_id = "chat-1"
        self._subagent_id = subagent_id
        self._parent_subagent_id = parent
        self._current_task_id = "default"


MOUNTS = (
    "proc /proc proc rw,nosuid 0 0\nsysfs /sys sysfs rw 0 0\ndevtmpfs /dev devtmpfs rw 0 0\n"
    "tmpfs /run tmpfs rw 0 0\ncgroup2 /sys/fs/cgroup cgroup2 rw 0 0\n/dev/nvme0n1p2 / ext4 rw 0 0\n"
    "tmpfs /home/u/scratch tmpfs rw 0 0\n"
)


@pytest.fixture()
def home(tmp_path, monkeypatch):
    monkeypatch.setenv("HERMES_HOME", str(tmp_path / "hermes"))
    return tmp_path / "home"


@pytest.mark.parametrize("path,pseudo", [
    ("/proc", True), ("/proc/self/fd/3", True), ("/sys/fs/cgroup/x", True), ("/dev/shm/f", True),
    ("/run/user/1000/x", True), ("/home/u/.cache/relift", False), ("/home/u/scratch/a", False),
    ("/procurement", False),
])
def test_pseudo_filesystem_paths_are_told_by_mount_data(path, pseudo):
    assert cp.is_pseudo_path(path, MOUNTS) is pseudo


def test_warm_path_checks_skip_mount_table_walks(monkeypatch):
    table = MOUNTS + 'proc /home/u/guest\\040kernel proc rw 0 0\n'
    assert cp.is_pseudo_path('/home/u/guest kernel', table)
    checked = []
    within = cp._within
    monkeypatch.setattr(cp, '_within', lambda path, root: checked.append(root) or within(path, root))
    assert cp.is_pseudo_path('/home/u/guest kernel/cpu', table)
    assert not cp.is_pseudo_path('/home/u/guest kernels', table)
    assert not cp.is_pseudo_path('/home/u/scratch/f', table)
    assert not set(checked) - set(cp._KERNEL_MOUNTS)


def test_one_mount_snapshot_per_trace_batch(home, monkeypatch):
    reads = []
    monkeypatch.setattr(cp, '_mount_table', lambda: reads.append(1) or MOUNTS)
    items = [{'path': f'/home/u/scratch/{i}'} for i in range(50)] + [{'path': '/run/transient'}]
    assert len(cp.record(Agent(), items, 'terminal', source='trace')) == 50
    assert len(reads) == 1
    monkeypatch.setattr(cp, '_mount_table', lambda: MOUNTS + 'proc /home/u/scratch proc rw 0 0\n')
    assert not cp.record(Agent(), [{'path': '/home/u/scratch/new'}], 'terminal', source='trace')


def test_a_recorded_proc_is_dropped_when_the_record_is_read(home):
    agent = Agent(subagent_id="sa-0-688f4600")
    cp.record(agent, [{"path": "/home/u/.cache/keepme", "dir": True}], "terminal")
    data = cp.load("chat-1")
    data["entries"].append({"path": "/proc", "by": "sa-0-688f4600", "tool": "terminal", "source": "trace",
                            "command": "E=~/.cache/relift-eval/task1; cd $E", "time": 1.0, "size": 0,
                            "dir": True, "exists": True, "uid": 0, "sudo": True})
    cp._save("chat-1", data)
    assert [e["path"] for e in cp.load("chat-1")["entries"]] == ["/home/u/.cache/keepme"]
    cp.mark_finished(agent)
    assert [e["path"] for e in cp.pending(Agent())] == ["/home/u/.cache/keepme"]
    assert "/proc" not in json.dumps(cp.load("chat-1"))


def test_record_never_takes_a_kernel_mount_point(home):
    added = cp.record(Agent(), [{"path": "/proc", "dir": True, "uid": 0, "sudo": True},
                                {"path": "/sys/kernel/x"}], "terminal", "x", source="trace")
    assert added == [] and cp.load("chat-1")["entries"] == []


def test_the_prompt_offers_sudo_only_inside_the_users_home(home):
    mine = {"path": "/home/u/.cache/root-made", "sudo": True, "dir": True, "by": "chat-1", "time": 1.0}
    other = {"path": "/opt/thing", "sudo": True, "dir": True, "by": "chat-1", "time": 1.0}
    text = cp.notice_text([mine, other], "chat-1", sudo_roots=["/home/u"])
    assert text.count("sudo rm -rf") == 1
    assert "/opt/thing" in text
    line = next(ln for ln in text.splitlines() if ln.startswith("- /opt/thing"))
    assert "sudo rm" not in line and "hand it over" in line
    assert "sudo rm" not in cp.notice_text([other], "chat-1")  # no known home: never offered


def _stale(monkeypatch, now):
    monkeypatch.setattr(cp.time, "time", lambda: now)


def test_a_keep_made_in_this_session_stays_decided_after_a_day(home, monkeypatch):
    agent = Agent(session_id="s1")
    _stale(monkeypatch, 1_000_000.0)
    cp.record(agent, [{"path": "/w/.cache/up", "dir": True}], "terminal")
    assert cp.decide(agent, ["/w/.cache/up"], "keep", "the requested output")["ok"]
    _stale(monkeypatch, 1_000_000.0 + 3 * 86400)
    assert cp.pending(agent) == []  # same session: its own keep counts, however old
    assert [e["path"] for e in cp.pending(Agent(session_id="s2"))] == ["/w/.cache/up"]  # a later session re-decides


def test_the_same_keep_again_renews_it(home, monkeypatch):
    agent = Agent(session_id="s1")
    _stale(monkeypatch, 1_000_000.0)
    cp.record(agent, [{"path": "/w/.cache/up", "dir": True}], "terminal")
    cp.decide(agent, ["/w/.cache/up"], "keep", "the requested output")
    later = Agent(session_id="s2")
    _stale(monkeypatch, 1_000_000.0 + 2 * 86400)
    assert [e["path"] for e in cp.pending(later)] == ["/w/.cache/up"]
    assert cp.decide(later, ["/w/.cache/up"], "keep", "the requested output")["ok"]  # the same words again
    _stale(monkeypatch, 1_000_000.0 + 2 * 86400 + 60)
    assert cp.pending(Agent(session_id="s3")) == []  # fresh: a minute old, not two days
