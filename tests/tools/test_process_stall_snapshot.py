"""Many waiting subagents share one /proc table for stall sampling.

Every waiting subagent's await_exit pass samples its watched job, and each sample read the CPU of the job's process
tree. With sixty waiting subagents that was a full /proc scan about twelve times a second. The table of every
process is now read at most about once a second and shared; the stall verdicts stay what they were.
"""

import os
import signal
import subprocess
import sys
import threading
import time

import pytest

from tools import delegate_tool_wait as W
from tools import process_registry_stall as stall
from tools.process_registry import _CompletionEvent

WATCHED = 60


def _reference_tree_cpu(pid):
    """The tree CPU read before the shared table: a full /proc scan on every call."""
    root = stall._stat_fields(pid)
    if root is None:
        return None
    pgid = root[2]
    members = {pid: root}
    parents = {}
    table = {}
    for name in [n for n in os.listdir("/proc") if n.isdigit()]:
        fields = stall._stat_fields(int(name))
        if fields is not None:
            table[int(name)] = fields
            parents.setdefault(int(fields[1]), []).append(int(name))
    pending = [pid]
    while pending:
        for child in parents.get(pending.pop(), []):
            if child not in members:
                members[child] = table[child]
                pending.append(child)
    for other, fields in table.items():
        if fields[2] == pgid and other not in members:
            members[other] = fields
    return sum(int(f[11]) + int(f[12]) + int(f[13]) + int(f[14]) for f in members.values()) / stall._CLK_TCK


class _Session:
    def __init__(self, sid, pid):
        self.id = sid
        self.pid = pid
        self.pid_scope = "host"
        self.env_ref = None
        self.detached = False
        self.exited = False
        self.handed_off = False
        self.total_output_chars = 0
        self.command = "sleep 600"
        self.started_at = time.time()
        self._lock = threading.Lock()
        self._stall = None
        self._completion_event = _CompletionEvent()


class _Counter:
    def __init__(self, monkeypatch):
        self.scans = 0
        self.stats = 0
        self._lock = threading.Lock()
        real_listdir, real_open, real_os_open = os.listdir, open, os.open

        def listdir(path="."):
            if path == "/proc":
                with self._lock:
                    self.scans += 1
            return real_listdir(path)

        def count(path):
            if isinstance(path, str) and path.startswith("/proc/") and path.endswith("/stat"):
                with self._lock:
                    self.stats += 1

        def counted_open(path, *args, **kwargs):
            count(path)
            return real_open(path, *args, **kwargs)

        def counted_os_open(path, *args, **kwargs):
            count(path)
            return real_os_open(path, *args, **kwargs)
        monkeypatch.setattr(os, "listdir", listdir)
        monkeypatch.setattr(os, "open", counted_os_open)
        monkeypatch.setattr(stall, "open", counted_open, raising=False)


@pytest.fixture
def sleeper():
    proc = subprocess.Popen(["sleep", "600"], start_new_session=True)
    yield proc
    proc.kill()
    proc.wait()


def _spawn_tree(code):
    """A session leader running *code* with a child of its own that runs the same."""
    script = f"import subprocess, sys\nsubprocess.Popen([sys.executable, '-c', {code!r}])\n{code}\n"
    return subprocess.Popen([sys.executable, "-c", script], start_new_session=True)


def _kill_tree(proc):
    try:
        os.killpg(proc.pid, signal.SIGKILL)
    except ProcessLookupError:
        pass
    proc.wait()


def test_sixty_watched_jobs_scan_proc_about_once_a_second(monkeypatch, sleeper):
    sessions = [_Session(f"proc_{i}", sleeper.pid) for i in range(WATCHED)]
    start = time.time()
    for i, session in enumerate(sessions):
        stall.sample(session, start)
        session._stall.sampled_at = start - stall.SAMPLE_SECONDS * i / WATCHED
    counter = _Counter(monkeypatch)
    began = time.monotonic()
    while time.monotonic() - began < 3.0:
        for session in sessions:
            stall.sample(session)
        time.sleep(0.05)
    elapsed = time.monotonic() - began
    scans = counter.scans / elapsed
    print(f"\n/proc scans {scans:.2f}/s, /proc/<pid>/stat reads {counter.stats / elapsed:.0f}/s with {WATCHED} jobs")
    assert scans <= 1.5, f"{scans:.1f} /proc scans a second for {WATCHED} watched jobs"
    assert all(s._stall.cpu is not None for s in sessions)


def test_the_shared_table_gives_the_same_tree_cpu_as_a_full_scan(sleeper):
    busy = _spawn_tree("while True: pass")
    try:
        time.sleep(1.5)
        stall._forget_snapshot()
        idle = stall.tree_cpu_seconds(sleeper.pid)
        assert idle == _reference_tree_cpu(sleeper.pid)
        before = _reference_tree_cpu(busy.pid)
        stall._forget_snapshot()
        shared = stall.tree_cpu_seconds(busy.pid)
        after = _reference_tree_cpu(busy.pid)
        root = stall._stat_fields(busy.pid)
        assert shared > (int(root[11]) + int(root[12])) / stall._CLK_TCK + 0.2, "the busy child is counted"
        assert before <= shared <= after
    finally:
        _kill_tree(busy)
    assert stall.tree_cpu_seconds(busy.pid) is None
    assert stall.tree_cpu_seconds(None) is None


def test_a_job_started_after_the_last_scan_is_read_at_once(sleeper):
    stall._forget_snapshot()
    assert stall.tree_cpu_seconds(sleeper.pid) is not None
    late = subprocess.Popen(["sleep", "600"], start_new_session=True)
    try:
        assert stall.tree_cpu_seconds(late.pid) == _reference_tree_cpu(late.pid)
    finally:
        late.kill()
        late.wait()


def _reference_read(pid):
    cpu = _reference_tree_cpu(pid)
    return None if cpu is None else (cpu, 0.0)


def _verdicts(monkeypatch, read):
    """Stall verdicts of a busy, an idle and an exited tree over the same short windows, with *read* as tree CPU."""
    monkeypatch.setattr(stall, "tree_cpu_read", read)
    busy = _spawn_tree("while True: pass")
    idle = _spawn_tree("import time; time.sleep(600)")
    gone = subprocess.Popen(["true"], start_new_session=True)
    gone.wait()
    sessions = {"busy": _Session("proc_busy", busy.pid), "idle": _Session("proc_idle", idle.pid),
                "gone": _Session("proc_gone", gone.pid)}
    seen = {name: [] for name in sessions}
    try:
        began = time.time()
        while time.time() - began < 4.0:
            for name, session in sessions.items():
                found = stall.verdict(session)
                seen[name].append(None if found is None else found.kind)
            time.sleep(0.1)
        claims = {name: stall.claim(session) for name, session in sessions.items()}
        claims_again = {name: stall.claim(session) for name, session in sessions.items()}
    finally:
        _kill_tree(busy)
        _kill_tree(idle)
    gone_cpu = read(gone.pid)
    sessions["gone"].exited = True
    return {
        "busy": set(seen["busy"]), "idle_last": seen["idle"][-1], "idle_first": seen["idle"][0],
        "gone": set(seen["gone"]), "gone_cpu": gone_cpu, "gone_after_exit": stall.verdict(sessions["gone"]),
        "claimed": {name: text is not None for name, text in claims.items()},
        "claimed_again": {name: text is not None for name, text in claims_again.items()},
        "judged": {name: s._stall.idle_judged for name, s in sessions.items() if s._stall is not None},
    }


def test_stall_verdicts_match_the_full_scan(monkeypatch):
    monkeypatch.setattr(stall, "stall_threshold_seconds", lambda: 2.0)
    monkeypatch.setattr(stall, "quiet_threshold_seconds", lambda: 0.0)
    monkeypatch.setattr(stall, "SAMPLE_SECONDS", 0.2)
    monkeypatch.setattr(stall, "CPU_WINDOW_SECONDS", 1.0)
    shared = _verdicts(monkeypatch, stall.tree_cpu_read)
    full = _verdicts(monkeypatch, _reference_read)
    assert shared == full
    assert shared["busy"] == {None} and shared["idle_first"] is None and shared["idle_last"] == "idle"
    assert shared["gone"] == {None}
    assert shared["claimed"] == {"busy": False, "idle": True, "gone": False}
    assert shared["claimed_again"] == {"busy": False, "idle": False, "gone": False}
    assert shared["gone_cpu"] is None and shared["gone_after_exit"] is None
    assert shared["judged"] == {"busy": True, "idle": True, "gone": False}


def _one_scan_cpu():
    """CPU of one full /proc scan as the shared table costs it on this host."""
    cpu = time.process_time()
    for _ in range(3):
        _reference_tree_cpu(os.getpid())
    return (time.process_time() - cpu) / 3


def test_sixty_waiting_delegates_cost_little_cpu_over_ten_seconds(monkeypatch, sleeper):
    sessions = {f"proc_{i}": _Session(f"proc_{i}", sleeper.pid) for i in range(WATCHED)}
    monkeypatch.setattr(W, "_session", sessions.get)
    monkeypatch.setattr(W, "_set_status", lambda *a, **k: None)
    monkeypatch.setattr(stall, "stall_threshold_seconds", lambda: 3600.0)
    monkeypatch.setattr(stall, "quiet_threshold_seconds", lambda: 0.0)
    stop = threading.Event()
    threads = []
    for sid in sessions:
        child = type("Child", (), {})()
        vars(child)[W.WAITS_ATTR] = [{"session_id": sid, "command": "sleep 600", "deadline": time.time() + 600}]
        threads.append(threading.Thread(target=W.await_exit, args=(child, None, stop.is_set), daemon=True))
    for thread in threads:
        thread.start()
        time.sleep(W._POLL_SECONDS / WATCHED)
    cpu, began = time.process_time(), time.monotonic()
    time.sleep(10.0)
    cpu, elapsed = time.process_time() - cpu, time.monotonic() - began
    stop.set()
    for thread in threads:
        thread.join(5)
    scan = _one_scan_cpu()
    budget = elapsed * (0.02 + 1.5 * scan)
    print(f"\n{WATCHED} waiting delegates: {cpu:.3f} s CPU in {elapsed:.1f} s; one full /proc scan "
          f"{scan * 1000:.0f} ms CPU; budget {budget:.3f} s")
    assert all(s._stall is not None and s._stall.cpu is not None for s in sessions.values())
    assert cpu < budget
