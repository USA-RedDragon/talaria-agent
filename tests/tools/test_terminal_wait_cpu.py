"""A waiting terminal command blocks on process exit and output instead of polling."""

import os
import threading
import time

import pytest

from tools import interrupt
from tools.environments import base_output
from tools.environments.local import LocalEnvironment

pytestmark = pytest.mark.skipif(os.name == "nt", reason="POSIX process waits")


@pytest.fixture
def env(tmp_path):
    environment = LocalEnvironment(cwd=str(tmp_path), timeout=60)
    environment.execute("true")
    return environment


def _switches(tid):
    try:
        with open(f"/proc/self/task/{tid}/status") as status:
            for line in status:
                if line.startswith("voluntary_ctxt_switches"):
                    return int(line.split()[1])
    except FileNotFoundError:
        return None
    return None


def _run(env, results, command, **kwargs):
    thread = threading.Thread(target=lambda: results.append(env.execute(command, **kwargs)))
    thread.start()
    return thread


@pytest.mark.skipif(not os.path.exists("/proc/self/task"), reason="needs /proc thread status")
def test_a_quiet_command_wakes_its_threads_less_than_once_a_second(env, monkeypatch):
    tids = {}
    original_wait = LocalEnvironment._wait_for_process
    original_drain = base_output._drain_stdout

    def wait(self, *args, **kwargs):
        tids["wait"] = threading.get_native_id()
        return original_wait(self, *args, **kwargs)

    def drain(*args, **kwargs):
        tids["drain"] = threading.get_native_id()
        return original_drain(*args, **kwargs)

    monkeypatch.setattr(LocalEnvironment, "_wait_for_process", wait)
    monkeypatch.setattr(base_output, "_drain_stdout", drain)
    monkeypatch.setattr(base_output, "_start_drain_thread", _start_drain_thread_via(drain))
    results = []
    caller = _run(env, results, "sleep 4")
    time.sleep(1.0)
    tids["caller"] = caller.native_id
    before = {name: _switches(tid) for name, tid in tids.items()}
    time.sleep(2.0)
    after = {name: _switches(tid) for name, tid in tids.items()}
    caller.join()
    assert {"wait", "caller"} <= set(before)
    wakes = {name: after[name] - before[name] for name in before}
    assert sum(wakes.values()) <= 4, wakes
    assert results[0]["returncode"] == 0


def _start_drain_thread_via(drain):
    from agent.deadline import start_pooled

    def start(proc, output, stop=None):
        return start_pooled(lambda: drain(proc, output, stop), "terminal-drain")
    return start


_FORTY_QUIET = """
import sys, threading, time
from tools.environments.local import LocalEnvironment
env = LocalEnvironment(cwd=sys.argv[1], timeout=60)
env.execute("true")
codes = []
threads = [threading.Thread(target=lambda: codes.append(env.execute("sleep 11")["returncode"])) for _ in range(40)]
for thread in threads:
    thread.start()
time.sleep(1.0)
cpu0, wall0 = time.process_time(), time.monotonic()
time.sleep(9.0)
cpu1, wall1 = time.process_time(), time.monotonic()
for thread in threads:
    thread.join()
print(codes.count(0), (cpu1 - cpu0) / (wall1 - wall0))
"""


def test_forty_quiet_commands_cost_almost_no_cpu(tmp_path):
    import subprocess
    import sys

    root = os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
    done = subprocess.run([sys.executable, "-c", _FORTY_QUIET, str(tmp_path)], cwd=root, capture_output=True,
                          text=True, timeout=60, check=False)
    assert done.returncode == 0, done.stderr[-2000:]
    ok, cores = done.stdout.split()
    assert int(ok) == 40
    assert float(cores) < 0.006, cores


def test_commands_reuse_threads_and_start_no_unnamed_ones(env, monkeypatch):
    for i in range(4):
        env.execute("echo warm", stdin_data="x" if i % 2 else None)
    started = []
    original = threading.Thread.start

    def start(thread):
        started.append(thread.name)
        return original(thread)

    monkeypatch.setattr(threading.Thread, "start", start)
    outputs = [env.execute("cat; echo", stdin_data=f"in{i}" if i % 2 else None) for i in range(20)]
    assert [r["output"].strip() for r in outputs] == [f"in{i}" if i % 2 else "" for i in range(20)]
    assert not [name for name in started if name.startswith("Thread-")], started
    assert len(started) <= 2, started


def test_output_and_exit_codes_match(env):
    big = env.execute("seq 1 40000; printf 'tail'; exit 3")
    assert big["returncode"] == 3
    assert big["output"] == "\n".join(str(i) for i in range(1, 40001)) + "\ntail"
    late = env.execute("(sleep 0.3; echo after) & echo first; wait; exit 7")
    assert (late["output"].split(), late["returncode"]) == (["first", "after"], 7)
    utf = env.execute("printf 'h\\xc3\\xa9llo\\n'")
    assert utf["output"] == "héllo\n"


def test_backgrounded_grandchild_does_not_hold_the_wait(env):
    start = time.monotonic()
    result = env.execute("(sleep 4 &); echo ok")
    assert time.monotonic() - start < 2.5
    assert (result["output"], result["returncode"]) == ("ok\n", 0)


def test_timeout_kills_and_reports_like_before(env):
    start = time.monotonic()
    result = env.execute("echo partial; sleep 30", timeout=1)
    assert 0.9 < time.monotonic() - start < 3.5
    assert result["returncode"] == 124 and result.get("hermes_timed_out") is True
    assert result["output"] == "partial\n\n[Command timed out after 1s]"


def _alive(pid):
    try:
        os.kill(pid, 0)
    except ProcessLookupError:
        return False
    with open(f"/proc/{pid}/stat") as stat:
        return stat.read().split()[2] != "Z"


@pytest.mark.parametrize("delay", [0.0, 0.6])
def test_interrupt_kills_promptly_while_the_command_is_quiet(env, tmp_path, delay):
    pidfile = tmp_path / "pid"
    results = []
    caller = _run(env, results, f"sleep 60 & echo $! > {pidfile}; echo started; wait")
    while not pidfile.exists() or not pidfile.read_text().strip():
        time.sleep(0.01)
    time.sleep(delay)
    start = time.monotonic()
    interrupt.set_interrupt(True, caller.ident)
    try:
        caller.join(5)
        elapsed = time.monotonic() - start
    finally:
        interrupt.set_interrupt(False, caller.ident)
    assert elapsed < 0.5, elapsed
    assert results[0]["returncode"] == 130 and results[0]["hermes_interrupted"] is True
    assert results[0]["output"] == "started\n\n[Command interrupted]"
    deadline = time.monotonic() + 3
    while _alive(int(pidfile.read_text())) and time.monotonic() < deadline:
        time.sleep(0.02)
    assert not _alive(int(pidfile.read_text()))


def test_yield_hands_the_quiet_process_over_promptly(env):
    handed = []

    def handler(proc, output):
        handed.append((proc, output, time.monotonic()))
        return {"output": output, "returncode": None, "session": "bg"}

    results = []
    caller = _run(env, results, "echo ready; sleep 30", yield_handler=handler)
    time.sleep(0.8)
    start = time.monotonic()
    interrupt.request_yield(caller.ident)
    caller.join(5)
    proc, output, at = handed[0]
    assert at - start < 0.5
    assert output == "ready\n" and proc.poll() is None
    assert results[0]["yield_reason"] == "user_message"
    proc.kill()
    proc.wait()


def test_auto_background_fires_on_time_while_quiet(env):
    handed = []

    def handler(proc, output):
        handed.append((proc, time.monotonic()))
        return {"output": output, "returncode": None}

    start = time.monotonic()
    result = env.execute("sleep 30", yield_handler=handler, yield_after=0.7)
    proc, at = handed[0]
    assert 0.6 < at - start < 1.2
    assert result["yield_reason"] == "auto_background"
    proc.kill()
    proc.wait()


def test_activity_heartbeat_keeps_firing_without_output(env, monkeypatch):
    from tools.environments import base

    monkeypatch.setattr(base, "touch_activity_if_due", _fast_touch(base.touch_activity_if_due))
    beats = []
    base.set_activity_callback(beats.append)
    try:
        env.execute("sleep 2.2")
    finally:
        base.set_activity_callback(None)
    assert 3 <= len(beats) <= 6, beats


def _fast_touch(original):
    def touch(state, label):
        state["interval"] = 0.5
        return original(state, label)
    return touch


def test_waiting_commands_hold_a_bounded_number_of_fds(env):
    if not os.path.exists("/proc/self/fd"):
        pytest.skip("needs /proc/self/fd")
    before = len(os.listdir("/proc/self/fd"))
    for _ in range(30):
        env.execute("true")
    assert len(os.listdir("/proc/self/fd")) - before < 6
