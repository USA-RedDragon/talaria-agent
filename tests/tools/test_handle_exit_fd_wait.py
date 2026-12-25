"""A process handle with no host pid (a device command) blocks on its exit fd instead of polling."""

import os
import subprocess
import sys
import threading
import time

import pytest

from tools import interrupt
from tools.environments.base import BaseEnvironment

pytestmark = pytest.mark.skipif(os.name == "nt", reason="POSIX pipes")

_ROOT = os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))


class Handle:
    pid = None
    stdin = None
    stderr = None

    def __init__(self, exit_hook=True):
        read_fd, self._write_fd = os.pipe()
        self.stdout = os.fdopen(read_fd, "r", encoding="utf-8", errors="replace")
        self.returncode = None
        self._done = threading.Event()
        self._lock = threading.Lock()
        self._exit_writers = []
        self.kills = 0
        if not exit_hook:
            self.exit_fileno = None

    def feed(self, data):
        raw = data if isinstance(data, bytes) else data.encode()
        while raw:
            raw = raw[os.write(self._write_fd, raw):]

    def finish(self, code):
        with self._lock:
            if self._done.is_set():
                return
            try:
                os.close(self._write_fd)
            except OSError:
                pass
            self.returncode = code
            self._done.set()
            writers, self._exit_writers = self._exit_writers, []
        for fd in writers:
            os.close(fd)

    def exit_fileno(self):
        read_fd, write_fd = os.pipe()
        with self._lock:
            if not self._done.is_set():
                self._exit_writers.append(write_fd)
                return read_fd
        os.close(write_fd)
        return read_fd

    def poll(self):
        return self.returncode if self._done.is_set() else None

    def wait(self, timeout=None):
        self._done.wait(timeout)
        return self.returncode

    def kill(self):
        self.kills += 1
        self.finish(137)


class Env(BaseEnvironment):
    def __init__(self, script=None, exit_hook=True):
        super().__init__(cwd="/", timeout=60)
        self._snapshot_ready = True
        self.script = script or (lambda handle: None)
        self.exit_hook = exit_hook
        self.handles = []

    def _run_bash(self, cmd_string, *, login=False, timeout=120, stdin_data=None):
        handle = Handle(self.exit_hook)
        self.handles.append(handle)
        self.script(handle)
        return handle

    def cleanup(self):
        pass


_FORTY_WAITING = '''
import threading
import time

from tests.tools.test_handle_exit_fd_wait import Env

env = Env()


def run_round(hold):
    handles = []
    env.script = handles.append
    codes = []
    threads = [threading.Thread(target=lambda: codes.append(env.execute("x", timeout=60)["returncode"]))
               for _ in range(40)]
    for thread in threads:
        thread.start()
    while len(handles) < 40:
        time.sleep(0.01)
    time.sleep(0.5)
    cpu0, wall0 = time.process_time(), time.monotonic()
    time.sleep(hold)
    cpu1, wall1 = time.process_time(), time.monotonic()
    for handle in handles:
        handle.finish(0)
    for thread in threads:
        thread.join()
    return codes.count(0), (cpu1 - cpu0) / (wall1 - wall0)


run_round(0.5)
started = []
original = threading.Thread.start


def start(thread):
    started.append(thread.name)
    return original(thread)


threading.Thread.start = start
ok, cores = run_round(6.0)
threading.Thread.start = original
print(ok, cores, len(started) - 40)
'''


def _forty():
    done = subprocess.run([sys.executable, "-c", _FORTY_WAITING], cwd=_ROOT, capture_output=True, text=True,
                          timeout=90, check=False)
    assert done.returncode == 0, done.stderr[-2000:]
    ok, cores, starts = done.stdout.split()
    return int(ok), float(cores), int(starts)


def test_forty_waiting_device_commands_cost_almost_no_cpu_and_start_no_threads():
    ok, cores, starts = _forty()
    assert ok == 40
    assert cores < 0.006, cores
    assert starts <= 2, starts


def test_a_waiting_device_command_starts_no_drain_thread():
    names = []
    original = threading.Thread.start

    def start(thread):
        names.append(thread.name)
        return original(thread)

    env = Env(lambda handle: threading.Timer(0.3, lambda: (handle.feed("done\n"), handle.finish(0))).start())
    env.execute("x")
    threading.Thread.start = start
    try:
        result = env.execute("x")
    finally:
        threading.Thread.start = original
    assert result["output"] == "done\n" and result["returncode"] == 0
    assert "terminal-drain" not in names
    assert [n for n in names if n.startswith("deadline")] == [], names


@pytest.mark.parametrize("exit_hook", [True, False])
def test_output_and_exit_code_parity(exit_hook):
    def script(handle):
        def run():
            handle.feed("h\xc3".encode("latin-1"))
            time.sleep(0.05)
            handle.feed(b"\xa9llo\n")
            handle.feed("".join(f"{i}\n" for i in range(20000)))
            handle.feed("tail")
            handle.finish(3)
        threading.Thread(target=run, daemon=True).start()

    result = Env(script, exit_hook).execute("x")
    assert result["returncode"] == 3
    assert result["output"] == "héllo\n" + "".join(f"{i}\n" for i in range(20000)) + "tail"


def test_already_finished_handle_returns_at_once():
    def script(handle):
        handle.feed("early\n")
        handle.finish(5)

    start = time.monotonic()
    result = Env(script).execute("x")
    assert time.monotonic() - start < 1.0
    assert (result["output"], result["returncode"]) == ("early\n", 5)


@pytest.mark.parametrize("exit_hook", [True, False])
def test_timeout_kills_and_reports_like_before(exit_hook):
    env = Env(lambda handle: handle.feed("partial\n"), exit_hook)
    start = time.monotonic()
    result = env.execute("x", timeout=1)
    assert 0.9 < time.monotonic() - start < 3.5
    assert env.handles[-1].kills >= 1
    assert result["returncode"] == 124 and result.get("hermes_timed_out") is True
    assert result["output"] == "partial\n\n[Command timed out after 1s]"


def test_interrupt_kills_a_quiet_device_command_promptly():
    env = Env(lambda handle: handle.feed("started\n"))
    results = []
    caller = threading.Thread(target=lambda: results.append(env.execute("x")))
    caller.start()
    while not env.handles:
        time.sleep(0.01)
    time.sleep(0.3)
    start = time.monotonic()
    interrupt.set_interrupt(True, caller.ident)
    try:
        caller.join(5)
    finally:
        interrupt.set_interrupt(False, caller.ident)
    assert time.monotonic() - start < 0.5
    assert env.handles[-1].kills >= 1
    assert results[0]["returncode"] == 130
    assert results[0]["output"] == "started\n\n[Command interrupted]"


def test_exit_fds_are_closed_after_each_wait():
    env = Env(lambda handle: threading.Timer(0.05, lambda: handle.finish(0)).start())
    env.execute("x")
    before = len(os.listdir("/proc/self/fd")) if os.path.isdir("/proc/self/fd") else 0
    for _ in range(20):
        env.execute("x")
    after = len(os.listdir("/proc/self/fd")) if os.path.isdir("/proc/self/fd") else 0
    assert after - before <= 2