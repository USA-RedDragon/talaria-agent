"""A job's process tree work is read from /proc, locally and through an environment's execute.

``sleep``, ``tail -f /dev/null`` and an idle shell loop use essentially no CPU; a busy process and the
children it spawns do. No command text is looked at.
"""

from __future__ import annotations

import subprocess
import sys
import time
from types import SimpleNamespace

import pytest

from tools import process_tree_work as ptw

pytestmark = pytest.mark.skipif(sys.platform != "linux", reason="reads /proc")

BUSY = "import time\nt = time.time()\nwhile time.time() - t < 30: pass"


@pytest.fixture
def spawn():
    procs = []

    def start(argv):
        proc = subprocess.Popen(argv, start_new_session=True, stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL)
        procs.append(proc)
        return proc
    yield start
    for proc in procs:
        proc.kill()
        proc.wait()


class _Env:
    """An environment whose execute runs the command on this host, as a device's would on its own."""

    def __init__(self):
        self.calls = []

    def execute(self, command, cwd="", timeout=None, **_):
        self.calls.append(command)
        done = subprocess.run(["sh", "-c", command], capture_output=True, text=True, timeout=30, check=False)
        return {"output": done.stdout, "returncode": done.returncode}


def _two_reads(session, gap=1.2):
    first = ptw.tree_work(session)
    time.sleep(gap)
    return first, ptw.tree_work(session)


def _session(proc, env=None):
    return SimpleNamespace(pid=proc.pid, exited=False, env_ref=env)


@pytest.mark.parametrize("use_env", [False, True])
def test_idle_jobs_did_no_work_and_a_busy_one_did(spawn, use_env):
    env = _Env() if use_env else None
    idle = spawn(["sleep", "60"])
    tail = spawn(["tail", "-f", "/dev/null"])
    shell = spawn(["sh", "-c", "while true; do sleep 1; done"])
    busy = spawn([sys.executable, "-c", BUSY])
    for proc in (idle, tail, shell):
        before, after = _two_reads(_session(proc, env), gap=0.3)
        assert before is not None and after is not None
        assert not ptw.moved(before, after), (proc.args, before, after)
    before, after = _two_reads(_session(busy, env))
    assert ptw.moved(before, after), (before, after)
    assert not env or env.calls


def test_a_busy_grandchild_counts_for_the_job(spawn):
    shell = spawn(["sh", "-c", f"{sys.executable} -c '{BUSY}'; true"])
    before, after = _two_reads(_session(shell))
    assert ptw.moved(before, after), (before, after)


def test_bytes_written_count_as_work(spawn):
    before, after = (0, 10), (5, 10 + ptw.WRITE_FLOOR_BYTES + 1)
    assert ptw.moved(before, after)
    assert not ptw.moved(before, (50, 10 + 4096))


def test_unreadable_is_unknown_not_work():
    assert ptw.moved(None, (1000, 0)) is False
    assert ptw.tree_work(SimpleNamespace(pid=None, exited=False, env_ref=None)) is None
    assert ptw.tree_work(SimpleNamespace(pid=2 ** 22 + 7, exited=False, env_ref=None)) is None

    class Dead:
        def execute(self, *a, **k):
            raise ConnectionError("device reconnecting")
    assert ptw.tree_work(SimpleNamespace(pid=1, exited=False, env_ref=Dead())) is None
