"""SIGUSR2 stack dumps must not crash a gateway whose threads come and go.

On Python 3.14, faulthandler's all-threads dump runs inside the signal handler without the GIL and
calls ``pthread_getname_np`` on every thread state's ``pthread_t``. A thread that exits meanwhile
leaves a dangling handle, and the read segfaults the whole process (Dec 3: ``Fatal Python error:
Segmentation fault`` with ``pthread_getname_np`` under ``_Py_DumpStack``). Each case below starts
a child with one of the gateway's SIGUSR2 hooks and many short-lived threads, signals it many
times, and asserts it lives and the dump names a known thread's frames.
"""

from __future__ import annotations

import os
import signal
import subprocess
import sys
import time
from pathlib import Path

import pytest

REPO_ROOT = Path(__file__).resolve().parents[2]
SIGNALS = 3000

_CHILD = r"""
import sys, threading, time
from types import SimpleNamespace
sys.path.insert(0, sys.argv[3])
mode, target = sys.argv[1], sys.argv[2]
if mode == "stall_watchdog":
    from pathlib import Path
    from gateway import stall_watchdog
    stall_watchdog._register_sigusr2(Path(target))
else:
    from gateway.run_startup import GatewayStartupMixin
    runner = object.__new__(GatewayStartupMixin)
    runner.config = SimpleNamespace(log_dir=target)
    runner._start_install_faulthandler()

def churn():
    while True:
        batch = [threading.Thread(target=int) for _ in range(16)]
        for t in batch:
            t.start()
        for t in batch:
            t.join()

def parked_marker_frame():
    threading.Event().wait()

def parked():
    threading.Event().wait()

# A gateway-sized thread list: the longer each dump walks it, the wider the race with exits.
for _ in range(60):
    threading.Thread(target=parked, daemon=True).start()
for _ in range(8):
    threading.Thread(target=churn, daemon=True).start()
threading.Thread(target=parked_marker_frame, name="parked-marker", daemon=True).start()
print("ready", flush=True)
while True:
    sum(range(2000))
"""


def _hammer(mode: str, target: Path, dump: Path) -> str:
    child = subprocess.Popen(
        [sys.executable, "-c", _CHILD, mode, str(target), str(REPO_ROOT)],
        stdin=subprocess.DEVNULL, stdout=subprocess.PIPE, stderr=subprocess.PIPE, text=True,
    )
    try:
        assert child.stdout.readline().strip() == "ready"
        for i in range(SIGNALS):
            try:
                os.kill(child.pid, signal.SIGUSR2)
            except ProcessLookupError:
                break
            if i % 100 == 0:
                time.sleep(0.002)
        deadline = time.monotonic() + 5
        while time.monotonic() < deadline and "parked_marker_frame" not in _read(dump):
            time.sleep(0.05)
        rc = child.poll()
        if rc is not None:
            err = child.stderr.read()
            pytest.fail(f"child died under SIGUSR2 dumps (rc={rc}):\n{err[-3000:]}")
    finally:
        child.kill()
        child.wait()
    return _read(dump)


def _read(path: Path) -> str:
    try:
        return path.read_text(encoding="utf-8", errors="replace")
    except OSError:
        return ""


@pytest.mark.skipif(not hasattr(signal, "SIGUSR2"), reason="POSIX only")
@pytest.mark.parametrize("mode", ["stall_watchdog", "run_startup"])
def test_repeated_sigusr2_dumps_survive_thread_churn(tmp_path, mode):
    dump = tmp_path / ("sigusr2.txt" if mode == "stall_watchdog" else "gateway_faulthandler.log")
    text = _hammer(mode, tmp_path, dump)
    # A dump that walks thread states as they are freed prints these before it segfaults.
    assert "<freed thread state>" not in text
    assert "<invalid frame>" not in text
    assert "parked-marker" in text
    assert "parked_marker_frame" in text
    assert "MainThread" in text
