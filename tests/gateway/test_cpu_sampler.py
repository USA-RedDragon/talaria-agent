"""``logging.cpu_sampler`` (default on): which code the gateway's threads spend their CPU in, from inside the process.

A daemon thread wakes every ``SAMPLE_S``, reads each thread's CPU clock and charges the CPU a thread used since the
last wake to the stack it is in now (file:line and function only, no locals). Every ``REPORT_S`` it writes the top
stacks by CPU to ``$HERMES_HOME/logs/cpu-profile.txt``. Nothing outside the process attaches to it."""

import threading
import time

from gateway import cpu_sampler


def _burner(stop):
    def hot_function_for_the_sampler():
        x = 0
        while not stop.is_set():
            x += 1
    t = threading.Thread(target=hot_function_for_the_sampler, name="burner-thread", daemon=True)
    t.start()
    return t


def test_cpu_is_charged_to_the_busy_threads_stack():
    stop = threading.Event()
    _burner(stop)
    sampler = cpu_sampler.CpuSampler()
    try:
        for _ in range(6):
            time.sleep(0.05)
            sampler.sample()
    finally:
        stop.set()
    mine = [(stack, seconds) for (thread, stack), seconds in sampler.top(50) if thread == "burner-thread"]
    assert mine, "no CPU was charged to the busy thread"
    stack, seconds = max(mine, key=lambda item: item[1])
    assert "hot_function_for_the_sampler" in stack[0]
    assert seconds > 0.05


def test_idle_threads_are_not_charged():
    ev = threading.Event()
    t = threading.Thread(target=ev.wait, name="idle-thread", daemon=True)
    t.start()
    sampler = cpu_sampler.CpuSampler()
    for _ in range(3):
        time.sleep(0.02)
        sampler.sample()
    ev.set()
    assert all(thread != "idle-thread" for (thread, _stack), _s in sampler.top(50))


def test_thread_names_drop_their_numbers():
    assert cpu_sampler.thread_group("ThreadPoolExecutor-12_0") == "ThreadPoolExecutor"
    assert cpu_sampler.thread_group("hermes-gateway_7") == "hermes-gateway"
    assert cpu_sampler.thread_group("Thread-391 (serve_forever)") == "Thread (serve_forever)"


def test_the_report_is_written(tmp_path):
    stop = threading.Event()
    _burner(stop)
    sampler = cpu_sampler.CpuSampler()
    try:
        for _ in range(3):
            time.sleep(0.05)
            sampler.sample()
    finally:
        stop.set()
    path = tmp_path / "cpu-profile.txt"
    sampler.write_report(path, window_s=0.15)
    text = path.read_text()
    assert "burner-thread" in text and "hot_function_for_the_sampler" in text
    assert "% of a core" in text


def test_a_sample_never_asks_glibc_for_another_threads_clock(monkeypatch):
    """A thread can exit between ``threading.enumerate()`` and ``pthread_getcpuclockid(ident)``; glibc then reads a
    released ``pthread_t`` and the gateway segfaulted (v0.23.5-t44, 2026-12-05). The sampler must not call it."""
    def forbidden(_ident):
        raise AssertionError("pthread_getcpuclockid on another thread's ident")
    monkeypatch.setattr(cpu_sampler.time, "pthread_getcpuclockid", forbidden, raising=False)
    stop = threading.Event()
    _burner(stop)
    sampler = cpu_sampler.CpuSampler()
    try:
        for _ in range(3):
            time.sleep(0.02)
            sampler.sample()
    finally:
        stop.set()
    assert any(thread == "burner-thread" for (thread, _stack), _s in sampler.top(50))


def test_a_thread_that_is_gone_has_no_clock():
    t = threading.Thread(target=lambda: None)
    t.start()
    t.join()
    assert cpu_sampler._thread_clock(t.native_id) is None
    assert cpu_sampler._thread_clock(None) is None


_CHURN = r"""
import sys, threading, time
from gateway import cpu_sampler
threading.stack_size(64 * 1024 * 1024)  # over glibc's stack cache: released stacks are unmapped at once
def churn():
    while True:
        ts = [threading.Thread(target=lambda: None, name="approval-review", daemon=True) for _ in range(8)]
        for t in ts: t.start()
        for t in ts: t.join()
for _ in range(4):
    threading.Thread(target=churn, daemon=True).start()
threading.stack_size(0)
sampler = cpu_sampler.CpuSampler()
deadline = time.monotonic() + float(sys.argv[1])
while time.monotonic() < deadline:
    sampler.sample()
print("ok")
"""


def test_sampling_threads_that_come_and_go_does_not_crash():
    import subprocess
    import sys
    from pathlib import Path
    root = Path(cpu_sampler.__file__).resolve().parent.parent
    proc = subprocess.run([sys.executable, "-X", "faulthandler", "-c", _CHURN, "4"], cwd=root,
                          capture_output=True, text=True, timeout=60, check=False)
    assert proc.returncode == 0 and "ok" in proc.stdout, (proc.returncode, proc.stderr[-2000:])
