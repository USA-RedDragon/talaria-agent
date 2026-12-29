"""``logging.cpu_sampler`` (default on): which code the gateway's threads spend their CPU in, from inside the process.

A daemon thread wakes every ``SAMPLE_S``, reads each thread's CPU clock and charges the CPU a thread used since the
last wake to the stack it is in now (file:line and function only, no locals). Every ``REPORT_S`` it writes the top
stacks by CPU to ``$HERMES_HOME/logs/cpu-profile.txt``. Nothing outside the process attaches to it."""

import threading
import time

import pytest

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
    assert any("hot_function_for_the_sampler" in frame for frame in stack)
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


def test_linux_sampler_uses_native_tid_without_opening_per_thread_files(monkeypatch):
    import sys

    import pytest

    if sys.platform != "linux":
        pytest.skip("Linux kernel thread clocks")

    def forbidden(*args):
        pytest.fail("per-thread file opened")

    monkeypatch.setattr(cpu_sampler, "open", forbidden, raising=False)
    before = time.thread_time()
    assert before <= cpu_sampler._thread_clock(threading.get_native_id()) <= time.thread_time()


def test_a_thread_that_is_gone_has_no_clock(tmp_path, monkeypatch):
    """``Thread.join`` returns before the kernel retires the task, so a just-joined thread can still have a
    ``/proc`` entry (flaky under load). Gone means no entry: model it with a task directory that lacks the id."""
    t = threading.Thread(target=lambda: None)
    t.start()
    t.join()
    monkeypatch.setattr(cpu_sampler, "_TASKS", str(tmp_path))
    assert cpu_sampler._schedstat_clock(t.native_id) is None
    assert cpu_sampler._thread_clock(None) is None


def test_a_thread_in_the_task_directory_has_a_clock(tmp_path, monkeypatch):
    (tmp_path / "77").mkdir()
    (tmp_path / "77" / "schedstat").write_text("2500000000 3 4\n")
    monkeypatch.setattr(cpu_sampler, "_TASKS", str(tmp_path))
    assert cpu_sampler._schedstat_clock(77) == 2.5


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


def test_a_slow_requests_burst_names_the_threads_that_used_the_cpu_meanwhile(tmp_path):
    """A slow resume's worker waits for the GIL other threads hold; its slow line alone cannot say which. The
    sampler keeps its recent charges with their times and writes the busy threads of a slow request's window."""
    stop = threading.Event()
    _burner(stop)
    sampler = cpu_sampler.CpuSampler()
    started = time.monotonic()
    try:
        for _ in range(4):
            time.sleep(0.05)
            sampler.sample()
    finally:
        stop.set()
    ended = time.monotonic()
    groups, stacks = sampler.burst(started, ended)
    assert groups["burner-thread"] > 0.05
    assert any(group == "burner-thread" and any("hot_function_for_the_sampler" in frame for frame in stack)
               for group, stack in stacks)
    assert not sampler.burst(ended + 60, ended + 61)[0], "charges outside the window are not counted"
    summary = sampler.write_burst(tmp_path, "session.resume", ended - started, started, ended)
    assert summary.startswith("cpu during slow rpc session.resume") and "burner-thread=" in summary
    written = list(tmp_path.glob("cpu-burst-*.txt"))
    assert len(written) == 1 and "hot_function_for_the_sampler" in written[0].read_text()


def test_a_slow_request_is_handed_to_the_sampler_thread_not_written_on_the_loop(monkeypatch):
    from gateway import rpc_latency
    noted = []
    monkeypatch.setattr(cpu_sampler, "note_slow_request", lambda method, seconds: noted.append((method, seconds)))
    rpc_latency.reset()
    rpc_latency.record("session.resume", 1.5)
    rpc_latency.record("session.list", 0.1)
    assert noted == [("session.resume", 1.5)]


def test_sampling_threads_that_come_and_go_does_not_crash():
    import subprocess
    import sys
    from pathlib import Path
    root = Path(cpu_sampler.__file__).resolve().parent.parent
    proc = subprocess.run([sys.executable, "-X", "faulthandler", "-c", _CHURN, "4"], cwd=root,
                          capture_output=True, text=True, timeout=60, check=False)
    assert proc.returncode == 0 and "ok" in proc.stdout, (proc.returncode, proc.stderr[-2000:])

def _burst_then_park(burn_s, parked):
    def park_after_the_hot_part():
        parked.wait()

    def hot_part_of_a_resume():
        end = time.thread_time() + burn_s
        while time.thread_time() < end:
            pass
        park_after_the_hot_part()
    t = threading.Thread(target=hot_part_of_a_resume, name="async-delegate_3", daemon=True)
    t.start()
    return t


def test_a_burst_keeps_the_charges_of_a_sample_that_came_late(tmp_path):
    """Under the load a burst reports, the sampler's own wake comes late: the charge for the slow request's window
    lands after ``until + SAMPLE_S`` and was dropped, so production bursts read ``total=0.00s``."""
    parked = threading.Event()
    sampler = cpu_sampler.CpuSampler()
    sampler.sample()
    since = time.monotonic()
    thread = _burst_then_park(0.2, parked)
    try:
        wait = since + 0.3
        while time.monotonic() < wait:
            time.sleep(0.01)
        until = time.monotonic()
        time.sleep(cpu_sampler.SAMPLE_S + 0.3)
        sampler.sample()
        summary = sampler.write_burst(tmp_path, "session.list", until - since, since, until)
    finally:
        parked.set()
        thread.join(5)
    assert "async-delegate=" in summary, summary
    assert "[async-delegate]" in next(tmp_path.glob("cpu-burst-*.txt")).read_text()


@pytest.mark.parametrize('thread_name,group', [
    ('compaction-digest_42-private', 'digest.unscoped'),
    ('private-thread', 'other.unscoped.test_sample_unscoped_worker_before_first_phase_without_double_charging.work'),
])
def test_sample_unscoped_worker_before_first_phase_without_double_charging(thread_name, group):
    from agent import phase_cpu

    ready = threading.Event()
    enter = threading.Event()
    inside = threading.Event()
    leave = threading.Event()
    spent = []

    def burn():
        end = time.thread_time_ns() + 10_000_000
        while time.thread_time_ns() < end:
            pass

    def work():
        burn()
        ready.set()
        enter.wait(5)
        with phase_cpu.phase("test.worker.late"):
            burn()
            inside.set()
            leave.wait(5)
        spent.append(time.thread_time_ns())

    def cpu():
        return phase_cpu.snapshot().get(f"gateway.worker.{group}", {}).get("cpu_ns", 0)

    sampler = cpu_sampler.CpuSampler()
    before = cpu()
    late = phase_cpu.snapshot().get("test.worker.late", {}).get("cpu_ns", 0)
    thread = threading.Thread(target=work, name=thread_name)
    thread.start()
    try:
        assert ready.wait(5)
        sampler.sample()
        first = cpu()
        assert first - before >= 8_000_000
        enter.set()
        assert inside.wait(5)
        sampler.sample()
        assert cpu() - first < 3_000_000
    finally:
        enter.set()
        leave.set()
        thread.join(5)
    sampler.sample()
    elapsed = cpu() - before - late + phase_cpu.snapshot()["test.worker.late"]["cpu_ns"]
    assert abs(elapsed - spent[0]) < 3_000_000

def test_sample_does_not_pin_completed_worker_frames_until_collection():
    import gc
    import weakref

    class Payload:
        pass

    sampler = cpu_sampler.CpuSampler()
    refs = []
    ready = threading.Event()
    release = threading.Event()

    def worker():
        payload = Payload()
        refs.append(weakref.ref(payload))
        ready.set()
        release.wait(5)

    enabled = gc.isenabled()
    gc.disable()
    try:
        for _ in range(8):
            ready.clear()
            release.clear()
            thread = threading.Thread(target=worker)
            thread.start()
            try:
                assert ready.wait(5)
                ident = thread.ident
                sampler._charge({ident: 0.01}, {ident: ("busy", thread.native_id)})
            finally:
                release.set()
                thread.join(5)
            assert not thread.is_alive()
        assert len(sampler.recent) == len(refs)
        assert sum(ref() is not None for ref in refs) == 0
    finally:
        if enabled:
            gc.enable()
