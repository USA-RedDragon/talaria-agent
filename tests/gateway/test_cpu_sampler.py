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
