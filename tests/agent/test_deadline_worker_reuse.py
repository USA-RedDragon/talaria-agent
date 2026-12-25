"""run_bounded_sync reuses idle workers instead of starting a thread per call."""

import contextvars
import threading
import time

import pytest

from agent import deadline
from agent.deadline import run_bounded_sync


@pytest.fixture()
def counted_starts(monkeypatch):
    started = []
    original = threading.Thread.start

    def start(thread):
        started.append(thread.name)
        return original(thread)

    monkeypatch.setattr(threading.Thread, "start", start)
    return started


def test_sequential_calls_start_at_most_a_few_threads(counted_starts):
    for i in range(200):
        assert run_bounded_sync(lambda i=i: i * 2, 5, label="probe").value == i * 2
    assert len(counted_starts) <= 2, counted_starts[:5]


def test_concurrent_calls_reuse_workers_once_they_are_idle(counted_starts):
    gate = threading.Barrier(5)

    def caller():
        gate.wait()
        for _ in range(40):
            run_bounded_sync(lambda: time.sleep(0.001), 5, label="probe")

    callers = [threading.Thread(target=caller) for _ in range(5)]
    for t in callers:
        t.start()
    for t in callers:
        t.join()
    workers = [n for n in counted_starts if n.startswith("deadline")]
    assert len(workers) <= 10, len(workers)


def test_an_abandoned_worker_is_not_reused_and_later_calls_still_run():
    release = threading.Event()
    result = run_bounded_sync(lambda: release.wait(10), 0.2, label="wedged")
    assert result.timed_out
    for _ in range(5):
        assert run_bounded_sync(lambda: "ok", 2, label="after").value == "ok"
    release.set()


def test_exceptions_context_and_thread_names_survive_reuse():
    var = contextvars.ContextVar("v", default="unset")
    names = []
    for value in ("a", "b"):
        var.set(value)
        assert run_bounded_sync(var.get, 2, label="ctx").value == value
        names.append(run_bounded_sync(lambda: threading.current_thread().name, 2, label=f"n{value}").value)
    assert names == ["deadline-na", "deadline-nb"]
    with pytest.raises(KeyError):
        run_bounded_sync(lambda: {}["x"], 2, label="raises")
    assert var.get() == "b"


def test_nested_calls_never_wait_for_a_free_worker():
    def inner():
        return run_bounded_sync(lambda: run_bounded_sync(lambda: 7, 2, label="leaf").value, 2, label="mid").value

    assert run_bounded_sync(inner, 5, label="outer").value == 7


def test_idle_workers_are_capped(monkeypatch):
    monkeypatch.setattr(deadline, "_IDLE_WORKER_SECONDS", 0.2)
    gate = threading.Barrier(20)

    def hold():
        gate.wait(5)
        return True

    callers = [threading.Thread(target=run_bounded_sync, args=(hold, 5)) for _ in range(20)]
    for t in callers:
        t.start()
    for t in callers:
        t.join()
    time.sleep(0.6)
    alive = [t for t in threading.enumerate() if t.name.startswith("deadline")]
    assert len(alive) <= deadline._MAX_IDLE_WORKERS
