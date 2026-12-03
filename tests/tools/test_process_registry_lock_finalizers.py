"""The process registry lock is never held across code that can block.

The gateway's event loop reads the registry (process watchers, delegate waits). A thread that
holds ``_lock`` while a garbage-collected environment's finalizer does a network round trip to
a device froze the loop for up to a minute: the round trip needed that same loop. These tests
drop a blocking finalizer at the points where that happened and time a concurrent reader.
"""

import gc
import threading
import time

from agent.gc_cleanup import wait_for_gc_cleanups
from tools.environments.base import BaseEnvironment
from tools.process_registry import FINISHED_TTL_SECONDS, ProcessRegistry, ProcessSession

BLOCK_S = 5.0
READER_BUDGET_S = 0.05
GC_BUDGET_S = 1.0  # a full collection is slow on a loaded host; the cleanup blocks for BLOCK_S


class _SlowCleanupEnv(BaseEnvironment):
    """An environment whose cleanup blocks like a round trip to an unreachable device."""

    def __init__(self, entered: threading.Event, release: threading.Event):
        super().__init__(cwd="/", timeout=10)
        self.entered, self.release = entered, release
        self.cleanup_threads: list[str] = []

    def _run_bash(self, cmd_string, *, login=False, timeout=120, stdin_data=None):
        raise NotImplementedError

    def cleanup(self):
        self.cleanup_threads.append(threading.current_thread().name)
        self.entered.set()
        self.release.wait(BLOCK_S)


class _SlowFinalizer:
    """Any object whose ``__del__`` blocks (not an environment)."""

    def __init__(self, entered: threading.Event, release: threading.Event):
        self.entered, self.release = entered, release

    def __del__(self):
        self.entered.set()
        self.release.wait(BLOCK_S)


def _session(sid: str, started_at: float) -> ProcessSession:
    return ProcessSession(id=sid, command="cmd", task_id="task", started_at=started_at)


def _expired_finished(registry: ProcessRegistry, payload) -> None:
    old = _session("proc_expired0001", time.time() - FINISHED_TTL_SECONDS - 60)
    old.exited = True
    old.payload = payload  # the only reference: pruning the session drops it
    registry._finished[old.id] = old


def _time_get_while_tracking(registry: ProcessRegistry, entered: threading.Event) -> float:
    """Start a session on a thread (pruning the expired one) and time ``get`` once a finalizer runs."""
    live = _session("proc_live000001", time.time())
    registry._running[live.id] = live
    starter = threading.Thread(
        target=registry._track_started,
        args=(_session("proc_new0000001", time.time()), lambda _s: None, "test-reader"), daemon=True)
    starter.start()
    assert entered.wait(BLOCK_S), "the pruned session's finalizer never ran"
    took: list[float] = []

    def read():
        t0 = time.monotonic()
        registry.get(live.id)
        took.append(time.monotonic() - t0)

    reader = threading.Thread(target=read, daemon=True)
    reader.start()
    reader.join(BLOCK_S + 1)
    starter.join(BLOCK_S + 1)
    return took[0] if took else float("inf")


def _quiet_registry(monkeypatch) -> ProcessRegistry:
    registry = ProcessRegistry()
    monkeypatch.setattr(registry, "_write_checkpoint", lambda *a, **k: None)
    monkeypatch.setattr(registry, "_ensure_stall_thread", lambda: None)
    return registry


def test_environment_dropped_while_tracking_does_not_block_registry_readers(monkeypatch):
    registry = _quiet_registry(monkeypatch)
    entered, release = threading.Event(), threading.Event()
    _expired_finished(registry, _SlowCleanupEnv(entered, release))
    try:
        took = _time_get_while_tracking(registry, entered)
    finally:
        release.set()
    assert took < READER_BUDGET_S, f"registry.get waited {took:.3f}s behind an environment finalizer"
    assert wait_for_gc_cleanups(timeout=BLOCK_S)


def test_any_finalizer_of_a_pruned_session_runs_outside_the_lock(monkeypatch):
    registry = _quiet_registry(monkeypatch)
    entered, release = threading.Event(), threading.Event()
    _expired_finished(registry, _SlowFinalizer(entered, release))
    try:
        took = _time_get_while_tracking(registry, entered)
    finally:
        release.set()
    assert took < READER_BUDGET_S, f"registry.get waited {took:.3f}s behind a pruned session's finalizer"
    assert "proc_expired0001" not in registry._finished


def test_environment_finalizer_hands_cleanup_to_a_worker():
    """Garbage collection of an environment, even of a reference cycle, never runs its cleanup inline."""
    entered, release = threading.Event(), threading.Event()
    env = _SlowCleanupEnv(entered, release)
    env.cycle = env  # only the cyclic collector frees it, on whatever thread allocates next
    threads = env.cleanup_threads
    del env
    try:
        t0 = time.monotonic()
        gc.collect()
        took = time.monotonic() - t0
        assert took < GC_BUDGET_S, f"gc.collect() ran a blocking cleanup inline ({took:.3f}s)"
        assert entered.wait(BLOCK_S), "the dropped environment was never cleaned up"
        assert threads and threads[0] != threading.current_thread().name
    finally:
        release.set()
    assert wait_for_gc_cleanups(timeout=BLOCK_S)
