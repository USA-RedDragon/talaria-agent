"""The restart-when-idle check runs on the event loop: it never waits on the registry lock."""

import threading
import time
from types import SimpleNamespace

from gateway import restart_when_idle
from tools.process_registry import ProcessRegistry, ProcessSession

BUDGET_S = 0.05


def test_process_units_read_without_the_registry_lock(monkeypatch):
    import tools.process_registry as pr_module

    registry = ProcessRegistry()
    session = ProcessSession(id="proc_watched0001", command="sleep 9", task_id="t", started_at=time.time())
    registry._running[session.id] = session
    monkeypatch.setattr(pr_module, "process_registry", registry)
    runner = SimpleNamespace(_live_process_watchers={session.id})

    held, release = threading.Event(), threading.Event()

    def hold():
        with registry._lock:
            held.set()
            release.wait(5)

    holder = threading.Thread(target=hold, daemon=True)
    holder.start()
    assert held.wait(5)
    try:
        t0 = time.monotonic()
        units = restart_when_idle.process_units(runner, time.time())
        took = time.monotonic() - t0
    finally:
        release.set()
        holder.join(5)
    assert took < BUDGET_S, f"process_units waited {took:.3f}s on the registry lock"
    assert units and units[0]["process_id"] == session.id and units[0]["command"] == "sleep 9"
