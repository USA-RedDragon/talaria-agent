"""A takeover's adopted units wait for admission (and for their rebuilds) before they run: that wait is not a stall.

On the t184 roll twenty units waited behind the resume gate and the carrier while their stall clock, started at
adoption, ran out: the stall monitor finalized five of them as interrupted before they ever ran. The clock now
starts when a unit runs on the new gateway; a unit that runs and makes no progress still stalls as before.
"""
import threading
import time

import pytest

from gateway import resume_admission
from tests.gateway.test_restart_resume_admission import _handed_off_units
from tests.tools.test_delegation_restart_handoff import _entry
from tests.waiting import wait_until
from tools import async_delegation as ad

ADOPTED = 20


@pytest.fixture(autouse=True)
def _fresh(monkeypatch):
    resume_admission.reset()
    ad._reset_for_tests()
    monkeypatch.setattr(ad, "_ensure_stale_monitor", lambda: None)
    yield
    with ad._executor_lock:
        pool = ad._executor
    if pool is not None:
        pool.shutdown(wait=True)
    ad._reset_for_tests()
    resume_admission.reset()


def _sweep(at: float):
    with ad._records_lock:
        return ad._sweep_stale_locked(at)


def _fill_gate():
    gate = resume_admission.ResumeGate(resume_admission.DELEGATIONS_AT_ONCE, hold_s=10_000.0)
    resume_admission.delegations = gate
    return [gate.acquire() for _ in range(gate.limit)]


def _adopt(release: threading.Event, ran: list):
    def make_runner(unit):
        def run():
            ran.append(unit["delegation_id"])
            release.wait(30)
            return {"results": [_entry(0, "completed", "resumed")]}
        return run, (lambda: release.set()), (lambda: ((0, None), False)), None

    assert ad.adopt_handed_off_delegations(make_runner) == ADOPTED


def _stuck_running(release: threading.Event) -> str:
    started = threading.Event()

    def runner():
        started.set()
        release.wait(30)
        return {"status": "completed", "summary": "late"}

    handle = ad.dispatch_async_delegation(
        goal="stuck", context=None, toolsets=None, role="leaf", model="m", session_key="", runner=runner,
        interrupt_fn=release.set, max_async_children=1, progress_fn=lambda: ((0, None), False))
    assert handle["status"] == "dispatched"
    assert started.wait(10)
    return handle["delegation_id"]


def test_adopted_units_waiting_for_admission_never_stall_but_a_stuck_running_unit_does():
    _handed_off_units(ADOPTED)
    slots = _fill_gate()
    release, ran = threading.Event(), []
    try:
        stuck = _stuck_running(release)
        _adopt(release, ran)
        wait_until(lambda: resume_admission.delegations.busy(), timeout=10, what="units queued at the gate")
        t0 = time.time()
        assert _sweep(t0)[0] == []
        stalled, expired, monitorable = _sweep(t0 + 600)
        assert monitorable
        assert [s[0] for s in stalled] == [stuck]
        assert ran == []
        stalled, expired, _ = _sweep(t0 + 600 + ad._STALL_GRACE_SECONDS)
        assert expired == [stuck]
        waiting = [d for d, r in ad._records.items() if d != stuck]
        assert len(waiting) == ADOPTED
        assert all(ad._records[d]["status"] == "running" for d in waiting)

        for slot in slots:
            slot.release()
        wait_until(lambda: len(ran) >= resume_admission.DELEGATIONS_AT_ONCE, timeout=10, what="admitted units run")
        admitted = set(ran)
        t1 = time.time()
        assert _sweep(t1)[0] == []
        stalled, _, _ = _sweep(t1 + ad._STALE_IDLE_SECONDS - 5)
        assert stalled == []
        stalled, _, _ = _sweep(t1 + ad._STALE_IDLE_SECONDS + 5)
        assert {s[0] for s in stalled} == admitted
        assert all(ad._records[d]["status"] == "running" for d in waiting if d not in admitted)
    finally:
        release.set()
        for slot in slots:
            slot.release()
        wait_until(lambda: len(ran) == ADOPTED, timeout=30, what="every adopted unit ran")
        wait_until(lambda: all(r.get("status") not in ad._ACTIVE_STATES for r in list(ad._records.values())),
                   timeout=30, what="every unit finished")


def test_a_running_adopted_unit_that_progresses_is_left_alone():
    _handed_off_units(1)
    release, ticks = threading.Event(), {"n": 0}

    def make_runner(unit):
        def progress():
            return (ticks["n"], None), False
        return (lambda: (release.wait(30), {"results": [_entry(0, "completed")]})[1]), release.set, progress, None

    try:
        assert ad.adopt_handed_off_delegations(make_runner) == 1
        wait_until(lambda: all(r.get("_started") for r in ad._records.values()), timeout=10, what="unit started")
        t0 = time.time()
        for step in range(1, 5):
            ticks["n"] += 1
            stalled, _, _ = _sweep(t0 + step * (ad._STALE_IDLE_SECONDS - 1))
            assert stalled == []
        stalled, _, _ = _sweep(t0 + 4 * (ad._STALE_IDLE_SECONDS - 1) + ad._STALE_IDLE_SECONDS + 1)
        assert len(stalled) == 1
    finally:
        release.set()


def test_waiting_for_the_rebuild_slot_holds_the_stall_clock(monkeypatch):
    from tools import delegate_tool_handoff as handoff
    record = {"_progress_ts": 1.0}
    hold = ad.StallHold(record)
    busy = threading.BoundedSemaphore(1)
    busy.acquire()
    monkeypatch.setattr(handoff, "resume_build_slot", lambda: busy)
    inside = threading.Event()

    def rebuild():
        with handoff._build_slot(hold):
            inside.set()

    worker = threading.Thread(target=rebuild, daemon=True)
    worker.start()
    wait_until(hold.held, timeout=10, what="waiting for the rebuild slot")
    assert not inside.is_set()
    busy.release()
    worker.join(10)
    assert inside.is_set() and not hold.held()
    assert record["_progress_ts"] > 1.0
