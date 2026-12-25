"""While a takeover resumes carried work, every resumed run writes the ledger, and each write moved the store
generation the stored picker page is cached under: the hub's reconnect listings then judged the whole page again
in the same seconds the resumed runs held the GIL and the writer (2.0-2.8 s ``session.list`` in the t178 roll).
While the resume gates are busy the picker is answered from its last page for a few seconds instead."""
import threading
import time

import pytest
from tests.gateway.test_session_list_scale import busy

from gateway import resume_admission
from gateway import session_listing as L


@pytest.fixture(autouse=True)
def _fresh():
    resume_admission.reset()
    yield
    resume_admission.reset()


def _write_one(authority, sid):
    from persistence.authority.subagents import SubagentState, SubagentWrite
    authority.persistence.coordination.put_subagent(subagent_id=sid, write=SubagentWrite(
        state=SubagentState.RUNNING, pinned=False, stop_cause=None, owner_pid=1, owner_started_at=None, document={},
        expires_at=None), expected=None)


def _churn(authority, stop, wrote):
    from persistence.authority.subagents import SubagentState, SubagentWrite
    ledger = authority.persistence.coordination
    i = 0
    while not stop.is_set():
        write = SubagentWrite(state=SubagentState.RUNNING, pinned=True, stop_cause=None, owner_pid=1,
                              owner_started_at=None, document={"n": i}, expires_at=None)
        sid = f"sa-churn-{i % 60}"
        ledger.put_subagent(subagent_id=sid, write=write, expected=ledger.get_subagent(subagent_id=sid))
        wrote.append(i)
        i += 1


def test_picker_pages_during_a_resume_burst_come_from_the_last_page(busy, monkeypatch):
    authority, peer, _ids = busy
    first = L.stored_picker_sessions(authority, peer, limit=100, picker=True)
    pages = []
    real = L._stored_page
    monkeypatch.setattr(L, "_stored_page", lambda *a, **k: pages.append(1) or real(*a, **k))
    slot = resume_admission.delegations.acquire()
    stop, wrote, took = threading.Event(), [], []
    churn = threading.Thread(target=_churn, args=(authority, stop, wrote))
    churn.start()
    try:
        while len(wrote) < 5:
            time.sleep(0.005)
        for _ in range(10):
            started = time.perf_counter()
            got = L.stored_picker_sessions(authority, peer, limit=100, picker=True)
            took.append(time.perf_counter() - started)
            assert got["sessions"] == first["sessions"]
    finally:
        stop.set()
        churn.join(10)
        slot.release()
    print(f"resume burst: listings={len(took)} pages_built={len(pages)} max_ms={max(took) * 1000:.1f} "
          f"ledger_writes={len(wrote)}")
    assert pages == []
    assert max(took) < 0.05

    after = L.stored_picker_sessions(authority, peer, limit=100, picker=True)
    assert pages == [1] and after["sessions"] == first["sessions"]


def test_a_held_page_older_than_its_limit_is_read_again(busy, monkeypatch):
    authority, peer, _ids = busy
    L.stored_picker_sessions(authority, peer, limit=100, picker=True)
    monkeypatch.setattr(L, "RESUME_STALE_S", 0.0)
    _write_one(authority, "sa-x")
    pages = []
    real = L._stored_page
    monkeypatch.setattr(L, "_stored_page", lambda *a, **k: pages.append(1) or real(*a, **k))
    slot = resume_admission.delegations.acquire()
    try:
        L.stored_picker_sessions(authority, peer, limit=100, picker=True)
    finally:
        slot.release()
    assert pages == [1]


def test_without_a_resume_a_moved_generation_reads_again(busy, monkeypatch):
    authority, peer, _ids = busy
    L.stored_picker_sessions(authority, peer, limit=100, picker=True)
    _write_one(authority, "sa-y")
    pages = []
    real = L._stored_page
    monkeypatch.setattr(L, "_stored_page", lambda *a, **k: pages.append(1) or real(*a, **k))
    L.stored_picker_sessions(authority, peer, limit=100, picker=True)
    assert pages == [1]
