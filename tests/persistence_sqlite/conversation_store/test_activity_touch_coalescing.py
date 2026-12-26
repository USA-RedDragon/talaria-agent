"""Activity touches never wait on the writer mutex: they coalesce in memory and the writer flushes them.

Production had ~60 live subagents each stamping ``touch_session_activity`` from executor threads; every
stamp took the writer mutex, so a long transcript write stalled them all. The cases pin the contract:

* a touch returns promptly while another thread holds the writer mutex, and many touches per session
  inside one flush window cost a bounded number of write transactions;
* the persisted stamp is the latest touch (monotonic max, with that touch's description/provenance);
* pending stamps land after the mutex frees, on close, and are visible to exact reads before they land;
* clearing labels after a turn also clears a pending stamp the turn already covered.
"""

import sqlite3
import threading
import time

import pytest

from persistence.sqlite._holder import StoreHolder
from persistence.sqlite.conversation._store.sessions import (
    clear_session_activity_labels, create_session, get_compact_sessions, get_session, touch_session_activity,
)
from tests.waiting import wait_until

SESSIONS = 1800
ACTIVE = 60


def _stored(path, session_id):
    conn = sqlite3.connect(path)
    try:
        return conn.execute(
            "SELECT last_activity_at, last_activity_description, last_activity_provenance FROM sessions WHERE id = ?",
            (session_id,),
        ).fetchone()
    finally:
        conn.close()


def _stored_many(path, ids):
    conn = sqlite3.connect(path)
    try:
        marks = ",".join("?" * len(ids))
        return dict(conn.execute(f"SELECT id, last_activity_at FROM sessions WHERE id IN ({marks})", ids).fetchall())
    finally:
        conn.close()


@pytest.fixture()
def db(tmp_path, monkeypatch):
    monkeypatch.setattr(StoreHolder, "_ACTIVITY_FLUSH_INTERVAL_S", 0.3, raising=False)
    handle = StoreHolder(tmp_path / "state.db")
    create_session(handle, "owned", "test")
    yield handle
    handle.close()


@pytest.fixture()
def fleet(tmp_path, monkeypatch):
    monkeypatch.setattr(StoreHolder, "_ACTIVITY_FLUSH_INTERVAL_S", 0.3, raising=False)
    handle = StoreHolder(tmp_path / "state.db")
    for n in range(SESSIONS):
        create_session(handle, f"s{n:04d}", "test")
    yield handle
    handle.close()


def _hold_writer_mutex(db):
    held, release = threading.Event(), threading.Event()

    def slow_write(conn):
        held.set()
        release.wait(30)
        conn.execute("UPDATE sessions SET title = title WHERE id = 'owned'")

    holder = threading.Thread(target=lambda: db._execute_write(slow_write), name="slow-transcript-writer")
    holder.start()
    assert held.wait(5), "holder never took the writer mutex"
    return holder, release


def test_touches_never_wait_on_a_held_writer_mutex(fleet):
    create_session(fleet, "owned", "test")
    active = [f"s{n * (SESSIONS // ACTIVE):04d}" for n in range(ACTIVE)]
    latest = {}
    errors, slowest = [], 0.0
    holder, release = _hold_writer_mutex(fleet)
    try:
        for round_ in range(5):
            for i, sid in enumerate(active):
                ts = 1_000_000.0 + round_ * 100 + i
                started = time.monotonic()
                try:
                    touch_session_activity(fleet, sid, ts, description=f"tool {round_}")
                except Exception as exc:
                    errors.append(exc)
                slowest = max(slowest, time.monotonic() - started)
                latest[sid] = ts
    finally:
        release.set()
        holder.join(10)
    print(f"activity-touch cost: {ACTIVE * 5} touches, slowest {slowest * 1000:.1f} ms, errors {len(errors)}")
    assert not errors, f"{len(errors)} touches raised while the writer mutex was held: {errors[0]!r}"
    assert slowest < 0.05, f"a touch waited {slowest:.3f}s on the writer mutex"
    wait_until(lambda: _stored_many(fleet.db_path, active) == latest, timeout=10,
               what="pending touches did not land after the mutex freed")


def test_touches_coalesce_into_bounded_write_transactions(fleet, monkeypatch):
    active = [f"s{n * (SESSIONS // ACTIVE):04d}" for n in range(ACTIVE)]
    transactions = []
    real = fleet._execute_write

    def counted(fn, *args, **kwargs):
        transactions.append(threading.current_thread().name)
        return real(fn, *args, **kwargs)

    monkeypatch.setattr(fleet, "_execute_write", counted)
    latest = {}
    touches = 0
    for round_ in range(20):
        for i, sid in enumerate(active):
            ts = 2_000_000.0 + round_ * 100 + i
            touch_session_activity(fleet, sid, ts, description="streaming")
            latest[sid] = ts
            touches += 1
    wait_until(lambda: _stored_many(fleet.db_path, active) == latest, timeout=10,
               what="coalesced touches never landed")
    print(f"activity-touch writes: {touches} touches -> {len(transactions)} write transactions")
    assert len(transactions) <= 5, f"{touches} touches cost {len(transactions)} write transactions"


def test_latest_touch_wins_with_its_labels(db):
    touch_session_activity(db, "owned", 200.0, description="newest", provenance="agent.compression")
    touch_session_activity(db, "owned", 150.0, description="older arrival")
    touch_session_activity(db, "owned", 200.0, description="same clock later")
    wait_until(lambda: _stored(db.db_path, "owned")[0] == 200.0, timeout=10)
    assert _stored(db.db_path, "owned") == (200.0, "newest", "agent.compression")
    touch_session_activity(db, "owned", 100.0, description="stale")
    db.close()
    assert _stored(db.db_path, "owned") == (200.0, "newest", "agent.compression")


def test_pending_touch_is_flushed_on_close(tmp_path, monkeypatch):
    monkeypatch.setattr(StoreHolder, "_ACTIVITY_FLUSH_INTERVAL_S", 60.0, raising=False)
    handle = StoreHolder(tmp_path / "state.db")
    create_session(handle, "owned", "test")
    touch_session_activity(handle, "owned", 321.0, description="executing tool", provenance="agent.compression_timeout")
    assert _stored(handle.db_path, "owned")[0] is None
    handle.close()
    assert _stored(tmp_path / "state.db", "owned") == (321.0, "executing tool", "agent.compression_timeout")


def test_pending_touch_retries_until_the_mutex_frees(db):
    holder, release = _hold_writer_mutex(db)
    try:
        touch_session_activity(db, "owned", 555.0, description="waiting")
        time.sleep(1.5)
        assert _stored(db.db_path, "owned")[0] is None
    finally:
        release.set()
        holder.join(10)
    wait_until(lambda: _stored(db.db_path, "owned") == (555.0, "waiting", "unknown"), timeout=10,
               what="a refused flush was dropped instead of retried")


def test_exact_reads_see_a_pending_touch(tmp_path, monkeypatch):
    monkeypatch.setattr(StoreHolder, "_ACTIVITY_FLUSH_INTERVAL_S", 60.0, raising=False)
    handle = StoreHolder(tmp_path / "state.db")
    try:
        create_session(handle, "owned", "test")
        touch_session_activity(handle, "owned", 777.0, description="compressing", provenance="agent.compression")
        row = get_session(handle, "owned")
        assert (row["last_activity_at"], row["last_activity_description"], row["last_activity_provenance"]) == (
            777.0, "compressing", "agent.compression")
        compact = get_compact_sessions(handle, ["owned"])[0]
        assert compact["last_activity_at"] == 777.0
    finally:
        handle.close()


def test_clear_covers_a_pending_touch_but_not_a_newer_one(tmp_path, monkeypatch):
    monkeypatch.setattr(StoreHolder, "_ACTIVITY_FLUSH_INTERVAL_S", 60.0, raising=False)
    handle = StoreHolder(tmp_path / "state.db")
    create_session(handle, "done", "test")
    create_session(handle, "next", "test")
    touch_session_activity(handle, "done", 100.0, description="executing tool")
    clear_session_activity_labels(handle, "done", through=100.0)
    touch_session_activity(handle, "next", 200.0, description="next turn")
    clear_session_activity_labels(handle, "next", through=150.0)
    assert get_session(handle, "done")["last_activity_description"] == ""
    handle.close()
    assert _stored(tmp_path / "state.db", "done") == (100.0, "", "unknown")
    assert _stored(tmp_path / "state.db", "next") == (200.0, "next turn", "unknown")
