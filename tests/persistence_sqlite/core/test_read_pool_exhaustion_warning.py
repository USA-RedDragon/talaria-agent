"""Read-pool exhaustion is visible at WARNING, rate-limited.

When every pooled read permit is out, ``_get_read_conn`` returns None and the read is served from the writer
connection under ``StoreHolder._lock``: that read then queues behind every writer, including one parked on a slow
``-shm`` lock. The holder logs it as a WARNING, at most one per database per window, carrying a count of the
reads that degraded since the last one. No SQL or parameters are logged.
"""

import logging

import pytest

from persistence.sqlite._state import readpool as hermes_state_readpool
from persistence.sqlite._holder import StoreHolder
from persistence.sqlite.conversation._store.sessions import create_session, get_session


@pytest.fixture()
def db(tmp_path):
    handle = StoreHolder(tmp_path / "state.db")
    create_session(handle, "s", "test")
    yield handle
    handle.close()


def _exhaust(monkeypatch, db):
    monkeypatch.setattr(db, "_wal_active", True)
    monkeypatch.setattr(db._read_budget, "acquire", lambda requester: False)


def test_pool_exhaustion_warns_once_per_window_with_a_count(db, monkeypatch, caplog):
    _exhaust(monkeypatch, db)
    clock = [1000.0]
    monkeypatch.setattr(hermes_state_readpool.time, "monotonic", lambda: clock[0], raising=False)
    getattr(hermes_state_readpool, "_pool_exhaustion_warned_at", {}).clear()
    with caplog.at_level(logging.WARNING, logger="hermes_state"):
        for _ in range(5):
            assert db._get_read_conn() is None
            assert get_session(db, "s") is not None  # still served, from the locked writer
        clock[0] += 61.0
        assert db._get_read_conn() is None
    warnings = [r for r in caplog.records
                if r.levelno == logging.WARNING and "read pool at capacity" in r.getMessage()]
    assert len(warnings) == 2, [r.getMessage() for r in warnings]
    assert "state.db" in warnings[0].getMessage()
    assert "locked writer connection" in warnings[0].getMessage()
    # The second window reports how many reads degraded since the first warning.
    assert "reads since the last warning" in warnings[1].getMessage()


def test_pool_exhaustion_count_is_per_database(tmp_path, monkeypatch, caplog):
    getattr(hermes_state_readpool, "_pool_exhaustion_warned_at", {}).clear()
    a, b = StoreHolder(tmp_path / "a" / "state.db"), StoreHolder(tmp_path / "b" / "state.db")
    try:
        for handle in (a, b):
            _exhaust(monkeypatch, handle)
        with caplog.at_level(logging.WARNING, logger="hermes_state"):
            a._get_read_conn()
            b._get_read_conn()
            a._get_read_conn()
    finally:
        a.close()
        b.close()
    warnings = [r for r in caplog.records if "read pool at capacity" in r.getMessage()]
    assert len(warnings) == 2  # one per database, the repeat on `a` suppressed


def test_pool_exhaustion_names_what_holds_the_readers(tmp_path, caplog, monkeypatch):
    """The warning says which call sites hold the pooled readers, so a burst can be traced to its readers."""
    import sqlite_support
    monkeypatch.setattr(sqlite_support, "is_sqlite_wal_reset_vulnerable", lambda version_info=None: False)
    getattr(hermes_state_readpool, "_pool_exhaustion_warned_at", {}).clear()
    handle = StoreHolder(tmp_path / "state.db")
    create_session(handle, "s", "test")
    if not handle._wal_active:
        handle.close()
        pytest.skip("pooled readers need WAL (this SQLite build falls back to DELETE)")
    held = []

    def hold_a_reader():
        ctx = handle._read_ctx()
        ctx.__enter__()
        held.append(ctx)

    try:
        with caplog.at_level(logging.WARNING, logger="hermes_state"):
            for _ in range(hermes_state_readpool._READ_POOL_MAX + 1):
                hold_a_reader()
    finally:
        for ctx in held:
            ctx.__exit__(None, None, None)
        handle.close()
    warnings = [r.getMessage() for r in caplog.records if "read pool at capacity" in r.getMessage()]
    assert warnings, "the burst never exhausted the pool"
    assert "held by" in warnings[0] and "hold_a_reader" in warnings[0], warnings[0]


def test_pool_fits_a_busy_gateway():
    """A gateway runs dozens of agent lanes reading at once (Jacob's: ~130 threads, 50+ lanes); 8 readers per file
    sent bursts to the locked writer connection. The descriptor-headroom gate still guards small fd limits."""
    assert hermes_state_readpool._READ_POOL_MAX >= 16
    assert hermes_state_readpool._READ_POOL_PROCESS_MAX >= 3 * hermes_state_readpool._READ_POOL_MAX
