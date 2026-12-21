import asyncio
import logging
import threading
from concurrent.futures import ThreadPoolExecutor
from contextlib import ExitStack

import pytest

from persistence.sqlite import _holder
from persistence.sqlite._state import readpool
from persistence.sqlite.conversation._store.sessions import create_session, get_session

pytestmark = pytest.mark.requires_wal


@pytest.fixture()
def db(tmp_path):
    with _holder.StoreHolder(tmp_path / "state.db") as handle:
        create_session(handle, "s", "test")
        yield handle


def test_reader_returned_during_fd_probe_avoids_writer(db, monkeypatch, caplog):
    with db._read_ctx() as first, ExitStack() as busy:
        for _ in range(readpool._READ_POOL_MAX - 1):
            busy.enter_context(db._read_ctx())

        def probe():
            busy.close()
            return 1

        monkeypatch.setattr(readpool, "_fd_soft_limit", lambda: 1024)
        monkeypatch.setattr(readpool, "_fd_usage_cache", (0, None))
        monkeypatch.setattr(readpool, "_open_fd_count", probe)
        with db._read_ctx(pooled_only=True) as reader:
            assert reader is not None and reader is not first and reader is not db._conn
        assert "read pool at capacity" not in caplog.text


def test_reader_returned_while_waiting_for_writer_serves_session(db, monkeypatch):
    missed = threading.Event()
    checkout = db._checkout_read_conn

    def observe():
        conn = checkout()
        if conn is None:
            missed.set()
        return conn

    with ThreadPoolExecutor(1) as worker, ExitStack() as busy:
        for _ in range(readpool._READ_POOL_MAX):
            busy.enter_context(db._read_ctx())
        monkeypatch.setattr(db, "_checkout_read_conn", observe)
        with db._lock:
            result = worker.submit(get_session, db, "s")
            assert missed.wait(5)
            busy.close()
            assert result.result(timeout=2)["id"] == "s"
    assert not db._read_budget._checked_out
    assert db._read_pool.qsize() == readpool._READ_POOL_MAX


def test_busy_pool_waits_for_a_return_before_borrowing_idle_writer(db, monkeypatch):
    with ExitStack() as busy:
        for _ in range(readpool._READ_POOL_MAX):
            busy.enter_context(db._read_ctx())
        get = db._read_pool.get

        def return_on_wait(block=True, timeout=None):
            if block:
                assert timeout is not None
                busy.close()
            return get(block=block, timeout=timeout)

        monkeypatch.setattr(db._read_pool, "get", return_on_wait)
        with db._read_ctx() as reader:
            assert reader is not db._conn


def test_interrupted_checkout_attribution_cannot_strand_a_reader(db, monkeypatch):
    def interrupted():
        raise asyncio.CancelledError

    monkeypatch.setattr(_holder, "reader_site", interrupted)
    with pytest.raises(asyncio.CancelledError), db._read_ctx():
        pytest.fail("checkout should have been interrupted")
    assert db._read_pool.qsize() == 1
    assert not db._read_budget._checked_out


def test_exhaustion_reports_every_site_and_untracked_permit(db, monkeypatch, caplog):
    labels = iter(f"reader-{i}" for i in range(readpool._READ_POOL_MAX - 1))
    monkeypatch.setattr(_holder, "reader_site", lambda: next(labels))
    with ExitStack() as held, caplog.at_level(logging.WARNING, logger="hermes_state"):
        for _ in range(readpool._READ_POOL_MAX - 1):
            held.enter_context(db._read_ctx())
        assert db._read_budget.acquire(db)
        held.callback(db._read_budget.release)
        assert db._checkout_read_conn() is None
        for i in range(readpool._READ_POOL_MAX - 1):
            assert f"reader-{i} x1" in caplog.text
        assert "untracked x1" in caplog.text


def test_exhaustion_names_in_progress_opens(db, monkeypatch, caplog):
    opening = threading.Event()
    resume = threading.Event()
    connect = db._connect_read_only

    def pause_open(**kwargs):
        opening.set()
        assert resume.wait(10)
        return connect(**kwargs)

    with ThreadPoolExecutor(1) as worker, ExitStack() as busy:
        for _ in range(readpool._READ_POOL_MAX - 1):
            busy.enter_context(db._read_ctx())
        monkeypatch.setattr(db, "_connect_read_only", pause_open)
        result = worker.submit(get_session, db, "s")
        try:
            assert opening.wait(5)
            assert db._checkout_read_conn() is None
            assert "opening _store/sessions.py:get_session x1" in caplog.text
        finally:
            resume.set()
        assert result.result(timeout=5)["id"] == "s"
