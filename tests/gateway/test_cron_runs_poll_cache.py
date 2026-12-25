import sqlite3

import pytest

from cron import executions
from hermes_cli.web_routers import cron as cron_router


@pytest.fixture
def ledger(tmp_path, monkeypatch):
    monkeypatch.setattr(executions, "EXECUTIONS_FILE", tmp_path / "cron" / "executions.db")
    opened = []
    real_connect = executions._connect

    def counting_connect():
        conn = real_connect()
        statements = []
        conn.set_trace_callback(statements.append)
        opened.append(statements)
        return conn

    monkeypatch.setattr(executions, "_connect", counting_connect)
    return opened


def _seed(count):
    ids = []
    for _ in range(count):
        record = executions.create_execution("job-a", source="test")
        executions.finish_execution(record["id"], success=True)
        ids.append(record["id"])
    return ids


def _uncached(job_id, limit):
    conn = sqlite3.connect(executions.EXECUTIONS_FILE)
    conn.row_factory = sqlite3.Row
    try:
        rows = conn.execute(
            "SELECT * FROM executions WHERE job_id=?"
            " ORDER BY julianday(claimed_at) DESC, claimed_at DESC, id DESC LIMIT ?",
            (job_id, limit),
        ).fetchall()
    finally:
        conn.close()
    return [dict(row) for row in rows]


def _selects(opened):
    return [s for statements in opened for s in statements if "FROM executions" in s and s.lstrip().upper().startswith("SELECT *")]


def test_repeated_poll_without_change_opens_no_transaction(ledger):
    _seed(5)
    first = cron_router._owner_profile_executions("job-a")
    ledger.clear()
    for _ in range(5):
        assert cron_router._owner_profile_executions("job-a") == first
    assert ledger == []


def test_repeated_poll_matches_uncached_ledger(ledger):
    _seed(4)
    first = executions.list_executions(job_id="job-a", limit=100)
    assert first == _uncached("job-a", 100)
    first[0]["status"] = "mutated"
    assert executions.list_executions(job_id="job-a", limit=100) == _uncached("job-a", 100)


def test_every_write_invalidates_the_poll(ledger):
    _seed(2)
    assert len(cron_router._owner_profile_executions("job-a")) == 2
    record = executions.create_execution("job-a", source="test")
    ledger.clear()
    rows = executions.list_executions(job_id="job-a", limit=100)
    assert _selects(ledger)
    assert rows == _uncached("job-a", 100)
    assert rows[0]["status"] == "claimed"
    executions.finish_execution(record["id"], success=False, error="boom")
    polled = cron_router._owner_profile_executions("job-a")
    assert len(polled) == 3
    assert polled[0]["status"] == "failed" and polled[0]["error"] == "boom"


def test_a_write_from_another_connection_invalidates_the_poll(ledger):
    ids = _seed(2)
    executions.list_executions(job_id="job-a", limit=100)
    conn = sqlite3.connect(executions.EXECUTIONS_FILE)
    try:
        with conn:
            conn.execute("UPDATE executions SET error='external' WHERE id=?", (ids[0],))
    finally:
        conn.close()
    rows = executions.list_executions(job_id="job-a", limit=100)
    assert rows == _uncached("job-a", 100)
    assert any(row["error"] == "external" for row in rows)


def test_distinct_queries_are_cached_apart(ledger):
    _seed(3)
    executions.create_execution("job-b", source="test")
    assert executions.list_executions(job_id="job-a", limit=2) == _uncached("job-a", 2)
    assert executions.list_executions(job_id="job-b", limit=100) == _uncached("job-b", 100)
    assert executions.list_executions(job_id="job-a", limit=100) == _uncached("job-a", 100)
