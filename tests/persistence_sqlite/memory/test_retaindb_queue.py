"""Compatibility of the app's RetainDB outbox with existing SQLite files."""

import sqlite3
from contextlib import closing

import pytest

from persistence import StoreUnavailable
from persistence.memory.retaindb import PendingRetainDBWrite
from persistence_assembly import open_retaindb_write_queue
from tests.fixtures.dead_profile_home import MOVES, dead_named_home


def test_reads_existing_pending_writes_in_insert_order(tmp_path):
    db_path = tmp_path / "retaindb_queue.db"
    with closing(sqlite3.connect(db_path)) as conn, conn:
        conn.execute("""CREATE TABLE pending (
            id INTEGER PRIMARY KEY AUTOINCREMENT, user_id TEXT, session_id TEXT,
            messages_json TEXT, created_at TEXT, last_error TEXT
        )""")
        conn.executemany(
            "INSERT INTO pending VALUES (?, ?, ?, ?, ?, ?)",
            [
                (40, "alice", "turn-a", '[{"content": "second"}]', "2020-01-01T00:00:00+00:00", None),
                (16, "bob", "turn-b", '[{"content": "first 💬"}]', "2020-01-01T00:00:01+00:00", "retry"),
            ],
        )

    outbox = open_retaindb_write_queue(tmp_path)
    assert outbox.list_pending(limit=1) == [PendingRetainDBWrite(16, "bob", "turn-b", [{"content": "first 💬"}])]
    assert outbox.append("alice", "turn-c", [], at=1_700_000_000) > 40
    outbox.acknowledge(16)
    reopened = open_retaindb_write_queue(tmp_path)
    assert [write.session_id for write in reopened.list_pending(limit=2)] == ["turn-a", "turn-c"]


def test_outbox_operations_release_their_connections(tmp_path, monkeypatch):
    connect = sqlite3.connect
    opened = []

    def track_connect(*args, **kwargs):
        conn = connect(*args, **kwargs)
        opened.append(conn)
        return conn

    monkeypatch.setattr(sqlite3, "connect", track_connect)
    outbox = open_retaindb_write_queue(tmp_path)
    write_id = outbox.append("bob", "turn", [], at=1_700_000_000)
    outbox.record_failure(write_id, "retry")
    assert len(outbox.list_pending(limit=1)) == 1
    outbox.acknowledge(write_id)

    assert opened
    for conn in opened:
        with pytest.raises(sqlite3.ProgrammingError, match="closed"):
            conn.execute("SELECT 1")


@pytest.mark.parametrize("move", MOVES)
def test_does_not_recreate_a_deleted_or_renamed_profile(tmp_path, move):
    home = dead_named_home(tmp_path, move)

    with pytest.raises(StoreUnavailable):
        open_retaindb_write_queue(home).append("bob", "turn", [], at=1_700_000_000)

    assert not home.exists()
