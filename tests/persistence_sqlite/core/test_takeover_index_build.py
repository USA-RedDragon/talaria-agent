"""A rolling upgrade must not build optional transcript indexes under a carrier's writes."""
import sqlite3
from contextlib import closing

import pytest

from persistence.sqlite._holder import StoreHolder
from persistence.sqlite._schema import _ensure_empty_transcript_indexes, _init_schema
from persistence.sqlite._schema_ddl import TRANSCRIPT_INDEX_SQL
from persistence_assembly import open_store_admin


_INDEXES = {'idx_messages_removed', 'idx_messages_live', 'idx_messages_uid_copies'}


def _indexes(conn):
    return {row[1] for row in conn.execute('PRAGMA index_list(messages)')}


@pytest.mark.parametrize('between_builds', [False, True], ids=['after-empty-probe', 'between-indexes'])
def test_empty_store_index_build_excludes_racing_import(tmp_path, between_builds):
    path = tmp_path / 'state.db'
    with closing(StoreHolder(path)) as holder, closing(sqlite3.connect(path, isolation_level=None, timeout=0)) as peer:
        conn = holder._conn
        for name in _INDEXES:
            conn.execute(f'DROP INDEX {name}')
        conn.execute("INSERT INTO sessions(id, source, started_at) VALUES ('s', 'cli', 1)")
        bulk_insert = (
            "WITH RECURSIVE t(i) AS (SELECT 1 UNION ALL SELECT i+1 FROM t WHERE i<500)"
            " INSERT INTO messages(session_id, role, content, timestamp) SELECT 's', 'assistant', 'ok', i FROM t"
        )
        outcomes = []
        previous = ''

        def trace(sql):
            # Trace fires before execution: let the import win immediately after the
            # unlocked probe, or try to slip it in after the first CREATE completes.
            nonlocal previous
            trigger = sql == TRANSCRIPT_INDEX_SQL[1] if between_builds else previous == 'SELECT 1 FROM messages LIMIT 1'
            previous = sql
            if trigger and not outcomes:
                try:
                    peer.execute(bulk_insert)
                except sqlite3.OperationalError as exc:
                    outcomes.append(exc.sqlite_errorcode)
                else:
                    outcomes.append(sqlite3.SQLITE_OK)

        conn.set_trace_callback(trace)
        try:
            _init_schema(holder)
        finally:
            conn.set_trace_callback(None)
        if between_builds:
            assert outcomes == [sqlite3.SQLITE_BUSY]
            assert _INDEXES <= _indexes(peer)
            peer.execute(bulk_insert)  # writer released after the entire batch
        else:
            assert outcomes == [sqlite3.SQLITE_OK]
            assert not _INDEXES & _indexes(peer)
        assert peer.execute('SELECT count(*) FROM messages').fetchone()[0] == 500


def test_transcript_indexes_leave_caller_transaction_open(tmp_path):
    with closing(StoreHolder(tmp_path / 'state.db')) as holder:
        conn = holder._conn
        conn.execute('DROP INDEX idx_messages_live')
        conn.execute('BEGIN IMMEDIATE')
        _ensure_empty_transcript_indexes(conn.cursor())
        assert conn.in_transaction
        assert _INDEXES <= _indexes(conn)
        conn.rollback()
        assert 'idx_messages_live' not in _indexes(conn)


@pytest.mark.parametrize('caller_owned', [False, True])
def test_transcript_index_failure_rolls_back_only_owned_transaction(caller_owned):
    with closing(sqlite3.connect(':memory:', isolation_level=None)) as conn:
        # The first index succeeds, but the second needs the missing id column.
        conn.execute('CREATE TABLE messages(session_id, active, compacted)')
        if caller_owned:
            conn.execute('BEGIN IMMEDIATE')
        with pytest.raises(sqlite3.OperationalError, match='no such column: id'):
            _ensure_empty_transcript_indexes(conn.cursor())
        assert conn.in_transaction == caller_owned
        if caller_owned:
            conn.rollback()
        assert not _indexes(conn)


def test_upgrade_leaves_transcript_scans_to_exclusive_maintenance(tmp_path, monkeypatch):
    path = tmp_path / 'state.db'
    with closing(StoreHolder(path)) as original:
        conn = original._conn
        assert _INDEXES <= _indexes(conn)
        # An older store, partway through an upgrade: one index already committed.
        conn.execute('DROP INDEX idx_messages_live')
        conn.execute('DROP INDEX idx_messages_uid_copies')
        conn.execute("INSERT INTO sessions(id, source, started_at) VALUES ('s', 'cli', 1)")
        conn.execute("INSERT INTO async_delegations(delegation_id, origin_session, state, dispatched_at, updated_at)"
                     " VALUES ('d', 's', 'handed_off', 1, 1)")
        conn.execute("WITH RECURSIVE t(i) AS (SELECT 1 UNION ALL SELECT i+1 FROM t WHERE i<500)"
                     " INSERT INTO messages(session_id, role, content, timestamp) SELECT 's', 'assistant', 'ok', i FROM t")

    # Try a real carrier write inside any long CREATE INDEX (not at prepare time,
    # when SQLite has not yet taken the write lock). No wall-clock assumptions.
    blocked = []
    original_open = StoreHolder._open_writer_conn

    def observe(holder):
        writer = original_open(holder)
        building = False

        def trace(sql):
            nonlocal building
            building = 'CREATE INDEX' in sql and any(name in sql for name in _INDEXES)

        def progress():
            if building and not blocked:
                try:
                    carrier.execute("UPDATE async_delegations SET updated_at=2 WHERE delegation_id='d'")
                except sqlite3.OperationalError as exc:
                    blocked.append(str(exc))
            return 0

        writer.set_trace_callback(trace)
        writer.set_progress_handler(progress, 1000)
        return writer

    with closing(sqlite3.connect(path, isolation_level=None, timeout=0)) as carrier, monkeypatch.context() as patch:
        patch.setattr(StoreHolder, '_open_writer_conn', observe)
        with closing(StoreHolder(path)) as successor:
            assert blocked == []
            assert _indexes(successor._conn) & _INDEXES == {'idx_messages_removed'}
            carrier.execute("UPDATE async_delegations SET updated_at=3 WHERE delegation_id='d'")
            assert successor._conn.execute('SELECT updated_at FROM async_delegations').fetchone()[0] == 3

    admin = open_store_admin(path, read_only=False)
    admin.vacuum()  # startup auto-retention also vacuums; no unbounded index scans there
    with closing(sqlite3.connect(path)) as checked:
        assert _indexes(checked) & _INDEXES == {'idx_messages_removed'}
    admin.vacuum(optimize_transcripts=True)
    with closing(sqlite3.connect(path)) as checked:
        assert _INDEXES <= _indexes(checked)
        assert checked.execute('SELECT count(*) FROM messages').fetchone()[0] == 500
