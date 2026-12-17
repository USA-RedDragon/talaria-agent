"""A rolling upgrade must not build optional transcript indexes under a carrier's writes."""
import sqlite3
from contextlib import closing

from persistence.sqlite._holder import StoreHolder
from persistence_assembly import open_store_admin


_INDEXES = {'idx_messages_removed', 'idx_messages_live', 'idx_messages_uid_copies'}


def _indexes(conn):
    return {row[1] for row in conn.execute('PRAGMA index_list(messages)')}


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
