import sqlite3
from contextlib import closing

import pytest

from persistence.sqlite._holder import StoreHolder
from persistence.sqlite.conversation._store.stored_reads import transcript_cursor_state
from persistence_assembly import open_persistence, profile_scope
from tests.fixtures.legacy_seed import append_message, create_session
from tests.fixtures.storage_holder import raw_holder


def _check(holder, *ids):
    expected = 0
    for sid in ids:
        actual, count = holder._read_one(
            'SELECT (SELECT count(*) FROM messages WHERE session_id=? AND active=0), '
            'COALESCE((SELECT inactive FROM transcript_counts WHERE session_id=?), 0)', (sid, sid))
        assert actual == count
        expected += actual
    assert transcript_cursor_state(holder, ids[-1], 0, list(ids))[1] == expected
    return expected


def test_counter_tracks_compaction_removal_restore_absorption_and_undo(tmp_path):
    from persistence.conversation.messages import NewMessage

    with open_persistence(profile_scope(home=tmp_path)) as db:
        holder = raw_holder(db)
        create_session(db, 'a', 'cli')
        create_session(db, 'b', 'cli')
        first = append_message(db, 'a', 'user', 'one')
        second = append_message(db, 'a', 'assistant', 'two')
        assert _check(holder, 'a', 'b') == 0
        db.messages.deactivate_message('a', second)
        db.messages.deactivate_message('a', second)
        assert _check(holder, 'a', 'b') == 1
        holder._execute_write(lambda c: c.execute('UPDATE messages SET active=1 WHERE id=?', (second,)))
        assert _check(holder, 'a', 'b') == 0
        db.messages.compact('a', [NewMessage(role='assistant', content='merged', absorbed_row_ids=(first, second))],
                            watermark=db.messages.active_watermark('a'), carried_tail_count=0)
        assert _check(holder, 'a', 'b') == 2
        append_message(db, 'a', 'user', 'undo me')
        append_message(db, 'a', 'assistant', 'answer')
        db.messages.rewind_user_turn('a', -1)
        assert _check(holder, 'a', 'b') == 4
        holder._execute_write(lambda c: c.execute("UPDATE messages SET session_id='b' WHERE id=?", (second,)))
        assert _check(holder, 'a', 'b') == 4
        holder._execute_write(lambda c: c.execute('DELETE FROM messages WHERE id=?', (second,)))
        assert _check(holder, 'a', 'b') == 3


@pytest.mark.parametrize('drift', [False, True])
def test_old_reader_migration_and_trigger_repair(tmp_path, drift):
    path = tmp_path / 'state.db'
    with StoreHolder(db_path=path):
        pass
    with closing(sqlite3.connect(path)) as conn, conn:
        for name, in conn.execute("SELECT name FROM sqlite_master WHERE type='trigger' AND name GLOB 'transcript_counts_*'").fetchall():
            conn.execute(f'DROP TRIGGER {name}')
        conn.execute('DROP TABLE transcript_counts')
        conn.execute("INSERT INTO sessions(id, source, started_at) VALUES ('a','cli',1)")
        conn.execute("INSERT INTO messages(session_id,role,timestamp,active) VALUES ('a','assistant',1,0)")
    with StoreHolder(db_path=path, read_only=True) as reader:
        assert transcript_cursor_state(reader, 'a', 0, ['a'])[1] == 1
    with StoreHolder(db_path=path) as holder:
        assert _check(holder, 'a') == 1
        holder._execute_write(lambda c: c.execute('DROP TRIGGER transcript_counts_delete'))
        if drift:
            holder._execute_write(lambda c: c.execute(
                'CREATE TRIGGER transcript_counts_delete AFTER DELETE ON messages BEGIN SELECT 1; END'))
        holder._execute_write(lambda c: c.execute('DELETE FROM messages'))
        assert transcript_cursor_state(holder, 'a', 0, ['a'])[1] == 0
        with StoreHolder(db_path=path, read_only=True) as reader:
            assert transcript_cursor_state(reader, 'a', 0, ['a'])[1] == 0
    with StoreHolder(db_path=path) as holder:
        assert _check(holder, 'a') == 0


def test_backfill_does_not_block_or_overwrite_an_intervening_writer(tmp_path):
    from persistence.sqlite._transcript_counts import ensure_transcript_counts

    path = tmp_path / 'state.db'
    with StoreHolder(db_path=path) as holder:
        holder._execute_write(lambda c: c.execute("INSERT INTO sessions(id, source, started_at) VALUES ('a','cli',1)"))
        holder._execute_write(lambda c: c.execute(
            "INSERT INTO messages(session_id,role,timestamp,active) VALUES ('a','assistant',1,0)"))
        holder._execute_write(lambda c: c.execute('DROP TRIGGER transcript_counts_delete'))
        writes = []

        def interleave(sql):
            if sql == 'BEGIN IMMEDIATE':
                writes.append('begin')
            if writes == ['begin', 'begin']:
                with closing(sqlite3.connect(path, timeout=0)) as writer, writer:
                    writer.execute('DELETE FROM messages')
                writes.append('delete')

        with closing(sqlite3.connect(path)) as conn, conn:
            conn.set_trace_callback(interleave)
            ensure_transcript_counts(conn)
        assert writes == ['begin', 'begin', 'delete']
        assert _check(holder, 'a') == 0


@pytest.mark.parametrize('recursive', [0, 1])
def test_replace_and_ignored_conflicts(tmp_path, recursive):
    with open_persistence(profile_scope(home=tmp_path)) as db:
        holder = raw_holder(db)
        for sid in ('a', 'b'):
            create_session(db, sid, 'cli')
        with closing(sqlite3.connect(holder.db_path, isolation_level=None)) as conn:
            conn.execute(f'PRAGMA recursive_triggers={recursive}')
            columns = "INTO messages(id, session_id, role, timestamp, active) VALUES (?, ?, 'assistant', 1, 0)"
            conn.execute('INSERT ' + columns, (1, 'a'))
            conn.execute('INSERT OR IGNORE ' + columns, (1, 'b'))
            assert transcript_cursor_state(holder, 'a', 0, ['a'])[1] == 1
            conn.execute('INSERT OR REPLACE ' + columns, (1, 'b'))
            assert _check(holder, 'a', 'b') == 1
            conn.execute('INSERT ' + columns, (2, 'a'))
            conn.execute('UPDATE OR REPLACE messages SET rowid=1 WHERE id=2')
            assert _check(holder, 'a', 'b') == 1
            conn.execute('BEGIN')
            conn.execute('DELETE FROM messages')
            conn.rollback()
            assert _check(holder, 'a', 'b') == 1
