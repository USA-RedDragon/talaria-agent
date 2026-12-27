import json
import sqlite3
import time
from concurrent.futures import ThreadPoolExecutor
from contextlib import closing
from statistics import median
from threading import Barrier

import pytest

from persistence.sqlite._holder import StoreHolder
from persistence.sqlite.conversation._store import session_list
from persistence.sqlite.conversation._store.sessions import list_sessions_rich


def _picker(store, **options):
    defaults = dict(limit=1800, order_by_last_active=True, compact_rows=True, with_preview=False, picker_columns=True)
    return list_sessions_rich(store, **(defaults | options))


def _expected(conn):
    return [dict(row) | {'unread': False} for row in conn.execute('''
        SELECT s.id, s.source, s.user_id, s.session_key, s.chat_id, s.origin_json, s.profile_name,
               s.title, s.model, s.started_at, s.end_reason, s.message_count, s.git_branch, s.pinned,
               COALESCE((SELECT MAX(v) FROM (
                   SELECT s.last_activity_at AS v UNION ALL
                   SELECT MAX(m.timestamp) FROM messages m WHERE m.session_id = s.id
               )), s.started_at) AS last_active
        FROM sessions s WHERE s.hidden = 0
        ORDER BY last_active DESC, started_at DESC, id DESC LIMIT 1800
    ''')]


def test_picker_projects_only_changed_rows_amid_live_writes(tmp_path, monkeypatch):
    path = tmp_path / 'state.db'
    writer_count = 20
    rounds = 6
    epoch = 1_798_343_087.123456
    projections = []
    pack = session_list.picker_rows

    def observe(conn, query, params, columns):
        rows = pack(conn, query, params, columns)
        if 'origin_json' in columns:
            projections.append(len(rows))
        return rows

    monkeypatch.setattr(session_list, 'picker_rows', observe)

    def write(writer):
        with closing(sqlite3.connect(path, timeout=10, isolation_level=None)) as db:
            for turn in range(rounds):
                start.wait(timeout=15)
                db.execute('UPDATE sessions SET title = ?, last_activity_at = ? WHERE id = ?',
                           (f'live title {writer}/{turn}', epoch + 500 + turn * 100 + writer, f's{writer:04d}'))
                committed.wait(timeout=15)

    start = Barrier(writer_count + 1)
    committed = Barrier(writer_count + 1)
    cpu = []
    with StoreHolder(path) as store, closing(sqlite3.connect(path, isolation_level=None)) as oracle:
        oracle.row_factory = sqlite3.Row
        with oracle:
            oracle.execute('BEGIN')
            oracle.executemany('''
                INSERT INTO sessions(id, source, user_id, session_key, chat_id, origin_json, profile_name,
                                     title, model, started_at, message_count, git_branch, pinned)
                VALUES (?, 'local', ?, ?, ?, ?, 'synthetic', ?, 'provider/model', ?, 1, 'topic/one', ?)
            ''', [(f's{i:04d}', 'synthetic-user', f'local:synthetic:{i}', f'chat-{i}',
                   json.dumps({'platform': 'local', 'chat_id': f'chat-{i}', 'user_id': 'synthetic-user',
                               'chat_name': f'Project workspace {i} — experiment notes', 'thread_id': None}),
                   f'Project workspace {i} — experiment notes', epoch + i / 16, int(i % 97 == 0))
                  for i in range(1800)])
            oracle.execute("INSERT INTO messages(id, session_id, role, timestamp) VALUES (1, 's0020', 'user', ?)",
                           (epoch,))
        expected = _expected(oracle)
        first = _picker(store)
        assert first == expected
        first[0]['title'] = 'caller changed this copy'
        projections.clear()

        with ThreadPoolExecutor(writer_count) as pool:
            workers = [pool.submit(write, writer) for writer in range(writer_count)]
            try:
                for turn in range(rounds):
                    start.wait(timeout=15)
                    committed.wait(timeout=15)
                    oracle.execute('UPDATE messages SET timestamp = ? WHERE id = 1', (epoch + 9000 + turn,))
                    expected = _expected(oracle)
                    for _ in range(3):
                        before = time.thread_time_ns()
                        actual = _picker(store)
                        cpu.append(time.thread_time_ns() - before)
                        assert actual == expected
            finally:
                start.abort()
            for worker in workers:
                worker.result(timeout=5)

    print(f'picker 1800 rows, {writer_count} writers, {len(cpu)} scans: '
          f'thread CPU {median(cpu) / 1e6:.2f} ms median, {sum(cpu) / 1e6:.2f} ms total; '
          f'{len(projections)} full-projection calls, {sum(projections)} rows projected')
    assert len(projections) == rounds
    assert all(count in (writer_count, writer_count + 1) for count in projections)


def test_picker_hydrates_misses_from_the_ranked_snapshot(tmp_path, monkeypatch):
    with StoreHolder(tmp_path / 'state.db') as store:
        store._write_sql("INSERT INTO sessions(id, source, started_at, title) VALUES (?, 'cli', ?, ?)",
                         [('warm', 1, 'warm title'), ('miss', 2, 'first title')], many=True)
        expected = _picker(store)
        assert [row['id'] for row in expected] == ['miss', 'warm']
        store._write_sql("UPDATE sessions SET title = 'before commit' WHERE id = 'miss'")
        expected[0]['title'] = 'before commit'

        pack = session_list.picker_rows
        raced = False

        def commit_before_hydrate(conn, query, params, columns):
            nonlocal raced
            if columns == session_list.PICKER_COLUMNS and not raced:
                with closing(sqlite3.connect(store.db_path, timeout=5, isolation_level=None)) as writer:
                    writer.execute("UPDATE sessions SET title = id, started_at = started_at + 5")
                raced = True
            return pack(conn, query, params, columns)

        with monkeypatch.context() as patch:
            patch.setattr(session_list, 'picker_rows', commit_before_hydrate)
            actual = _picker(store)
        assert raced
        assert actual == expected
        assert [(row['title'], row['last_active']) for row in _picker(store)] == [('miss', 7), ('warm', 6)]


@pytest.mark.parametrize('legacy', [False, True])
def test_picker_read_only_preserves_legacy_cells_and_page_slices(tmp_path, legacy):
    with StoreHolder(tmp_path / 'state.db') as store:
        store._write_sql("INSERT INTO sessions(id, source, started_at, title) VALUES (?, 'cli', ?, ?)",
                         [('warm\x00id', 1_798_343_087.123456, b'legacy title'), ('change', 2, 'before')], many=True)
        if legacy:
            store._write_sql('DROP TRIGGER session_row_revision_update')
    with StoreHolder(store.db_path, read_only=True) as reader, \
         closing(sqlite3.connect(store.db_path, isolation_level=None)) as writer:
        writer.row_factory = sqlite3.Row
        assert _picker(reader) == _expected(writer)
        writer.execute("UPDATE sessions SET title = 'after', started_at = 1798343087.123457 WHERE id = 'change'")
        expected = _expected(writer)
        assert _picker(reader) == expected
        assert _picker(reader, order_by_last_active=False, limit=1, offset=1) == expected[1:]
