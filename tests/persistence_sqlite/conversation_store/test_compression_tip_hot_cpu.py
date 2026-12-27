from collections import Counter
from concurrent.futures import ThreadPoolExecutor
from contextlib import closing, contextmanager
import sqlite3
from threading import Barrier, Event
from time import thread_time_ns

import pytest

from persistence.conversation.lineage import CompressionChild
from persistence.conversation.messages import NewMessage
from persistence.conversation.sessions import NewSession
from persistence.sqlite._holder import StoreHolder
from persistence.sqlite.conversation._store.compression import get_compression_chain, get_compression_tip


def _seed(conn):
    groups = [[f"chat-{i}-{j}" for j in range(30 if i < 40 else 1)] for i in range(640)]
    conn.executemany(
        "INSERT INTO sessions (id, parent_session_id, source, started_at, ended_at, end_reason, title) "
        "VALUES (?, ?, 'cli', ?, ?, ?, ?)",
        [(sid, group[j - 1] if j else None, float(10000 + j), 20000.0 if j < len(group) - 1 else None,
          'compression' if j < len(group) - 1 else None, sid if j == len(group) - 1 else None)
         for group in groups for j, sid in enumerate(group)],
    )
    return {group[0]: group[-1] for group in groups}


@contextmanager
def _count_reads(holder, monkeypatch):
    original = type(holder)._read_ctx
    counts = Counter()

    @contextmanager
    def traced(self, *args, **kwargs):
        with original(self, *args, **kwargs) as conn:
            if self is not holder or conn is None:
                yield conn
                return
            conn.set_trace_callback(lambda sql: counts.update((sql.lstrip().split(None, 1)[0].upper(),)))
            try:
                yield conn
            finally:
                conn.set_trace_callback(None)

    with monkeypatch.context() as patch:
        patch.setattr(type(holder), '_read_ctx', traced)
        yield counts


def test_warm_deep_tips_are_constant_work_during_unrelated_writes(backend, scope_a, monkeypatch):
    holder = backend.open(scope_a).holder()
    tips = holder._execute_write(_seed)
    roots = list(tips)[:40]
    expected = [tips[sid] for sid in roots]

    def read_tips():
        return [get_compression_tip(holder, sid) for sid in roots]

    assert read_tips() == expected
    writers = 20
    rounds = 8
    barrier = Barrier(writers + 1, timeout=30)

    def write(i):
        with closing(sqlite3.connect(holder.db_path, timeout=20)) as conn:
            for tick in range(rounds):
                barrier.wait()
                with conn:
                    conn.execute('UPDATE sessions SET last_activity_at = ? WHERE id = ?',
                                 (30000 + tick, expected[i]))
                    conn.execute("INSERT INTO messages (session_id, role, content, timestamp) "
                                 "VALUES (?, 'assistant', 'synthetic', ?)", (expected[i], 30000 + tick))
                barrier.wait()

    samples = []
    with ThreadPoolExecutor(max_workers=writers) as pool:
        futures = [pool.submit(write, i) for i in range(writers)]
        for _ in range(rounds):
            barrier.wait()
            start = thread_time_ns()
            results = [read_tips() for _ in range(4)]
            samples.append((thread_time_ns() - start) / (len(roots) * len(results)))
            barrier.wait()
            assert results == [expected] * len(results)
        for future in futures:
            future.result()
    with _count_reads(holder, monkeypatch) as sql:
        assert read_tips() == expected
    typical_ns = sorted(samples)[rounds // 2]
    print(f'tip: {typical_ns / 1000:.2f} us CPU, {dict(sql)} per {len(roots)} lookups')
    assert {verb: count for verb, count in sql.items() if verb != '--'} == {'SELECT': len(roots)}
    assert typical_ns < 50_000


def test_tip_and_facts_follow_writes_from_the_store_and_another_connection(backend, scope_a, monkeypatch):
    store = backend.open(scope_a)
    holder = store.holder()
    for sid, title in [('root', 'Original'), ('other', 'Other')]:
        store.sessions.create(NewSession(session_id=sid, source='cli'))
        store.sessions.set_title(sid, title)
        store.messages.append(sid, NewMessage(role='assistant', content='Synthetic'))

    def facts():
        return store.lineage.tip_titles(['root', 'other', 'missing', 'root'])

    def expect(tip, title):
        assert facts() == {'root': (tip, title), 'other': ('other', 'Other'), 'missing': ('missing', '')}
        assert store.lineage.tip('root') == get_compression_chain(holder, 'root')[-1] == tip

    expect('root', 'Original')
    untouched = facts()['other']
    store.lineage.publish_compression_child(
        'root', CompressionChild(session_id='child', source='cli'),
        [NewMessage(role='assistant', content='Synthetic handoff')], require_compression_lease=False,
    )
    expect('child', 'Original')
    store.sessions.set_title('child', 'Renamed')
    with _count_reads(holder, monkeypatch) as sql:
        assert facts()['root'] == ('child', 'Renamed')
        assert store.lineage.tip('root') == 'child'
    assert sql['WITH'] == 0

    with closing(sqlite3.connect(holder.db_path)) as writer:
        with writer:
            writer.execute("UPDATE sessions SET model_config = '{\"_reset_from\": \"root\"}' WHERE id = 'child'")
        expect('root', 'Original')
        with writer:
            writer.execute("UPDATE sessions SET model_config = NULL WHERE id = 'child'")
        expect('child', 'Renamed')
        with writer:
            writer.execute("INSERT INTO state_meta(key, value) VALUES ('gateway.trash.v1.child', '{}')")
        expect('child', 'Original')
        with writer:
            writer.execute("DELETE FROM messages WHERE session_id = 'child'")
            writer.execute("DELETE FROM sessions WHERE id = 'child'")
        expect('root', 'Original')
        with writer:
            writer.execute("DELETE FROM messages WHERE session_id = 'root'")
            writer.execute("DELETE FROM sessions WHERE id = 'root'")
        expect('root', '')
    assert facts()['other'] is untouched


def test_tip_stays_warm_when_live_siblings_do_not_change_the_winner(backend, scope_a, monkeypatch):
    store = backend.open(scope_a)
    holder = store.holder()
    with closing(sqlite3.connect(holder.db_path)) as writer:
        with writer:
            writer.executemany(
                "INSERT INTO sessions(id, source, parent_session_id, started_at, last_activity_at, end_reason) "
                "VALUES (?, 'cli', ?, ?, ?, ?)",
                [('root', None, 20000, None, 'compression'), ('mid', 'root', 20001, None, 'compression'),
                 ('winner', 'mid', 20002, 50000, None), ('loser', 'mid', 20003, None, None)],
            )
        assert store.lineage.tip_titles(['root']) == {'root': ('winner', '')}
        for tick in range(4):
            with writer:
                writer.execute("INSERT INTO messages(session_id, role, timestamp) VALUES ('loser', 'assistant', ?)",
                               (30000 + tick,))
                writer.execute("UPDATE sessions SET last_activity_at = ? WHERE id = 'winner'", (60000 + tick,))
            with _count_reads(holder, monkeypatch) as sql:
                assert store.lineage.tip_titles(['root']) == {'root': ('winner', '')}
                assert store.lineage.tip('root') == 'winner'
            assert sql['WITH'] == 0


def test_tip_rechecks_competing_siblings_after_message_rank_changes(backend, scope_a, monkeypatch):
    store = backend.open(scope_a)
    holder = store.holder()
    with closing(sqlite3.connect(holder.db_path)) as writer:
        with writer:
            writer.executemany(
                "INSERT INTO sessions(id, source, parent_session_id, started_at, end_reason) VALUES (?, 'cli', ?, ?, ?)",
                [('root', None, 20000, 'compression'), ('older', 'root', 20001, None),
                 ('newer', 'root', 20002, None), ('elsewhere', None, 20003, None)],
            )
        assert store.lineage.tip('root') == 'newer'
        with writer:
            writer.execute("INSERT INTO messages(id, session_id, role, content, timestamp) "
                           "VALUES (123, 'older', 'assistant', 'synthetic', 20003)")
        assert store.lineage.tip('root') == 'older'
        with writer:
            writer.execute("INSERT OR REPLACE INTO messages(id, session_id, role, content, timestamp) "
                           "VALUES (123, 'elsewhere', 'assistant', 'synthetic', 20003)")
            writer.execute('CREATE TABLE unrelated_schema_change(id INTEGER PRIMARY KEY)')
        assert store.lineage.tip('root') == 'newer'
        with _count_reads(holder, monkeypatch) as sql:
            assert store.lineage.tip('root') == 'newer'
        assert sql['WITH'] == 0
        with writer:
            writer.execute("UPDATE sessions SET last_activity_at = 20004 WHERE id = 'older'")
        assert store.lineage.tip('root') == 'older'
        with writer:
            writer.execute("UPDATE sessions SET ended_at = 20005 WHERE id = 'older'")
        assert store.lineage.tip('root') == 'newer'
        with writer:
            writer.execute("UPDATE sessions SET parent_session_id = 'elsewhere' WHERE id = 'newer'")
        assert store.lineage.tip('root') == 'older'
        with writer:
            writer.execute("INSERT OR REPLACE INTO sessions(id, source, started_at) VALUES ('older', 'cli', 20001)")
        assert store.lineage.tip('root') == 'root'


@pytest.mark.parametrize('overwrite', ['insert', 'update'])
def test_tip_rechecks_a_continuation_displaced_by_the_unique_title(backend, scope_a, overwrite):
    store = backend.open(scope_a)
    holder = store.holder()
    with closing(sqlite3.connect(holder.db_path)) as writer:
        with writer:
            writer.executemany(
                "INSERT INTO sessions(id, source, parent_session_id, started_at, end_reason, title) "
                "VALUES (?, 'cli', ?, ?, ?, ?)",
                [('root', None, 20000, 'compression', None), ('older', 'root', 20001, None, None),
                 ('newer', 'root', 20002, None, 'Taken title'), ('elsewhere', None, 20003, None, None)],
            )
        assert store.lineage.tip('root') == 'newer'
        with writer:
            if overwrite == 'insert':
                writer.execute("INSERT OR REPLACE INTO sessions(id, source, started_at, title) "
                               "VALUES ('replacement', 'cli', 20004, 'Taken title')")
            else:
                writer.execute("UPDATE OR REPLACE sessions SET title = 'Taken title' WHERE id = 'elsewhere'")
        assert store.lineage.tip('root') == get_compression_chain(holder, 'root')[-1] == 'older'


@pytest.mark.parametrize('overwrite', ['insert', 'update'])
def test_tip_rechecks_a_temporarily_displaced_root(backend, scope_a, overwrite):
    store = backend.open(scope_a)
    holder = store.holder()
    with closing(sqlite3.connect(holder.db_path)) as writer:
        with writer:
            writer.executemany(
                "INSERT INTO sessions(id, source, parent_session_id, started_at, end_reason, title) "
                "VALUES (?, 'cli', ?, ?, ?, ?)",
                [('root', None, 20000, 'compression', 'Taken'), ('mid', 'root', 20001, 'compression', None),
                 ('a', 'mid', 20002, None, None), ('b', 'mid', 20003, None, None),
                 ('replacement', None, 20004, None, None)],
            )
        assert store.lineage.tip_titles(['root']) == {'root': ('b', 'Taken')}
        with writer:
            if overwrite == 'insert':
                writer.execute("INSERT OR REPLACE INTO sessions(id, source, started_at, title) "
                               "VALUES ('replacement', 'cli', 20004, 'Taken')")
            else:
                writer.execute("UPDATE OR REPLACE sessions SET title = 'Taken' WHERE id = 'replacement'")
            writer.execute("DELETE FROM sessions WHERE id = 'b'")
            writer.execute("INSERT INTO sessions(id, source, started_at, end_reason) "
                           "VALUES ('root', 'cli', 20000, 'compression')")
        assert store.lineage.tip('root') == get_compression_chain(holder, 'root')[-1] == 'a'
        assert store.lineage.tip_titles(['root']) == {'root': ('a', '')}


@pytest.mark.parametrize('overwrite', ['insert-negative-id', 'update-same-session'])
def test_tip_rechecks_a_displaced_message_that_used_to_win_the_rank(backend, scope_a, overwrite):
    store = backend.open(scope_a)
    holder = store.holder()
    with closing(sqlite3.connect(holder.db_path)) as writer:
        with writer:
            writer.executemany(
                "INSERT INTO sessions(id, source, parent_session_id, started_at, end_reason) VALUES (?, 'cli', ?, ?, ?)",
                [('root', None, 20000, 'compression'), ('older', 'root', 20001, None),
                 ('newer', 'root', 20002, None), ('elsewhere', None, 20003, None)],
            )
            writer.executemany("INSERT INTO messages(id, session_id, role, timestamp) VALUES (?, 'older', 'assistant', ?)",
                               [(-1, 20003), (55, 20001)])
        assert store.lineage.tip('root') == 'older'
        with writer:
            if overwrite == 'insert-negative-id':
                writer.execute("INSERT OR REPLACE INTO messages(id, session_id, role, timestamp) "
                               "VALUES (-1, 'elsewhere', 'assistant', 20003)")
            else:
                writer.execute("UPDATE OR REPLACE messages SET id = -1 WHERE id = 55")
        assert store.lineage.tip('root') == get_compression_chain(holder, 'root')[-1] == 'newer'


@pytest.mark.parametrize('drift', ['trigger-body', 'table-shape'])
def test_tip_falls_back_after_schema_drift_and_writable_open_repairs_it(backend, scope_a, monkeypatch, drift):
    store = backend.open(scope_a)
    holder = store.holder()
    store.sessions.create(NewSession(session_id='root', source='cli'))
    store.sessions.create(NewSession(session_id='child', source='cli', parent_session_id='root'))
    store.sessions.end('root', 'compression')
    assert store.lineage.tip('root') == 'child'
    path = holder.db_path
    with closing(sqlite3.connect(path)) as writer, writer:
        name = 'compression_tip_revision_session_edge'
        writer.execute('DROP TRIGGER ' + name)
        writer.execute('CREATE TRIGGER ' + name + ' AFTER UPDATE ON sessions BEGIN SELECT 1; END')
        writer.execute("UPDATE sessions SET parent_session_id = NULL WHERE id = 'child'")
        if drift == 'table-shape':
            writer.execute('DROP TABLE session_compression_revisions')
            writer.execute('CREATE TABLE session_compression_revisions (session_id TEXT PRIMARY KEY)')
    assert store.lineage.tip('root') == 'root'
    holder.close()
    healed = StoreHolder(path)
    try:
        healed._execute_write(lambda conn: conn.execute("UPDATE sessions SET parent_session_id = 'root' WHERE id='child'"))
        assert get_compression_tip(healed, 'root') == 'child'
        with _count_reads(healed, monkeypatch) as sql:
            assert get_compression_tip(healed, 'root') == 'child'
        assert sql['WITH'] == 0
    finally:
        healed.close()


def test_tip_notices_an_edge_change_while_a_trigger_was_suspended(backend, scope_a):
    from persistence.sqlite._compression_revisions import schema_objects

    store = backend.open(scope_a)
    holder = store.holder()
    store.sessions.create(NewSession(session_id='root', source='cli'))
    store.sessions.create(NewSession(session_id='child', source='cli', parent_session_id='root'))
    store.sessions.end('root', 'compression')
    assert store.lineage.tip_titles(['root']) == {'root': ('child', '')}
    with closing(sqlite3.connect(holder.db_path)) as writer:
        name = 'compression_tip_revision_session_edge'
        with writer:
            writer.execute('BEGIN')
            writer.execute('DROP TRIGGER ' + name)
            writer.execute("UPDATE sessions SET parent_session_id = NULL WHERE id = 'child'")
            writer.execute(schema_objects()[name])
        assert store.lineage.tip_titles(['root']) == {'root': ('root', '')}
        with writer:
            writer.execute("UPDATE sessions SET parent_session_id = 'root' WHERE id = 'child'")
        assert store.lineage.tip_titles(['root']) == {'root': ('child', '')}
        assert store.lineage.tip('root') == 'child'


def test_tip_titles_pins_one_snapshot_across_revision_and_title_reads(backend, scope_a, monkeypatch):
    from persistence.sqlite.conversation._store import compression_tips

    store = backend.open(scope_a)
    holder = store.holder()
    for sid, title in [('hit', 'Old hit'), ('miss', 'Old miss')]:
        store.sessions.create(NewSession(session_id=sid, source='cli'))
        store.sessions.set_title(sid, title)
    assert store.lineage.tip_titles(['hit']) == {'hit': ('hit', 'Old hit')}
    observed, committed = Event(), Event()
    actual = compression_tips._revision_rows

    def hold(conn, sql, param):
        rows = actual(conn, sql, param)
        if not observed.is_set():
            observed.set()
            assert committed.wait(10)
        return rows

    monkeypatch.setattr(compression_tips, '_revision_rows', hold)
    with ThreadPoolExecutor(max_workers=1) as pool:
        pending = pool.submit(store.lineage.tip_titles, ['hit', 'miss'])
        try:
            assert observed.wait(10)
            with closing(sqlite3.connect(holder.db_path)) as writer, writer:
                writer.execute("UPDATE sessions SET title = 'New hit' WHERE id = 'hit'")
                writer.execute("UPDATE sessions SET end_reason = 'compression' WHERE id = 'miss'")
                writer.execute("INSERT INTO sessions(id, parent_session_id, source, started_at, title) "
                               "VALUES ('new', 'miss', 'cli', 20000, 'New miss')")
        finally:
            committed.set()
        assert pending.result(timeout=10) == {'hit': ('hit', 'Old hit'), 'miss': ('miss', 'Old miss')}
    assert store.lineage.tip_titles(['hit', 'miss']) == {'hit': ('hit', 'New hit'), 'miss': ('new', 'New miss')}
