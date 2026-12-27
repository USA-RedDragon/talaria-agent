import sqlite3
from concurrent.futures import ThreadPoolExecutor
from contextlib import closing, contextmanager
from statistics import median
from threading import Barrier, Event
from time import monotonic, thread_time_ns

from persistence.conversation.sessions import NewSession
from persistence.sqlite._state.trash import TRASH_PREFIX


@contextmanager
def _selects(holder, monkeypatch):
    original = type(holder)._read_ctx
    selects = []

    @contextmanager
    def traced(self, *args, **kwargs):
        with original(self, *args, **kwargs) as conn:
            if self is not holder:
                yield conn
                return
            conn.set_trace_callback(lambda sql: selects.append(sql) if sql.lstrip().upper().startswith(('WITH', 'SELECT')) else None)
            try:
                yield conn
            finally:
                conn.set_trace_callback(None)

    with monkeypatch.context() as patch:
        patch.setattr(type(holder), '_read_ctx', traced)
        yield selects


def test_live_listing_reuses_rows_during_transcript_writes(backend, scope_a, monkeypatch):
    store = backend.open(scope_a)
    holder = store.holder()
    ids = [f'chat-{i:04}' for i in range(1800)]
    holder._execute_write(lambda conn: conn.executemany(
        "INSERT INTO sessions (id, source, started_at, title, model) VALUES (?, 'cli', 1, ?, 'model')",
        [(sid, f'Title of {sid}') for sid in ids],
    ))
    read = store.sessions.live_listing_facts
    first = read(ids)
    assert {sid: row.title for sid, row in first.rows.items()} == {sid: f'Title of {sid}' for sid in ids}
    with _selects(holder, monkeypatch) as stable:
        assert read(ids) == first

    writers = 20
    ready = Barrier(writers + 1, timeout=15)
    events = [Event() for _ in range(writers)]
    start = monotonic() + 1.0

    def append(i):
        with closing(sqlite3.connect(holder.db_path, timeout=10)) as conn:
            ready.wait()
            deadline = start + i / 2.2
            Event().wait(max(0.0, deadline - monotonic()))
            with conn:
                conn.execute("INSERT INTO messages (session_id, role, content, timestamp) VALUES (?, 'assistant', 'test', ?)",
                             (ids[i], 100.0 + i))
                conn.execute('UPDATE sessions SET message_count = message_count + 1 WHERE id = ?', (ids[i],))
            events[i].set()

    samples = []
    with ThreadPoolExecutor(max_workers=writers) as pool:
        futures = [pool.submit(append, i) for i in range(writers)]
        ready.wait()
        for i, event in enumerate(events):
            assert event.wait(timeout=15)
            start_cpu = thread_time_ns()
            facts = read(ids)
            samples.append(thread_time_ns() - start_cpu)
            assert len(facts.rows) == len(ids)
            assert facts.rows[ids[i]].message_count == 1
            assert facts.rows[ids[-1]] == first.rows[ids[-1]]
        for future in futures:
            future.result()

    holder._execute_write(lambda conn: conn.execute('UPDATE sessions SET title = ? WHERE id = ?', ('Renamed', ids[-1])))
    with _selects(holder, monkeypatch) as changed:
        assert read(ids).rows[ids[-1]].title == 'Renamed'

    typical_ms = median(samples) / 1_000_000
    print(f'live listing 1,800 sessions, 20 writers at 2.2 writes/s: {typical_ms:.2f} ms thread CPU/call; '
          f'{len(stable)} warm, {len(changed)} changed SELECTs')
    assert (len(stable), len(changed)) == (1, 2)
    assert ids[-1] in changed[-1]
    assert ids[0] not in changed[-1]
    assert typical_ms < 6.0


def test_live_listing_refreshes_rows_and_external_facts(backend, scope_a):
    store = backend.open(scope_a)
    holder = store.holder()
    ids = ['root', 'tip', 'missing', 'root']
    store.sessions.create(NewSession(session_id='root', source='cli'))
    store.sessions.set_title('root', 'Original')

    def read():
        return store.sessions.live_listing_facts(ids)

    def titles(facts):
        return {sid: row.title for sid, row in facts.rows.items()}

    assert titles(read()) == {'root': 'Original'}
    with closing(sqlite3.connect(holder.db_path)) as conn:
        def write(sql, params=()):
            with conn:
                conn.execute(sql, params)

        write('UPDATE sessions SET title = ? WHERE id = ?', ('Renamed', 'root'))
        assert titles(read()) == {'root': 'Renamed'}
        write("INSERT INTO sessions(id, source, started_at, title, parent_session_id) VALUES ('tip', 'cli', 2, 'Tip', 'root')")
        assert titles(read()) == {'root': 'Renamed', 'tip': 'Tip'}
        write("UPDATE sessions SET ended_at = 3, end_reason = 'compression' WHERE id = 'root'")
        assert read().rows['root'].ended_at == 3
        assert store.lineage.tip_titles(['root']) == {'root': ('tip', 'Tip')}
        write('INSERT INTO state_meta(key, value) VALUES (?, ?)',
              ('gateway.local_policy.v1:root', '{"entry":{"session_id":"tip"}}'))
        assert read().rows['root'].target_ended_at is None
        write("UPDATE sessions SET ended_at = 4, hidden = 1, archived = 1 WHERE id = 'tip'")
        facts = read()
        assert (facts.rows['root'].target_ended_at, facts.rows['tip'].hidden, facts.rows['tip'].archived) == (4, True, True)
        write("INSERT INTO session_admissions (admission_id, request_id, principal_id, target_session_id, lineage_json, "
              "payload_json, payload_digest, intent, status) VALUES ('admission', 'request', 'owner', 'root', '[]', '{}', '', 'queue', 'queued')")
        assert [(ref.admission_id, ref.status) for ref in read().pending['root']] == [('admission', 'queued')]
        write("UPDATE session_admissions SET status = 'terminal'")
        assert not read().pending
        trash_key = TRASH_PREFIX + 'tip'
        write('INSERT INTO state_meta(key, value) VALUES (?, ?)', (trash_key, '{}'))
        assert titles(read()) == {'root': 'Renamed'}
        assert store.lineage.tip_titles(['root']) == {'root': ('tip', 'Renamed')}
        write('DELETE FROM state_meta WHERE key = ?', (trash_key,))
        assert titles(read()) == {'root': 'Renamed', 'tip': 'Tip'}
        write("DELETE FROM sessions WHERE id = 'tip'")
        assert titles(read()) == {'root': 'Renamed'}
        assert read().rows['root'].target_ended_at is None
        write("INSERT INTO sessions(id, source, started_at, title) VALUES ('tip', 'cli', 5, 'New tip')")
        assert titles(read()) == {'root': 'Renamed', 'tip': 'New tip'}


def test_live_listing_changes_are_read_from_one_snapshot(backend, scope_a, monkeypatch):
    store = backend.open(scope_a)
    holder = store.holder()
    store.sessions.create(NewSession(session_id='root', source='cli'))
    store.sessions.set_title('root', 'Original')
    original = type(holder)._read_ctx
    committed = []

    with closing(sqlite3.connect(holder.db_path)) as writer:
        def change_while_reading(sql):
            if not committed and 's.source' in sql and sql.lstrip().upper().startswith('SELECT'):
                with writer:
                    writer.execute("UPDATE sessions SET title = 'New title' WHERE id = 'root'")
                    writer.execute("INSERT INTO session_admissions (admission_id, request_id, principal_id, target_session_id, "
                                   "lineage_json, payload_json, payload_digest, intent, status) "
                                   "VALUES ('admission', 'request', 'owner', 'root', '[]', '{}', '', 'queue', 'queued')")
                committed.append(True)

        @contextmanager
        def traced(self, *args, **kwargs):
            with original(self, *args, **kwargs) as conn:
                conn.set_trace_callback(change_while_reading)
                try:
                    yield conn
                finally:
                    conn.set_trace_callback(None)

        with monkeypatch.context() as patch:
            patch.setattr(type(holder), '_read_ctx', traced)
            first = store.sessions.live_listing_facts(['root'])
        assert committed
        assert first.rows['root'].title == 'Original'
        assert not first.pending
        changed = store.sessions.live_listing_facts(['root'])
        assert changed.rows['root'].title == 'New title'
        assert changed.pending['root'][0].admission_id == 'admission'


def test_live_listing_serves_pending_rows_larger_than_the_sqlite_scalar_limit(backend, scope_a, monkeypatch):
    store = backend.open(scope_a)
    holder = store.holder()
    store.sessions.create(NewSession(session_id='root', source='cli'))
    admissions = [f'large-admission-{i:04}-' + 'x' * 80 for i in range(300)]
    holder._execute_write(lambda conn: conn.executemany(
        "INSERT INTO session_admissions (admission_id, request_id, principal_id, target_session_id, lineage_json, "
        "payload_json, payload_digest, intent, status) VALUES (?, ?, 'owner', 'root', '[]', '{}', '', 'queue', 'queued')",
        [(admission_id, admission_id) for admission_id in admissions],
    ))
    original = type(holder)._read_ctx

    @contextmanager
    def limited(self, *args, **kwargs):
        with original(self, *args, **kwargs) as conn:
            previous = conn.setlimit(sqlite3.SQLITE_LIMIT_LENGTH, 16_384)
            try:
                yield conn
            finally:
                conn.setlimit(sqlite3.SQLITE_LIMIT_LENGTH, previous)

    monkeypatch.setattr(type(holder), '_read_ctx', limited)
    facts = store.sessions.live_listing_facts(['root'])
    assert [ref.admission_id for ref in facts.pending['root']] == admissions


def test_live_listing_does_not_retain_oversized_ids_or_rows(backend, scope_a, monkeypatch):
    store = backend.open(scope_a)
    holder = store.holder()
    ids = ['x' * 150_000, 'root']
    store.sessions.create(NewSession(session_id='root', source='cli'))
    large_value = bytes(150_000)
    holder._execute_write(lambda conn: conn.execute('UPDATE sessions SET ended_at = ? WHERE id = ?', (large_value, 'root')))
    read = store.sessions.live_listing_facts
    with _selects(holder, monkeypatch) as oversized:
        assert read(ids).rows['root'].ended_at == large_value
        assert read(ids).rows['root'].ended_at == large_value
        assert read(['root']).rows['root'].ended_at == large_value
        assert read(['root']).rows['root'].ended_at == large_value
    assert sum('s.source' in sql for sql in oversized) == 4
    assert all('session_row_revisions' not in sql for sql in oversized[:4])


def test_live_listing_bypasses_the_probe_for_oversized_receipt_targets(backend, scope_a, monkeypatch):
    store = backend.open(scope_a)
    holder = store.holder()
    ids = [f'root-{i}' for i in range(4)]
    target = 't' * 10_000

    def seed(conn):
        conn.executemany("INSERT INTO sessions(id, source, started_at, ended_at) VALUES (?, 'cli', 1, 2)",
                         [(sid,) for sid in [*ids, target]])
        conn.executemany('INSERT INTO state_meta(key, value) VALUES (?, ?)',
                         [(f'gateway.local_policy.v1:{sid}', '{"entry":{"session_id":"' + target + '"}}') for sid in ids])

    holder._execute_write(seed)
    assert all(r.target_ended_at == 2 for r in store.sessions.live_listing_facts(ids).rows.values())
    with _selects(holder, monkeypatch) as statements:
        assert all(r.target_ended_at == 2 for r in store.sessions.live_listing_facts(ids).rows.values())
    assert len(statements) == 3
    assert 'session_admissions' in statements[1]
