import random
import sqlite3
from concurrent.futures import ThreadPoolExecutor
from contextlib import closing

import pytest

from persistence.sqlite._holder import StoreHolder
from persistence.sqlite.conversation._store import sessions
from persistence.sqlite.conversation._store.core import _session_row_dict


@pytest.fixture
def store(tmp_path):
    with StoreHolder(tmp_path / 'state.db') as holder:
        holder._write_sql('INSERT INTO system_prompts(hash,prompt) VALUES (?,?)',
                          [('p', 'prompt' * 5000), ('t', 'tools')], many=True)
        holder._write_sql("INSERT INTO sessions(id,source,started_at,system_prompt_hash,tool_names) "
                          "VALUES (?, 'cli', 1, 'p', 't')", [('watched',), ('busy',)], many=True)
        yield holder


@pytest.mark.parametrize('readonly', [False, True])
def test_warm_reads_skip_materializing_session_rows_amid_other_writes(store, monkeypatch, readonly, request):
    if readonly:
        store = StoreHolder(store.db_path, read_only=True)
        request.addfinalizer(store.close)
    expected = {compact: sessions.get_session(store, 'watched', compact=compact) for compact in (True, False)}
    reads = []
    read = store._read_one

    def trace(sql, params=()):
        reads.append(sql)
        return read(sql, params)

    def write(i):
        with closing(sqlite3.connect(store.db_path)) as writer, writer:
            writer.execute("INSERT OR IGNORE INTO system_prompts VALUES ('p', 'ignored')")
            writer.execute("UPDATE sessions SET tool_call_count=? WHERE id='busy'", (i,))
            writer.execute("INSERT INTO messages(session_id,role,timestamp) VALUES ('busy','assistant',?)", (i,))

    monkeypatch.setattr(store, '_read_one', trace)
    with ThreadPoolExecutor(1) as pool:
        for i in range(32):
            pool.submit(write, i).result(timeout=5)
            for compact, row in expected.items():
                actual = sessions.get_session(store, 'watched', compact=compact)
                assert actual == row
                actual['title'] = 'private edit'
    loads = sum('s.*' in sql for sql in reads)
    print(f'session get: {len(reads) / 64:.2f} SQL/poll; {loads}/64 full loads')
    assert len(reads) == 64 and loads == 0


def test_prompt_change_only_reloads_the_resolved_projection(store, monkeypatch):
    loads = []
    decode = sessions._session_row_dict

    def observe(row):
        loads.append(row['id'])
        return decode(row)

    monkeypatch.setattr(sessions, '_session_row_dict', observe)
    for compact in (True, False):
        sessions.get_session(store, 'watched', compact=compact)
    with closing(sqlite3.connect(store.db_path)) as writer, writer:
        writer.execute("UPDATE system_prompts SET prompt='new tools' WHERE hash='t'")
    assert sessions.get_session(store, 'watched', compact=True)['tool_names'] == 't'
    assert sessions.get_session(store, 'watched')['tool_names'] == 'new tools'
    assert len(loads) == 3


def test_cached_row_observes_reader_snapshot_and_pending_activity(store, monkeypatch):
    first = sessions.get_session(store, 'watched')
    with store.transcript_read_snapshot() as snapshot:
        if not snapshot.pinned:
            pytest.skip('requires a WAL reader')
        assert sessions.get_session(store, 'watched') == first
        with closing(sqlite3.connect(store.db_path)) as writer, writer:
            writer.execute("UPDATE sessions SET title='changed' WHERE id='watched'")
        with ThreadPoolExecutor(1) as pool:
            assert pool.submit(sessions.get_session, store, 'watched').result(timeout=5)['title'] == 'changed'
        assert sessions.get_session(store, 'watched') == first
    assert sessions.get_session(store, 'watched')['title'] == 'changed'
    with monkeypatch.context() as patch:
        patch.setattr(store._activity_stamps, 'pending', lambda _: (555.0, 'pending', 'unknown'))
        assert sessions.get_session(store, 'watched')['last_activity_description'] == 'pending'
    assert sessions.get_session(store, 'watched')['last_activity_description'] is None


def test_read_only_store_before_revision_migration(store):
    with closing(sqlite3.connect(store.db_path)) as writer:
        writer.execute('DROP TABLE session_row_revisions')
        with StoreHolder(store.db_path, read_only=True) as reader:
            assert sessions.get_session(reader, 'watched')['tool_names'] == 'tools'


def test_reader_during_partial_revision_migration_does_not_cache(store):
    with closing(sqlite3.connect(store.db_path, isolation_level=None)) as writer:
        writer.execute('DROP TRIGGER session_row_revision_update')
        with StoreHolder(store.db_path, read_only=True) as reader:
            assert sessions.get_session(reader, 'watched')['title'] is None
            writer.execute("UPDATE sessions SET title='changed' WHERE id='watched'")
            assert sessions.get_session(reader, 'watched')['title'] == 'changed'


def test_missing_and_replaced_rows_do_not_reuse_the_previous_session(store):
    def get():
        return sessions.get_session(store, 'watched')

    assert get()['tool_names'] == 'tools'
    with closing(sqlite3.connect(store.db_path, isolation_level=None)) as writer:
        writer.execute("INSERT OR REPLACE INTO system_prompts(rowid,hash,prompt) "
                       "SELECT rowid,'different','new' FROM system_prompts WHERE hash='t'")
        assert get()['tool_names'] == 't'
        writer.execute("UPDATE sessions SET id='moved' WHERE id='watched'")
        assert get() is None
        writer.execute("INSERT INTO sessions(id,source,started_at,title) VALUES('watched','cli',42,'fresh')")
        assert get()['title'] == 'fresh'
        writer.execute("INSERT OR REPLACE INTO sessions(id,source,started_at,title) VALUES('other','cli',43,'fresh')")
        assert get() is None
        writer.execute("UPDATE sessions SET id='watched' WHERE id='other'")
        assert get()['started_at'] == 43


def test_oversize_session_is_returned_but_not_retained(store):
    value = 'a' * 600_000
    store._write_sql("UPDATE sessions SET model_config=? WHERE id='watched'", (value,))
    assert sessions.get_session(store, 'watched')['model_config'] == value
    assert store._session_rows.get(('watched', False)) is None


def _direct(conn, compact):
    extra = '' if compact else (', COALESCE(p.prompt,s.system_prompt) AS _system_prompt_resolved, '
                                'COALESCE(t.prompt,s.tool_names) AS _tool_names_resolved')
    row = conn.execute(f'SELECT s.*{extra} FROM sessions s LEFT JOIN system_prompts p ON p.hash=s.system_prompt_hash '
                       "LEFT JOIN system_prompts t ON t.hash=s.tool_names WHERE s.id='watched' "
                       "AND NOT EXISTS (SELECT 1 FROM state_meta WHERE key='gateway.trash.v1.watched')").fetchone()
    return _session_row_dict(row) if row else None


def test_session_cache_tracks_external_commits_and_rollback(store):
    rng = random.Random(292)
    statements = [
        "UPDATE sessions SET model_config=json_object('_reset_from',cast(? AS text)) WHERE id='watched'",
        "UPDATE sessions SET last_activity_at=? WHERE id='watched'",
        "UPDATE sessions SET input_tokens=? WHERE id='watched'",
        "UPDATE sessions SET input_tokens=? WHERE id='busy'",
        "UPDATE sessions SET system_prompt_hash=NULL,system_prompt=? WHERE id='watched'",
        "UPDATE sessions SET system_prompt_hash='p',tool_names='t' WHERE id='watched' AND ?>0",
        "INSERT OR REPLACE INTO system_prompts(hash,prompt) VALUES ('p',?)",
        "UPDATE system_prompts SET prompt=? WHERE hash='t'",
        "DELETE FROM system_prompts WHERE hash='t' AND ?>0",
        "INSERT OR REPLACE INTO system_prompts(hash,prompt) VALUES ('t',?)",
        "INSERT OR REPLACE INTO state_meta(key,value) VALUES ('gateway.trash.v1.watched',?)",
        "DELETE FROM state_meta WHERE key='gateway.trash.v1.watched' AND ?>0",
        "INSERT OR REPLACE INTO sessions(id,source,started_at,system_prompt_hash,tool_names) "
        "VALUES ('watched','cli',?,'p','t')",
        "DELETE FROM sessions WHERE id='watched' AND ?>0",
    ]
    with closing(sqlite3.connect(store.db_path)) as writer:
        writer.row_factory = sqlite3.Row
        for i, sql in enumerate(statements + rng.choices(statements, k=250), 1):
            writer.execute(sql, (i,))
            if i > len(statements) and rng.randrange(5) == 0:
                writer.rollback()
            else:
                writer.commit()
            for compact in (True, False):
                assert sessions.get_session(store, 'watched', compact=compact) == _direct(writer, compact), (i, sql)
