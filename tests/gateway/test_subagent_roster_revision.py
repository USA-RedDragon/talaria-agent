import json
import sqlite3
import time
from types import SimpleNamespace

import pytest

from gateway.session_ancillary import _finished_roster
from gateway.session_finished_subagents import finished_subagents
from persistence.core.identity import SessionId
from persistence_assembly import open_persistence, profile_scope
from tests.fixtures.storage_holder import raw_holder
from tests.fixtures.storage_seed import seed_messages, seed_session
from tests.gateway.test_subagent_roster_batched import _reads, _traced


@pytest.fixture
def roster_store(tmp_path):
    with open_persistence(profile_scope(home=tmp_path)) as store:
        yield store, SimpleNamespace(persistence=store)


def _child(store, parent, child, *, ended=True):
    seed_session(store, child, 'subagent', parent_session_id=parent, model='stub',
                 model_config={'_delegate_from': parent, '_subagent_id': f'sa-{child}', '_delegate_goal': child},
                 end_reason='agent_close' if ended else None)


def _poll(authority, parent):
    return _finished_roster(authority, parent, [], {'finished_limit': 100})


def test_finished_roster_reuses_per_parent_revision_without_walking_children(roster_store, monkeypatch):
    store, authority = roster_store
    parents = {f'parent-{i}': 100 if i < 12 else 12 if i < 24 else 11 for i in range(60)}
    assert sum(parents.values()) + len(parents) == 1800
    for parent, count in parents.items():
        seed_session(store, parent, 'cli')
        for index in range(count):
            _child(store, parent, f'{parent}-child-{index}')

    expected = {parent: _poll(authority, parent) for parent in parents}
    assert {parent: result['finished_total'] for parent, result in expected.items()} == parents
    tokens = {parent: store.lineage.delegate_finished_token([SessionId(parent)]) for parent in parents}
    samples = {}
    for label, poll in (
        ('token', lambda parent: store.lineage.delegate_finished_token([SessionId(parent)])),
        ('roster', lambda parent: _poll(authority, parent)),
    ):
        data = tokens if label == 'token' else expected
        with _traced(monkeypatch) as statements:
            started = time.thread_time_ns()
            for _ in range(100):
                for parent in parents:
                    result = poll(parent)
            cpu = (time.thread_time_ns() - started) / 6000 / 1000
        assert result == data[parent]
        reads = _reads(statements)
        reads_per_poll = len(reads) / 6000
        print(f'{label}: {reads_per_poll:.2f} SQL statements/poll, {cpu:.1f} us thread CPU/poll')
        samples[label] = (reads_per_poll, cpu)
        assert all(poll(parent) == data[parent] for parent in parents)

    assert samples['token'][0] <= 1 and samples['token'][1] < 120, samples
    assert samples['roster'][0] <= 2 and samples['roster'][1] < 220, samples


def test_finished_roster_reuses_compact_reads_across_page_shapes(roster_store, monkeypatch):
    store, authority = roster_store
    workload = []
    ledger = []
    for index in range(60):
        parent = f'parent-{index}'
        seed_session(store, parent, 'cli')
        active = f'{parent}-active'
        _child(store, parent, active, ended=False)
        for item in range(28):
            child = f'{parent}-child-{item}'
            _child(store, parent, child)
            ledger.append((f'sa-{child}', 'expired', 0, '{"outcome":"completed"}', 1, 1))
        rows = [{'subagent_id': f'sa-{active}', 'status': 'running'}]
        workload.append((parent, rows))
    ledger.extend((f'sa-unrelated-{index}', 'expired', 0, '{"outcome":"completed"}', 1, 1)
                  for index in range(20_000 - len(ledger)))
    raw_holder(store)._execute_write(lambda conn: conn.executemany(
        'INSERT INTO resumable_subagents (subagent_id, state, pinned, record_json, created_at, updated_at) '
        'VALUES (?, ?, ?, ?, ?, ?)', ledger))

    cases = []
    for parent, rows in workload:
        active = {rows[0]['subagent_id']}
        warm = {'finished_limit': 28}
        assert _finished_roster(authority, parent, rows, warm)['finished_total'] == 28
        _, _, cursor = finished_subagents(store, [parent], active, scope=parent, limit=2)
        for limit, after in ((18, None), (24, None), (24, cursor)):
            expected = finished_subagents(store, [parent], active, scope=parent, limit=limit, after=after)
            cases.append((parent, rows, {'finished_limit': limit, 'finished_after': after}, expected))

    count = 3 * len(cases)
    with _traced(monkeypatch) as statements:
        started = time.thread_time_ns()
        actual = [_finished_roster(authority, parent, rows, params)
                  for _ in range(3) for parent, rows, params, _ in cases]
        cpu_us = (time.thread_time_ns() - started) / count / 1000
    reads = _reads(statements)
    compact_reads = sum('SELECT s.* FROM sessions s WHERE' in sql for sql in reads)
    print(f'varied roster pages: {len(reads) / count:.2f} SQL statements/poll, '
          f'{compact_reads / count:.2f} compact reads/poll, {cpu_us:.1f} us thread CPU/poll')
    assert [(result['finished'], result['finished_total'], result['finished_next']) for result in actual] == [
        expected for _, _, _, expected in cases] * 3
    assert [result['subagents'] for result in actual] == [rows for _, rows, _, _ in cases] * 3
    assert compact_reads == 0 and cpu_us < 1400, (compact_reads, cpu_us)

    parent, rows = workload[0]
    _finished_roster(authority, parent, rows, {'finished_limit': 28})['finished'][0]['model'] = 'local edit'
    assert _finished_roster(authority, parent, rows, {'finished_limit': 27})['finished'][0]['model'] == 'stub'
    child = actual[0]['finished'][0]['child_session_id']
    with sqlite3.connect(raw_holder(store).db_path) as writer:
        writer.execute('UPDATE sessions SET model = ? WHERE id = ?', ('updated model', child))
    updated = _finished_roster(authority, parent, rows, {'finished_limit': 26})
    assert updated['finished'][0]['model'] == 'updated model'
    assert (updated['finished'], updated['finished_total'], updated['finished_next']) == finished_subagents(
        store, [parent], {rows[0]['subagent_id']}, scope=parent, limit=26)


def test_finished_roster_does_not_mix_generations_without_a_reader(roster_store, monkeypatch):
    store, authority = roster_store
    seed_session(store, 'parent', 'cli')
    for child in ('child-1', 'child-2'):
        _child(store, 'parent', child)
    assert len(_finished_roster(authority, 'parent', [], {'finished_limit': 1})['finished']) == 1

    holder = raw_holder(store)
    monkeypatch.setattr(holder, '_checkout_read_conn', lambda: None)
    compact = type(store.sessions).get_compact_many

    def write_then_read(repo, ids, **kwargs):
        with sqlite3.connect(holder.db_path) as writer:
            writer.execute("UPDATE sessions SET model = 'updated' WHERE source = 'subagent'")
        return compact(repo, ids, **kwargs)

    monkeypatch.setattr(type(store.sessions), 'get_compact_many', write_then_read)
    rows = _finished_roster(authority, 'parent', [], {'finished_limit': 2})['finished']
    assert [row['model'] for row in rows] == ['updated', 'updated']


def test_finished_rows_cache_byte_limit_includes_ancestor_ids():
    from gateway.session_finished_subagents import FinishedRowsCache

    revision = ('parent', ('parent',), (object(), (('ancestor-' + 'x' * (16 * 1024 * 1024), 1),)))
    cache = FinishedRowsCache()
    loads = []

    def load(tips):
        loads.append(tips)
        return dict.fromkeys(tips)

    assert cache.read(revision, lambda: True, ['child'], load) == {'child': None}
    assert cache.read(revision, lambda: True, ['child'], load) == {'child': None}
    assert loads == [['child'], ['child']]


def test_finished_revision_and_page_follow_child_mutations(roster_store):
    store, authority = roster_store
    parent, other, child = map(SessionId, ('parent', 'other', 'child'))
    seed_session(store, parent, 'cli')
    seed_session(store, other, 'cli')
    _child(store, parent, child, ended=False)
    _child(store, other, 'other-child')
    token = store.lineage.delegate_finished_token
    other_token, other_page = token([other]), _poll(authority, other)

    def check(*, status=None, goal=child):
        current = token([parent])
        assert token([parent]) == current
        assert token([other]) == other_token
        assert _poll(authority, other) == other_page
        cached = _poll(authority, parent)
        direct = finished_subagents(store, [parent], set(), scope=parent, limit=100)
        assert (cached['finished'], cached['finished_total'], cached['finished_next']) == direct
        rows = cached['finished']
        assert [(row['child_session_id'], row['status'], row['goal']) for row in rows] == (
            [(child, status, goal)] if status is not None else [])
        return current

    first = check(status='unknown')
    seed_session(store, 'unrelated', 'cli')
    assert check(status='unknown') == first
    store.sessions.end(child, 'agent_close')
    ended = check(status='completed')
    assert ended != first
    raw_holder(store)._execute_write(lambda conn: conn.execute(
        "UPDATE sessions SET model_config = json_set(model_config, '$._delegate_goal', ?) WHERE id = ?",
        ('renamed', child)))
    renamed = check(status='completed', goal='renamed')
    assert renamed != ended
    assert store.sessions.set_title(child, 'session title')
    assert check(status='completed', goal='renamed') == renamed
    store.sessions.reopen(child)
    resumed = check(status='unknown', goal='renamed')
    assert resumed != renamed
    raw_holder(store)._execute_write(lambda conn: conn.execute("DELETE FROM sessions WHERE id = ?", (child,)))
    assert check() != resumed


def test_finished_revision_covers_external_ancestry_brief_and_trash_writes(roster_store):
    store, authority = roster_store
    for chat in ('owner', 'other'):
        seed_session(store, chat, 'cli')
    _child(store, 'other', 'physical-parent')
    seed_session(store, 'child', 'subagent', parent_session_id='physical-parent',
                 model_config={'_delegate_from': 'owner', '_subagent_id': 'sa-child', '_delegate_goal': '  '},
                 end_reason='agent_close')
    seed_messages(store, 'child', {'role': 'user', 'content': 'original brief'})
    token = store.lineage.delegate_finished_token

    def check(owner, expected):
        cached = _poll(authority, owner)
        direct = finished_subagents(store, [owner], set(), scope=owner, limit=100)
        assert (cached['finished'], cached['finished_total'], cached['finished_next']) == direct
        assert [(row['child_session_id'], row['parent_id'], row['goal']) for row in cached['finished']] == expected
        return token([SessionId(owner)])

    original = check('owner', [('child', 'sa-physical-parent', 'original brief')])
    with sqlite3.connect(raw_holder(store).db_path) as writer:
        writer.execute("UPDATE messages SET content = 'edited brief' WHERE session_id = 'child'")
        writer.commit()
        edited = check('owner', [('child', 'sa-physical-parent', 'edited brief')])
        assert edited != original
        writer.execute("UPDATE sessions SET model_config = json_set(model_config, '$._subagent_id', 'sa-new')"
                       " WHERE id = 'physical-parent'")
        writer.commit()
        assert check('owner', [('child', 'sa-new', 'edited brief')]) != edited
        writer.execute("INSERT INTO state_meta(key, value) VALUES ('gateway.trash.v1.child', '0')")
        writer.commit()
        assert check('owner', []) != edited
        writer.execute("DELETE FROM state_meta WHERE key = 'gateway.trash.v1.child'")
        writer.execute("UPDATE sessions SET model_config = json_set(model_config, '$._delegate_from', 'other')"
                       " WHERE id = 'child'")
        writer.commit()
        check('owner', [])
        check('other', [('child', 'sa-new', 'edited brief'), ('physical-parent', None, 'physical-parent')])


def test_finished_roster_does_not_cache_a_failed_brief_read(roster_store, monkeypatch):
    store, authority = roster_store
    seed_session(store, 'parent', 'cli')
    seed_session(store, 'child', 'subagent', parent_session_id='parent',
                 model_config={'_delegate_from': 'parent', '_subagent_id': 'sa-child'}, end_reason='agent_close')
    seed_messages(store, 'child', {'role': 'user', 'content': 'visible brief'})

    def failed_read(*args, **kwargs):
        raise OSError('synthetic read failure')

    with monkeypatch.context() as patch:
        patch.setattr(type(store.messages), 'read_transcript', failed_read)
        assert _poll(authority, 'parent')['finished'][0]['goal'] == ''
    assert _poll(authority, 'parent')['finished'][0]['goal'] == 'visible brief'


def test_finished_revision_tracks_implicit_replacements_and_duplicate_goal_keys(roster_store):
    store, authority = roster_store
    for parent in ('old', 'new'):
        seed_session(store, parent, 'cli')
    _child(store, 'old', 'child')
    _poll(authority, 'old')
    _poll(authority, 'new')
    with sqlite3.connect(raw_holder(store).db_path) as writer:
        writer.execute("INSERT OR REPLACE INTO sessions (id, source, started_at, parent_session_id, model_config) "
                       "SELECT id, source, started_at, 'new', json_set(model_config, '$._delegate_from', 'new') "
                       "FROM sessions WHERE id = 'child'")
        writer.commit()
        assert _poll(authority, 'old')['finished'] == []
        assert _poll(authority, 'new')['finished'][0]['goal'] == 'child'
        for goal in ('first visible', 'second visible', '\u2003'):
            config = '{"_delegate_from":"new","_subagent_id":"sa-child","_delegate_goal":"child","_delegate_goal":'
            writer.execute("UPDATE sessions SET model_config = ? WHERE id = 'child'", (config + json.dumps(goal) + '}',))
            writer.commit()
            if goal.strip():
                assert _poll(authority, 'new')['finished'][0]['goal'] == goal
        first, _ = seed_messages(store, 'child', {'role': 'user', 'content': 'first brief'},
                                 {'role': 'user', 'content': 'next brief'})
        assert _poll(authority, 'new')['finished'][0]['goal'] == 'first brief'
        writer.execute("INSERT OR REPLACE INTO messages (id, session_id, role, content, timestamp, active) "
                       "SELECT id, session_id, role, content, timestamp, 0 FROM messages WHERE id = ?", (first,))
        writer.commit()
        assert _poll(authority, 'new')['finished'][0]['goal'] == 'next brief'
        writer.execute("UPDATE sessions SET model_config = ? WHERE id = 'child'",
                       ('{"_delegate_from":"new","_subagent_id":"ignored","_subagent_id":"sa-child"}',))
        writer.commit()
        assert _poll(authority, 'new')['finished'][0]['status'] == 'unknown'
        writer.execute("INSERT INTO resumable_subagents (subagent_id, state, pinned, record_json, created_at, updated_at) "
                       "VALUES ('sa-child', 'expired', 0, '{\"outcome\":\"failed\"}', 1, 1)")
        writer.commit()
        assert _poll(authority, 'new')['finished'][0]['status'] == 'failed'


def test_finished_revision_covers_rowid_mutations(roster_store):
    store, authority = roster_store
    seed_session(store, 'parent', 'cli')
    seed_session(store, 'child', 'subagent', parent_session_id='parent',
                 model_config={'_delegate_from': 'parent', '_subagent_id': 'sa-child'}, end_reason='agent_close')
    first, _ = seed_messages(store, 'child', {'role': 'user', 'content': 'first brief'},
                             {'role': 'user', 'content': 'next brief'})
    assert _poll(authority, 'parent')['finished'][0]['goal'] == 'first brief'
    with sqlite3.connect(raw_holder(store).db_path) as writer:
        writer.execute("UPDATE messages SET rowid = rowid + 100 WHERE id = ?", (first,))
        writer.commit()
        assert _poll(authority, 'parent')['finished'][0]['goal'] == 'next brief'
        writer.execute("INSERT OR REPLACE INTO sessions (rowid, id, source, started_at) "
                       "SELECT rowid, 'replacement', 'cli', started_at FROM sessions WHERE id = 'child'")
        writer.commit()
        assert _poll(authority, 'parent')['finished'] == []


def test_finished_revision_covers_ledger_for_legacy_json(roster_store):
    store, authority = roster_store
    seed_session(store, 'parent', 'cli')
    _child(store, 'parent', 'compressed')
    with sqlite3.connect(raw_holder(store).db_path) as writer:
        writer.execute("UPDATE sessions SET end_reason = 'compression' WHERE id = 'compressed'")
        writer.execute("INSERT INTO sessions (id, source, started_at, parent_session_id, model_config) "
                       "VALUES ('child', 'subagent', 10, 'compressed', ?)",
                       ('{"_subagent_id":"sa-child","legacy":NaN}',))
        writer.commit()
        assert _poll(authority, 'parent')['finished'][0]['status'] == 'unknown'
        writer.execute("INSERT INTO resumable_subagents (subagent_id, state, pinned, record_json, created_at, updated_at) "
                       "VALUES ('sa-child', 'expired', 0, '{\"outcome\":\"failed\"}', 1, 1)")
        writer.commit()
        assert _poll(authority, 'parent')['finished'][0]['status'] == 'failed'


def test_finished_page_and_revision_share_the_read_snapshot(roster_store, monkeypatch):
    store, authority = roster_store
    seed_session(store, 'parent', 'cli')
    _child(store, 'parent', 'child', ended=False)
    original_token = type(store.lineage).delegate_finished_token

    def token_then_finish(repo, ids):
        result = original_token(repo, ids)
        with sqlite3.connect(raw_holder(store).db_path) as writer:
            writer.execute("UPDATE sessions SET ended_at = started_at + 1, end_reason = 'agent_close' WHERE id = 'child'")
        return result

    with monkeypatch.context() as patch:
        patch.setattr(type(store.lineage), 'delegate_finished_token', token_then_finish)
        assert _poll(authority, 'parent')['finished'][0]['status'] == 'unknown'
    assert _poll(authority, 'parent')['finished'][0]['status'] == 'completed'


def test_finished_revision_writes_do_not_scan_other_parents_children(roster_store):
    store, _ = roster_store
    seed_session(store, 'parent', 'cli')
    _child(store, 'parent', 'child')

    def steps():
        calls = []
        with sqlite3.connect(raw_holder(store).db_path) as writer:
            writer.set_progress_handler(lambda: calls.append(None) or 0, 10)
            writer.execute("UPDATE sessions SET model_config = json_set(model_config, '$._subagent_id', 'changed') "
                           "WHERE id = 'child'")
            writer.set_progress_handler(None, 0)
            writer.rollback()
        return len(calls) * 10

    small = steps()
    seed_session(store, 'other', 'cli')
    for index in range(500):
        _child(store, 'other', f'unrelated-{index}')
    large = steps()
    assert large <= small + 100, (small, large)
