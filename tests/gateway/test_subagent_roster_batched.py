"""A repeated ``subagent.list`` poll of a chat with many finished subagents reads their sessions and ledger records in
a fixed number of statements, not two point reads per child, and serves the same roster an uncached read builds."""
import time
from contextlib import contextmanager

import pytest

from gateway.session_finished_subagents import finished_subagents
from gateway.session_persistence import authority_persistence
from persistence.sqlite._holder import StoreHolder
from persistence.sqlite.conversation._store.sessions import delete_session
from tests.fixtures.storage_seed import seed_session
from tests.gateway.test_session_subagent_finished_roster import _two_chats

COUNT = 100


def _bulk(store, parent, count):
    for index in range(count):
        seed_session(store, f'kid-{index}', 'subagent', parent_session_id=parent, model='m-1',
                     model_config={'_delegate_from': parent, '_subagent_id': f'sa-0-kid-{index}',
                                   '_delegate_goal': f'GOAL {index}'}, end_reason='agent_close')


@contextmanager
def _traced(monkeypatch):
    statements = []
    borrow = StoreHolder._read_ctx

    @contextmanager
    def traced(self, *args, **kwargs):
        with borrow(self, *args, **kwargs) as conn:
            conn.set_trace_callback(statements.append)
            try:
                yield conn
            finally:
                conn.set_trace_callback(None)

    with monkeypatch.context() as patch:
        patch.setattr(StoreHolder, '_read_ctx', traced)
        yield statements


async def _finished(connection, session_id):
    reply = await connection.dispatch({'id': 1, 'method': 'subagent.list',
                                       'params': {'session_id': session_id, 'finished_limit': 200}})
    result = reply.get('result')
    assert result is not None, reply
    return result['finished']


def _uncached(store, sid):
    return finished_subagents(store, [sid], set(), scope=sid, limit=200)[0]


def _reads(statements):
    return [sql for sql in statements if not sql.lstrip().upper().startswith(('PRAGMA', 'BEGIN', 'COMMIT', 'ROLLBACK'))]


@pytest.mark.asyncio
async def test_repeat_poll_after_an_unrelated_write_reads_in_a_fixed_number_of_statements(tmp_path, monkeypatch):
    async with _two_chats(tmp_path, monkeypatch) as (connection, authority, mine, _, mine_sid, _other):
        store = authority_persistence(authority)
        _bulk(store, mine_sid, COUNT)
        assert len(await _finished(connection, mine.session_id)) == COUNT
        seed_session(store, 'unrelated', 'cli')
        with _traced(monkeypatch) as statements:
            rows = await _finished(connection, mine.session_id)
        assert len(rows) == COUNT
        reads = _reads(statements)
        assert len(reads) <= 12, reads
        assert not any('resumable_subagents WHERE subagent_id=?' in sql for sql in reads), reads


@pytest.mark.asyncio
async def test_repeat_polls_with_no_child_change_skip_the_page_reads(tmp_path, monkeypatch):
    async with _two_chats(tmp_path, monkeypatch) as (connection, authority, mine, _, mine_sid, _other):
        store = authority_persistence(authority)
        _bulk(store, mine_sid, COUNT)
        assert len(await _finished(connection, mine.session_id)) == COUNT
        holder = store.sessions._store.holder()
        writes = [lambda index: seed_session(store, f'unrelated-{index}', 'cli'),
                  lambda index: holder._execute_write(lambda conn: conn.execute(
                      "UPDATE sessions SET title = ? WHERE id = 'kid-7'", (f'renamed {index}',)))]
        for index in range(4):
            writes[index % 2](index)
            with _traced(monkeypatch) as statements:
                rows = await _finished(connection, mine.session_id)
            assert rows == _uncached(store, mine_sid)
            reads = _reads(statements)
            assert len(reads) <= 5, reads
            assert not any('INDEXED BY idx_sessions_subagent_finished' in sql or 'FROM resumable_subagents WHERE' in sql
                           for sql in reads), reads


@pytest.mark.asyncio
async def test_roster_matches_the_uncached_read_as_children_finish_are_deleted_and_renamed(tmp_path, monkeypatch):
    async with _two_chats(tmp_path, monkeypatch) as (connection, authority, mine, _, mine_sid, _other):
        store = authority_persistence(authority)
        _bulk(store, mine_sid, 20)
        assert await _finished(connection, mine.session_id) == _uncached(store, mine_sid)

        seed_session(store, 'kid-late', 'subagent', parent_session_id=mine_sid, model='m-2',
                     model_config={'_delegate_from': mine_sid, '_subagent_id': 'sa-0-kid-late',
                                   '_delegate_goal': 'LATE'}, end_reason='interrupted')
        rows = await _finished(connection, mine.session_id)
        assert rows == _uncached(store, mine_sid)
        assert {r['subagent_id']: r['status'] for r in rows}['sa-0-kid-late'] == 'interrupted'

        holder = store.sessions._store.holder()
        delete_session(holder, 'kid-3', media_root=str(tmp_path), purge=True)
        rows = await _finished(connection, mine.session_id)
        assert 'kid-3' not in {r['child_session_id'] for r in rows}
        assert rows == _uncached(store, mine_sid)
        delete_session(holder, 'kid-4', media_root=str(tmp_path))
        rows = await _finished(connection, mine.session_id)
        assert rows == _uncached(store, mine_sid)

        holder._execute_write(lambda conn: conn.execute(
            "UPDATE sessions SET title = 'renamed', model = 'm-9' WHERE id = 'kid-5'"))
        rows = await _finished(connection, mine.session_id)
        assert rows == _uncached(store, mine_sid)
        assert {r['child_session_id']: r['model'] for r in rows}['kid-5'] == 'm-9'

        seed_session(store, 'kid-open', 'subagent', parent_session_id=mine_sid, model='m-1',
                     model_config={'_delegate_from': mine_sid, '_subagent_id': 'sa-0-kid-open'})
        rows = await _finished(connection, mine.session_id)
        assert rows == _uncached(store, mine_sid)
        assert {r['subagent_id']: r['status'] for r in rows}['sa-0-kid-open'] == 'unknown'
        holder._execute_write(lambda conn: conn.execute(
            "UPDATE sessions SET ended_at = started_at + 5, end_reason = 'agent_close', tool_call_count = 3"
            " WHERE id = 'kid-open'"))
        rows = await _finished(connection, mine.session_id)
        assert rows == _uncached(store, mine_sid)
        assert {r['subagent_id']: (r['status'], r['tool_count']) for r in rows}['sa-0-kid-open'] == ('completed', 3)

        seed_session(store, 'grandkid', 'subagent', parent_session_id='kid-6', model='m-1',
                     model_config={'_delegate_from': 'kid-6', '_subagent_id': 'sa-0-grandkid',
                                   '_delegate_goal': 'NESTED'}, end_reason='agent_close')
        rows = await _finished(connection, mine.session_id)
        assert rows == _uncached(store, mine_sid)
        assert {r['subagent_id']: r['parent_id'] for r in rows}['sa-0-grandkid'] == 'sa-0-kid-6'


@pytest.mark.asyncio
async def test_a_ledger_outcome_change_reaches_the_roster(tmp_path, monkeypatch):
    async with _two_chats(tmp_path, monkeypatch) as (connection, authority, mine, _, mine_sid, _other):
        store = authority_persistence(authority)
        _bulk(store, mine_sid, 3)
        first = await _finished(connection, mine.session_id)
        assert {r['status'] for r in first} == {'completed'}
        holder = store.sessions._store.holder()
        holder._execute_write(lambda conn: conn.execute(
            "INSERT INTO resumable_subagents (subagent_id, state, pinned, record_json, created_at, updated_at) "
            "VALUES ('sa-0-kid-1', 'expired', 0, '{\"outcome\": \"failed\", \"failure_reason\": \"boom\"}', 1, 1)"))
        rows = await _finished(connection, mine.session_id)
        assert rows == _uncached(store, mine_sid)
        failed = {r['subagent_id']: r for r in rows}['sa-0-kid-1']
        assert (failed['status'], failed['failure_reason']) == ('failed', 'boom')
        holder._execute_write(lambda conn: conn.execute(
            "UPDATE resumable_subagents SET stop_cause = 'user', record_json = '{\"outcome\": \"stopped\"}'"
            " WHERE subagent_id = 'sa-0-kid-1'"))
        rows = await _finished(connection, mine.session_id)
        assert rows == _uncached(store, mine_sid)
        stopped = {r['subagent_id']: r for r in rows}['sa-0-kid-1']
        assert (stopped['status'], stopped['stop_cause']) == ('stopped', 'user')
        holder._execute_write(lambda conn: conn.execute("DELETE FROM resumable_subagents"))
        rows = await _finished(connection, mine.session_id)
        assert rows == _uncached(store, mine_sid)
        assert {r['status'] for r in rows} == {'completed'}


@pytest.mark.asyncio
async def test_paired_timing_of_a_repeat_poll_after_an_unrelated_write(tmp_path, monkeypatch):
    async with _two_chats(tmp_path, monkeypatch) as (connection, authority, mine, _, mine_sid, _other):
        store = authority_persistence(authority)
        _bulk(store, mine_sid, COUNT)
        await _finished(connection, mine.session_id)
        polled, direct = [], []
        for index in range(5):
            seed_session(store, f'unrelated-{index}', 'cli')
            started = time.perf_counter()
            await _finished(connection, mine.session_id)
            polled.append(time.perf_counter() - started)
            started = time.perf_counter()
            _uncached(store, mine_sid)
            direct.append(time.perf_counter() - started)
        print(f'repeat poll median {sorted(polled)[2] * 1000:.1f} ms, cold read median {sorted(direct)[2] * 1000:.1f} ms')
