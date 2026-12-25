"""``subagent.list`` and ``process.list`` page the chat's finished subagents and retained command receipts.

A chat can own well over a thousand finished subagents; the roster used to return all of them on every poll, and
the walk that found them read every row on the lineage. Now ``finished`` is one page, newest first, ordered by
``(ended_at, id)`` descending, with the total and an opaque keyset cursor. A cursor never shifts when new rows
finish between fetches, and one that does not decode (or belongs to another chat or list) is refused.
"""
import asyncio
import json
import os
import time

import pytest

from gateway.session_authorities import owner_scope
from gateway.session_persistence import authority_persistence
from tests.fixtures.storage_seed import seed_session
from tests.gateway.test_session_subagent_finished_roster import _child, _receipt, _two_chats

BIG = 2000
# The loop must never stall for longer than this while a roster of BIG finished subagents is read. A page read is
# a few indexed queries off the loop; the unbounded walk this replaced stalled it for seconds.
LOOP_STALL_BOUND = 0.25


def _bulk(store, parent, count, prefix='bulk'):
    for index in range(count):
        seed_session(store, f'{prefix}-{index}', 'subagent', parent_session_id=parent, model='m-1',
                     model_config={'_delegate_from': parent, '_subagent_id': f'sa-0-{prefix}-{index}',
                                   '_delegate_goal': f'GOAL {prefix} {index}'}, end_reason='agent_close')


def _expected(store, ids):
    """The ids ordered the way a page is: ``ended_at`` then id, both descending."""
    rows = [(store.sessions.get(i).ended_at, str(i)) for i in ids]
    return [i for _, i in sorted(rows, reverse=True)]


async def _list(connection, session_id, method='subagent.list', **params):
    reply = await connection.dispatch({'id': 1, 'method': method, 'params': {'session_id': session_id, **params}})
    return reply


async def _drain(connection, session_id, limit, between=None):
    """Every finished row of the chat, page by page; *between* runs after each page."""
    seen, cursor, pages = [], None, 0
    while True:
        params = {'finished_limit': limit, **({'finished_after': cursor} if cursor else {})}
        reply = await _list(connection, session_id, **params)
        result = reply.get('result')
        assert result is not None, reply
        seen.extend(row['child_session_id'] for row in result['finished'])
        pages += 1
        if between:
            between(pages)
        cursor = result['finished_next']
        if not cursor:
            return seen, pages
        assert pages < 500, 'the cursor never ends'


@pytest.mark.asyncio
async def test_finished_page_reads_each_session_once_without_prompts(tmp_path, monkeypatch):
    from gateway.session_finished_subagents import finished_subagents

    async with _two_chats(tmp_path, monkeypatch) as (_, authority, _, _, mine_sid, _):
        store = authority_persistence(authority)
        _bulk(store, mine_sid, 5)
        reads, batches = [], []
        get, many = store.sessions.get, store.sessions.get_compact_many

        def counted(sid, *, compact=False):
            reads.append((sid, compact))
            return get(sid, compact=compact)

        def batched(ids, *, with_parents=False):
            found = many(ids, with_parents=with_parents)
            batches.append(set(found))
            return found

        monkeypatch.setattr(store.sessions, 'get', counted)
        monkeypatch.setattr(store.sessions, 'get_compact_many', batched)
        rows, total, _ = finished_subagents(store, [mine_sid], set(), scope=mine_sid)
        assert len(rows) == total == 5
        assert reads == [] and len(batches) == 1 and len(batches[0]) == 6


@pytest.mark.asyncio
async def test_a_page_of_2000_finished_subagents_has_a_cursor_and_does_not_stall_the_loop(tmp_path, monkeypatch):
    async with _two_chats(tmp_path, monkeypatch) as (connection, authority, mine, other, mine_sid, other_sid):
        store = authority_persistence(authority)
        _bulk(store, mine_sid, BIG)
        _bulk(store, other_sid, 30, prefix='other')

        stalls, tick = [], [time.monotonic()]

        async def ticker():
            while True:
                await asyncio.sleep(0.01)
                now = time.monotonic()
                stalls.append(now - tick[0])
                tick[0] = now

        task = asyncio.create_task(ticker())
        await _list(connection, other.session_id)  # first use of the handler imports its modules: not data-size
        await asyncio.sleep(0.05)
        stalls.clear()
        try:
            tick[0] = time.monotonic()
            reply = await _list(connection, mine.session_id, finished_limit=50)
            stalls.append(time.monotonic() - tick[0])  # a stall still running when the reply came
            worst_one_page = max(stalls)
            seen, _ = await _drain(connection, mine.session_id, 50)
            stalls.append(time.monotonic() - tick[0])
        finally:
            task.cancel()
        result = reply['result']
        assert len(result['finished']) == 50, len(result['finished'])
        assert result['finished_total'] == BIG
        assert result['finished_next']
        assert all(row['goal'].startswith('GOAL bulk ') for row in result['finished'])
        assert len(seen) == BIG and len(set(seen)) == BIG
        assert seen == _expected(store, seen)
        assert max(stalls) < LOOP_STALL_BOUND, (max(stalls), worst_one_page)


@pytest.mark.asyncio
async def test_the_default_page_is_bounded_and_a_limit_is_capped(tmp_path, monkeypatch):
    async with _two_chats(tmp_path, monkeypatch) as (connection, authority, mine, _other, mine_sid, _other_sid):
        _bulk(authority_persistence(authority), mine_sid, 260)
        default = (await _list(connection, mine.session_id))['result']
        assert len(default['finished']) == 50 and default['finished_total'] == 260
        capped = (await _list(connection, mine.session_id, finished_limit=100000))['result']
        assert len(capped['finished']) == 200 and capped['finished_next']


@pytest.mark.asyncio
async def test_rows_finishing_between_fetches_are_neither_repeated_nor_skipped(tmp_path, monkeypatch):
    async with _two_chats(tmp_path, monkeypatch) as (connection, authority, mine, _other, mine_sid, _other_sid):
        store = authority_persistence(authority)
        _bulk(store, mine_sid, 120)
        before = [row['child_session_id'] for row in (await _list(connection, mine.session_id, finished_limit=500))['result']['finished']]
        assert len(before) == 120
        added = []

        def finish_more(page):
            # New subagents end while the viewer is reading: they are newer than every cursor in use.
            time.sleep(0.01)
            _bulk(store, mine_sid, 3, prefix=f'late{page}')
            added.extend(f'late{page}-{i}' for i in range(3))

        seen, _ = await _drain(connection, mine.session_id, 25, between=finish_more)
        assert len(seen) == len(set(seen)), 'a row came twice'
        assert set(before) <= set(seen), 'a row was skipped'
        # The late rows are newer than the first page's head, so none can appear after the cursor moved past it.
        assert not set(added) & set(seen)


@pytest.mark.asyncio
async def test_a_bad_cursor_is_refused_cleanly(tmp_path, monkeypatch):
    async with _two_chats(tmp_path, monkeypatch) as (connection, authority, mine, other, mine_sid, other_sid):
        store = authority_persistence(authority)
        _bulk(store, mine_sid, 12)
        _bulk(store, other_sid, 12, prefix='other')
        theirs = (await _list(connection, other.session_id, finished_limit=5))['result']['finished_next']
        mine_cursor = (await _list(connection, mine.session_id, finished_limit=5))['result']['finished_next']
        assert theirs and mine_cursor
        for bad in ('garbage', '', 'e30', theirs, 12):
            reply = await _list(connection, mine.session_id, finished_after=bad, finished_limit=5)
            assert 'result' not in reply and 'invalid_cursor' in json.dumps(reply), (bad, reply)
        # A cursor of the other list (command receipts) is no subagent cursor either.
        reply = await _list(connection, mine.session_id, finished_after=mine_cursor, finished_limit=5, method='process.list')
        assert 'invalid_cursor' in json.dumps(reply), reply


@pytest.mark.asyncio
async def test_retained_command_receipts_are_paged_with_a_cursor(tmp_path, monkeypatch):
    async with _two_chats(tmp_path, monkeypatch) as (connection, authority, mine, other, mine_sid, other_sid):
        from hermes_constants import get_hermes_home
        home, route = get_hermes_home(), authority.sessions[mine.session_id].route
        base = time.time() - 3600
        for index in range(23):
            _receipt(home, f'proc_m{index:03d}', route, mine_sid, f'echo {index}', f'OUT{index}\n')
            os.utime(home / 'logs' / 'process-results' / f'proc_m{index:03d}.json', (base + index, base + index))
        _receipt(home, 'proc_other', authority.sessions[other.session_id].route, other_sid, 'echo no', 'NO\n')
        first = (await _list(connection, mine.session_id, method='process.list', finished_limit=10))['result']
        assert [r['session_id'] for r in first['processes']] == [f'proc_m{i:03d}' for i in range(22, 12, -1)]
        assert first['finished_total'] == 23 and first['finished_next']
        _receipt(home, 'proc_m999', route, mine_sid, 'echo late', 'LATE\n')  # finishes between pages
        ids, cursor = [r['session_id'] for r in first['processes']], first['finished_next']
        while cursor:
            page = (await _list(connection, mine.session_id, method='process.list', finished_limit=10,
                                finished_after=cursor))['result']
            ids += [r['session_id'] for r in page['processes']]
            cursor = page['finished_next']
        assert ids == [f'proc_m{i:03d}' for i in range(22, -1, -1)], ids
        # A later page carries receipts only: the live registry's rows came with the first page.
        assert all(i.startswith('proc_m') for i in ids)


@pytest.mark.asyncio
async def test_a_finished_subagent_with_no_stored_goal_is_titled_by_its_first_message(tmp_path, monkeypatch):
    from tests.fixtures.storage_seed import seed_messages
    async with _two_chats(tmp_path, monkeypatch) as (connection, authority, mine, _other, mine_sid, _other_sid):
        store = authority_persistence(authority)
        seed_session(store, 'c-nogoal', 'subagent', parent_session_id=mine_sid, model='m-1', end_reason='agent_close',
                     model_config={'_delegate_from': mine_sid, '_subagent_id': 'sa-0-nogoal'})
        seed_messages(store, 'c-nogoal', {'role': 'user', 'content': '\n  Port the scene mod to handheld mode.\nMore detail.'})
        seed_session(store, 'c-empty', 'subagent', parent_session_id=mine_sid, model='m-1', end_reason='agent_close',
                     model_config={'_delegate_from': mine_sid, '_subagent_id': 'sa-0-empty'})
        rows = {r['subagent_id']: r for r in (await _list(connection, mine.session_id))['result']['finished']}
        assert rows['sa-0-nogoal']['goal'] == 'Port the scene mod to handheld mode.', rows['sa-0-nogoal']
        assert rows['sa-0-empty']['goal'] == ''
