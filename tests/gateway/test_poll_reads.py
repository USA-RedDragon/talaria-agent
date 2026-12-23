import pytest

from tests.fixtures.legacy_seed import append_message
from tests.gateway.test_session_list_deep_limit import _native
from tests.gateway.test_session_list_scale import _statements


async def rpc(client, method, sid='chat0000', **options):
    params = {'session_id': sid, **options} if sid else options
    reply = await client.dispatch({'id': 1, 'method': method, 'params': params})
    assert 'result' in reply, reply
    return reply['result']


@pytest.mark.asyncio
async def test_tail_replays_without_reads_and_follows_append(tmp_path, monkeypatch):
    store, client = await _native(tmp_path, monkeypatch, 2)
    try:
        async def page(sid='chat0000', **options):
            return await rpc(client, 'session.transcript', sid, limit=500, **options)

        for sid in ('chat0000', 'chat0001'):
            await rpc(client, 'session.resume', sid)
        initial = await page()
        cursor = initial['next_cursor']
        empty = await page(cursor=cursor)
        assert not empty['rows'] and not empty['reset']
        with monkeypatch.context() as mp, _statements(mp) as queries:
            assert await page(cursor=cursor) == empty
            assert await page() == initial
        assert not queries
        initial['rows'].clear()
        assert len((await page())['rows']) == 2
        assert 'chat0000' not in str((await page('chat0001'))['rows'])
        append_message(store.persistence, 'chat0000', 'assistant', 'new tail')
        delta = await page(cursor=cursor)
        assert not delta['reset'] and len(delta['rows']) == 1
        assert 'new tail' in str(delta['rows'])
        assert len((await page())['rows']) == 3
    finally:
        await client.close()
        store.close_all_db_handles()

@pytest.mark.asyncio
@pytest.mark.parametrize('kind', ['info', 'stored', 'live'])
async def test_poll_uses_generation_and_rechecks_title(tmp_path, monkeypatch, kind):
    store, client = await _native(tmp_path, monkeypatch, 3)
    try:
        await rpc(client, 'session.resume')
        sid = 'chat0001' if kind == 'stored' else 'chat0000'

        async def read():
            if kind == 'info':
                return await rpc(client, 'session.info', sid)
            page = await rpc(client, 'session.list', None, scope=kind, limit=20000, picker=True)
            return next(row for row in page['sessions'] if row['session_id'] == sid)

        first = await read()
        with monkeypatch.context() as mp, _statements(mp) as queries:
            assert await read() == first
        assert not queries
        store.persistence.sessions.set_title(sid, 'renamed')
        assert (await read())['title'] == 'renamed'
        if kind == 'stored':
            await rpc(client, 'session.resume', sid)
            page = await rpc(client, 'session.list', None, scope=kind, limit=20000, picker=True)
            assert all(row['session_id'] != sid for row in page['sessions'])
    finally:
        await client.close()
        store.close_all_db_handles()