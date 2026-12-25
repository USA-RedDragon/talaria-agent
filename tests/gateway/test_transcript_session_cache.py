import pytest

from persistence.conversation.messages import NewMessage
from tests.fixtures.legacy_seed import append_message
from tests.fixtures.storage_holder import raw_holder
from tests.gateway.test_poll_reads import rpc
from tests.gateway.test_session_list_deep_limit import _native
from tests.gateway.test_session_list_scale import _statements


def _forget(client):
    for name in ('_poll_cache', '_transcript_cache'):
        client.authority.__dict__.pop(name, None)


async def _page(client, sid, **options):
    return await rpc(client, 'session.transcript', sid, limit=500, **options)


async def _fresh(client, sid, **options):
    _forget(client)
    return await _page(client, sid, **options)


@pytest.mark.asyncio
async def test_a_repeat_read_survives_other_sessions_writes_with_one_statement(tmp_path, monkeypatch):
    store, client = await _native(tmp_path, monkeypatch, 3)
    db = store.persistence
    try:
        for sid in ('chat0000', 'chat0001', 'chat0002'):
            await rpc(client, 'session.resume', sid)
        for n in range(30):
            append_message(db, 'chat0000', 'user' if n % 2 else 'assistant', f'row {n} ' + 'x' * 400)
        first = await _page(client, 'chat0000')
        cursor = first['next_cursor']
        caught_up = await _page(client, 'chat0000', cursor=cursor)
        assert not caught_up['rows'] and not caught_up['reset']
        for n in range(3):
            append_message(db, 'chat0001', 'assistant', f'other {n}')
            with monkeypatch.context() as mp, _statements(mp) as queries:
                again = await _page(client, 'chat0000')
                polled = await _page(client, 'chat0000', cursor=cursor)
            assert len(queries) == 1, queries
            assert again == first and polled == caught_up
        assert await _fresh(client, 'chat0000') == first

        append_message(db, 'chat0000', 'assistant', 'new tail')
        delta = await _page(client, 'chat0000', cursor=cursor)
        assert not delta['reset'] and [row['text'] for row in delta['rows']] == ['new tail']
        assert await _page(client, 'chat0000') == await _fresh(client, 'chat0000')

        target = 'chat0000'
        held = await _page(client, target)
        raw_holder(db)._execute_write(lambda conn: conn.execute(
            "UPDATE messages SET content = 'rewritten' WHERE id = (SELECT MIN(id) FROM messages WHERE session_id = ?)",
            (target,)))
        rewritten = await _page(client, target)
        assert rewritten != held and rewritten == await _fresh(client, target)

        before = await _page(client, target)
        db.messages.compact(target, [NewMessage.from_live({'role': 'user', 'content': 'summary of it all'}),
                                     NewMessage.from_live({'role': 'assistant', 'content': 'kept'})],
                            watermark=db.messages.active_watermark(target), carried_tail_count=1)
        compacted = await _page(client, target)
        assert compacted == await _fresh(client, target)
        assert compacted != before
        assert (await _page(client, target, cursor=cursor))['reset']

        await _page(client, target)
        raw_holder(db)._execute_write(lambda conn: conn.execute(
            "DELETE FROM messages WHERE id = (SELECT MAX(id) FROM messages WHERE session_id = ? AND active = 1)",
            (target,)))
        deleted = await _page(client, target)
        assert deleted != compacted and deleted == await _fresh(client, target)
    finally:
        await client.close()
        store.close_all_db_handles()


def test_the_cache_is_bounded_per_session_and_in_sessions():
    from gateway.session_poll_cache import TranscriptCache

    cache = TranscriptCache()
    for sid in range(TranscriptCache.SESSIONS + 5):
        for page in range(TranscriptCache.PAGES + 3):
            cache.put(f's{sid}', page, 'p', 'g', ('l',), 't', {'rows': [page]})
    assert len(cache.sessions) == TranscriptCache.SESSIONS
    assert all(len(entry['pages']) == TranscriptCache.PAGES for entry in cache.sessions.values())
    assert cache.get('s0', 0, 'p', 'g', lambda lineage: 't') is None
    last = f's{TranscriptCache.SESSIONS + 4}'
    assert cache.get(last, TranscriptCache.PAGES + 2, 'p', 'g', None) == {'rows': [TranscriptCache.PAGES + 2]}
    assert cache.get(last, TranscriptCache.PAGES + 2, 'p', 'h', lambda lineage: 't') is not None
    assert cache.get(last, TranscriptCache.PAGES + 2, 'p', 'i', lambda lineage: 'moved') is None
    assert last not in cache.sessions
