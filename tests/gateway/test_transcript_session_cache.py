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


def test_large_history_pages_use_fast_compression_and_round_trip():
    zstd = pytest.importorskip('compression.zstd')
    from gateway.session_poll_cache import TranscriptCache

    cache = TranscriptCache()
    result = {'rows': [{'text': 'large page 🌍' * 30000}]}
    cache.put('s', 'page', 'p', 'g', ('s',), 't', result)
    encoded = cache.sessions['s']['pages']['page'][0]
    assert 'large page 🌍' in zstd.decompress(encoded).decode()
    hit = cache.get('s', 'page', 'p', 'g', None)
    assert hit == result
    hit['rows'].clear()
    assert cache.get('s', 'page', 'p', 'g', None) == result


@pytest.mark.asyncio
async def test_new_history_cursor_reuses_the_clean_frame_on_its_first_reply(tmp_path, monkeypatch):
    import json

    from tui_gateway import frame_encode

    store, client = await _native(tmp_path, monkeypatch, 1)
    try:
        await rpc(client, 'session.resume')
        store.persistence.messages.append_batch('chat0000', [
            NewMessage(role='assistant', content=str(i) + '🌍' * 200) for i in range(510)])
        first = await _page(client, 'chat0000', order='latest')
        assert first['next_cursor']
        second = await _page(client, 'chat0000', order='latest', cursor=first['next_cursor'])
        assert second['rows']

        async def redundant(*args, **kwargs):
            pytest.fail('already encoded this page for the cache')

        monkeypatch.setattr(frame_encode, 'encode_sliced', redundant)
        for result in (first, second):
            reply = {'jsonrpc': '2.0', 'id': 1, 'result': result}
            assert await frame_encode.encode_frame_sliced(reply, 'peer', None) == json.dumps(reply, ensure_ascii=False)
    finally:
        await client.close()
        store.close_all_db_handles()


@pytest.mark.asyncio
async def test_unseen_history_cursors_skip_the_cache_validation_worker(tmp_path, monkeypatch):
    from gateway import rpc_latency, session_stored_reads

    store, client = await _native(tmp_path, monkeypatch, 1)
    try:
        await rpc(client, 'session.resume')
        append_message(store.persistence, 'chat0000', 'assistant', 'third')
        probes = []
        original = session_stored_reads._cached_page

        def validate(*args):
            probes.append(1)
            return original(*args)

        monkeypatch.setattr(session_stored_reads, '_cached_page', validate)
        first = await rpc(client, 'session.transcript', order='latest', limit=1)
        assert first['next_cursor']
        params = {'order': 'latest', 'cursor': first['next_cursor'], 'limit': 1}
        with rpc_latency.observe('session.transcript', params):
            second = await rpc(client, 'session.transcript', **params)
            assert rpc_latency.current_stages()['miss_cursor'] == 1
        assert probes == []
        assert await rpc(client, 'session.transcript', **params) == second
        assert probes == [1]
    finally:
        await client.close()
        store.close_all_db_handles()


@pytest.mark.asyncio
@pytest.mark.parametrize('budget', [2048, 2000000])
async def test_repeat_sensitive_walk_reuses_fitted_wire_pages(tmp_path, monkeypatch, budget):
    import json

    from agent import history_commentary
    from gateway import session_stored_reads
    from gateway.session_controls import AuthorityConnection
    from tui_gateway.frame_encode import encode_frame_sliced

    store, owner = await _native(tmp_path, monkeypatch, 40)
    peer = AuthorityConnection(owner.authority, object(), {'provider': 'local', 'user_id': 'native',
                               'profile_id': str(tmp_path), 'instance_id': 'owner'})
    db = store.persistence
    monkeypatch.setattr(session_stored_reads, 'PAGE_BYTES', budget)
    try:
        for n in range(40):
            await rpc(owner, 'session.resume', f'chat{n:04d}')
        db.messages.append_batch('chat0000', [NewMessage(role='assistant', content=f'row {i} 🌍',
            reasoning='explanation ' * 25 + str(i)) for i in range(1000)])
        params = {'order': 'latest'}
        pages = []
        for _ in range(2):
            page = await _page(owner, 'chat0000', **params)
            pages.append((params, page))
            params = {**params, 'cursor': page['next_cursor']}
        for n in range(1, 40):
            append_message(db, f'chat{n:04d}', 'assistant', 'other writer')

        def unexpected(*args, **kwargs):
            pytest.fail('unchanged sensitive page projected twice')

        monkeypatch.setattr(history_commentary, 'project_history_commentary', unexpected)
        for options, first in pages:
            replay = await _page(peer, 'chat0000', **options)
            assert replay == first
            assert replay.text == json.dumps(first, ensure_ascii=False)
            reply = {'jsonrpc': '2.0', 'id': 1, 'result': replay}
            assert await encode_frame_sliced(reply, 'peer', None) == json.dumps(reply, ensure_ascii=False)
    finally:
        await peer.close()
        await owner.close()
        store.close_all_db_handles()


@pytest.mark.asyncio
async def test_shifted_latest_pages_only_scrub_new_assistant_text(tmp_path, monkeypatch):
    import json

    from agent import redact_phone_policy

    store, client = await _native(tmp_path, monkeypatch, 1)
    db = store.persistence
    try:
        await rpc(client, 'session.resume')
        db.messages.append_batch('chat0000', [NewMessage(role='assistant', content=f'row {i}',
            reasoning=f'reason {i}') for i in range(998)])

        async def walk():
            first = await _page(client, 'chat0000', order='latest')
            second = await _page(client, 'chat0000', order='latest', cursor=first['next_cursor'])
            return json.dumps([first, second], ensure_ascii=False)

        await walk()
        append_message(db, 'chat0000', 'assistant', 'appended', reasoning='new reason')
        scrubbed = []
        scrub = redact_phone_policy.redact_sensitive_text

        def counted(text, **kwargs):
            scrubbed.append(text)
            return scrub(text, **kwargs)

        with monkeypatch.context() as mp:
            mp.setattr(redact_phone_policy, 'redact_sensitive_text', counted)
            shifted = await walk()
        _forget(client)
        assert shifted == await walk()
        assert scrubbed == ['new reason']
    finally:
        await client.close()
        store.close_all_db_handles()


@pytest.mark.asyncio
async def test_sensitive_page_follows_each_policy_before_and_after_append(tmp_path, monkeypatch):
    from agent import history_commentary, redact, redact_phone_policy
    from agent.redact_secret_sources import publish_secret_source_values

    store, client = await _native(tmp_path, monkeypatch, 1)
    db = store.persistence
    marker = 'display secret marker'
    plugin = 'fixture-prefix-' + 'a' * 28
    phone = '+14155552671'
    try:
        await rpc(client, 'session.resume')
        append_message(db, 'chat0000', 'assistant', 'answer', reasoning=f'{marker} {phone} {plugin}',
                       codex_message_items=[{'role': 'assistant', 'type': 'message', 'phase': 'commentary',
                                             'content': [{'type': 'output_text', 'text': 'update'}]}])
        monkeypatch.setattr(redact_phone_policy, 'chat_keeps_phone_numbers', lambda: True)
        monkeypatch.setattr(history_commentary, 'commentary_enabled', lambda: True)
        first = await _page(client, 'chat0000', order='latest')
        assert phone in first.text and marker in first.text and plugin in first.text
        assert first['rows'][-1]['display_commentary'] == ['update']
        publish_secret_source_values(tmp_path, {'DB_PASSWORD': marker})
        assert marker not in str(await _page(client, 'chat0000', order='latest'))
        monkeypatch.setattr(redact_phone_policy, 'chat_keeps_phone_numbers', lambda: False)
        assert phone not in str(await _page(client, 'chat0000', order='latest'))
        monkeypatch.setattr(history_commentary, 'commentary_enabled', lambda: False)
        assert not (await _page(client, 'chat0000', order='latest'))['rows'][-1]['display_commentary']
        assert redact.register_redaction_patterns(['fixture-prefix-[a-z]{28}']) == 1
        assert plugin not in str(await _page(client, 'chat0000', order='latest'))
        append_message(db, 'chat0000', 'assistant', 'later')
        shifted = await _page(client, 'chat0000', order='latest')
        assert all(value not in shifted.text for value in (marker, phone, plugin))
        assert shifted == await _fresh(client, 'chat0000', order='latest')
    finally:
        publish_secret_source_values(tmp_path, {})
        redact._reset_plugin_redaction_patterns()
        await client.close()
        store.close_all_db_handles()


@pytest.mark.asyncio
@pytest.mark.parametrize('order', ['oldest', 'latest'])
async def test_policy_change_during_shifted_projection_discards_old_verdicts(tmp_path, monkeypatch, order):
    from agent import reasoning_projection
    from agent.redact_vault_values import clear_vault_redaction_values, register_vault_redaction_value

    store, client = await _native(tmp_path, monkeypatch, 1)
    marker = 'fixture marker during projection'
    try:
        await rpc(client, 'session.resume')
        append_message(store.persistence, 'chat0000', 'assistant', 'before', reasoning=marker)
        assert marker in (await _page(client, 'chat0000', order=order)).text
        append_message(store.persistence, 'chat0000', 'assistant', 'after', reasoning='new text')
        original = reasoning_projection.redact_assistant_reply
        changed = []

        def change_policy(text):
            if text == 'new text' and not changed:
                changed.append(True)
                register_vault_redaction_value(marker)
            return original(text)

        monkeypatch.setattr(reasoning_projection, 'redact_assistant_reply', change_policy)
        shifted = await _page(client, 'chat0000', order=order)
        assert changed and marker not in str(shifted) and marker not in shifted.text
        assert shifted == await _fresh(client, 'chat0000', order=order)
    finally:
        clear_vault_redaction_values()
        await client.close()
        store.close_all_db_handles()


@pytest.mark.asyncio
async def test_cached_projection_checks_policy_after_decoding(tmp_path, monkeypatch):
    from agent.redact_vault_values import clear_vault_redaction_values, register_vault_redaction_value
    from gateway import session_poll_cache

    store, client = await _native(tmp_path, monkeypatch, 1)
    marker = 'fixture policy changed during cache hit'
    try:
        await rpc(client, 'session.resume')
        append_message(store.persistence, 'chat0000', 'assistant', 'before', reasoning=marker)
        assert marker in (await _page(client, 'chat0000', order='latest')).text
        original = session_poll_cache._decode
        changed = []

        def change_policy(*args):
            result = original(*args)
            if not changed:
                changed.append(True)
                register_vault_redaction_value(marker)
            return result

        monkeypatch.setattr(session_poll_cache, '_decode', change_policy)
        page = await _page(client, 'chat0000', order='latest')
        assert changed and marker not in str(page) and marker not in getattr(page, 'text', '')
        assert page == await _fresh(client, 'chat0000', order='latest')
    finally:
        clear_vault_redaction_values()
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
