import pytest

from agent.redact_vault_values import clear_vault_redaction_values, register_vault_redaction_value
from tests.fixtures.legacy_seed import append_message
from tests.gateway.test_poll_reads import rpc
from tests.gateway.test_session_list_deep_limit import _native


@pytest.mark.asyncio
async def test_cached_reasoning_follows_current_exact_value_redaction(tmp_path, monkeypatch):
    store, client = await _native(tmp_path, monkeypatch, 1)
    marker = 'fixture literal for redaction update'
    try:
        await rpc(client, 'session.resume')
        append_message(store.persistence, 'chat0000', 'assistant', 'answer', reasoning=marker)
        first = await rpc(client, 'session.transcript')
        assert first['rows'][-1]['reasoning'] == marker
        register_vault_redaction_value(marker)
        scrubbed = await rpc(client, 'session.transcript')
        assert scrubbed['rows'][-1]['reasoning'] == '«redacted-vault-secret»'
        clear_vault_redaction_values()
        assert await rpc(client, 'session.transcript') == first
    finally:
        clear_vault_redaction_values()
        await client.close()
        store.close_all_db_handles()


@pytest.mark.asyncio
async def test_page_fitting_keeps_live_redaction_current(tmp_path, monkeypatch):
    from gateway import session_stored_reads

    monkeypatch.setattr(session_stored_reads, 'PAGE_BYTES', 512)
    store, client = await _native(tmp_path, monkeypatch, 1)
    marker = 'synthetic redaction marker ' * 30
    try:
        await rpc(client, 'session.resume')
        append_message(store.persistence, 'chat0000', 'assistant', 'fitted answer', reasoning=marker)
        first = await rpc(client, 'session.transcript', order='latest', limit=1)
        assert first['rows'][0]['truncated']
        register_vault_redaction_value(marker)
        refreshed = await rpc(client, 'session.transcript', order='latest', limit=1)
        assert refreshed['rows'][0]['reasoning'] == '«redacted-vault-secret»'
        assert not refreshed['rows'][0].get('truncated')
        clear_vault_redaction_values()
        assert await rpc(client, 'session.transcript', order='latest', limit=1) == first
    finally:
        clear_vault_redaction_values()
        await client.close()
        store.close_all_db_handles()


@pytest.mark.asyncio
async def test_legacy_cache_follows_an_ancestor_becoming_a_compression_parent(tmp_path, monkeypatch):
    from tests.fixtures.legacy_seed import create_session
    from tests.fixtures.storage_holder import raw_holder

    store, client = await _native(tmp_path, monkeypatch, 1)
    db = store.persistence
    try:
        create_session(db, 'late-parent', source='tui')
        create_session(db, 'late-child', source='tui', parent_session_id='late-parent')
        append_message(db, 'late-parent', 'assistant', 'ancestor answer')
        append_message(db, 'late-child', 'assistant', 'tip answer')
        assert [row['text'] for row in (await rpc(client, 'session.transcript', 'late-child'))['rows']] == ['tip answer']
        raw_holder(db)._execute_write(lambda conn: conn.execute(
            "UPDATE sessions SET end_reason = 'compression' WHERE id = 'late-parent'"))
        page = await rpc(client, 'session.transcript', 'late-child')
        assert [row['text'] for row in page['rows']] == ['ancestor answer', 'tip answer']
    finally:
        await client.close()
        store.close_all_db_handles()


@pytest.mark.asyncio
async def test_a_replaced_row_cannot_survive_in_its_former_session(tmp_path, monkeypatch):
    from tests.fixtures.storage_holder import raw_holder

    store, client = await _native(tmp_path, monkeypatch, 2)
    db = store.persistence
    try:
        await rpc(client, 'session.resume')
        row_id = append_message(db, 'chat0000', 'assistant', 'former session reply')
        first = await rpc(client, 'session.transcript')
        assert first['rows'][-1]['text'] == 'former session reply'
        raw_holder(db)._execute_write(lambda conn: conn.execute(
            "INSERT OR REPLACE INTO messages(id, session_id, role, content, timestamp, active)"
            " VALUES (?, 'chat0001', 'assistant', 'unrelated reply', 1234, 1)", (row_id,)))
        page = await rpc(client, 'session.transcript', cursor=first['next_cursor'])
        assert page['reset']
        assert [row['text'] for row in page['rows']] == ['chat0000 question', 'chat0000 answer']
    finally:
        await client.close()
        store.close_all_db_handles()


@pytest.mark.asyncio
async def test_authorized_callers_do_not_share_rendered_pages(tmp_path, monkeypatch):
    from gateway import session_controls
    from gateway.session_controls import AuthorityConnection

    store, owner = await _native(tmp_path, monkeypatch, 1)
    peer = AuthorityConnection(owner.authority, object(), {'provider': 'remote', 'user_id': 'other',
                               'profile_id': str(tmp_path), 'instance_id': 'owner'}, operator=True)
    try:
        await rpc(owner, 'session.resume')
        projected = []
        original = session_controls.display_projection

        def count(*args, **kwargs):
            projected.append(1)
            return original(*args, **kwargs)

        monkeypatch.setattr(session_controls, 'display_projection', count)
        first = await rpc(owner, 'session.transcript')
        assert projected == [1]
        assert await rpc(owner, 'session.transcript') == first
        assert projected == [1]
        assert await rpc(peer, 'session.transcript') == first
        assert projected == [1, 1]
        assert await rpc(peer, 'session.transcript') == first
        assert projected == [1, 1]
    finally:
        await peer.close()
        await owner.close()
        store.close_all_db_handles()


@pytest.mark.asyncio
async def test_large_unicode_history_walk_stays_inside_the_cache_budget(tmp_path, monkeypatch):
    from gateway import session_stored_reads
    from gateway.session_poll_cache import transcript_cache_for
    from persistence.conversation.messages import NewMessage

    store, client = await _native(tmp_path, monkeypatch, 1)
    cache = transcript_cache_for(client.authority)
    cache.BYTES = 1024 * 1024
    try:
        await rpc(client, 'session.resume')
        db = store.persistence
        db.messages.append_batch('chat0000', [NewMessage(role='assistant', content=str(i) + '🙂' + 'x' * 1800,
            reasoning='display ' * 30 if i % 2 else None) for i in range(400)])
        options = {'order': 'latest', 'limit': 100}
        expected = []
        for _ in range(4):
            page = await rpc(client, 'session.transcript', **options)
            expected.append((options, page))
            options = {**options, 'cursor': page['next_cursor']}
        assert cache.size <= cache.BYTES
        with monkeypatch.context() as mp:
            mp.setattr(session_stored_reads, 'read_page', lambda *a, **kw: pytest.fail('wide page reloaded'))
            for params, page in expected:
                assert await rpc(client, 'session.transcript', **params) == page
    finally:
        await client.close()
        store.close_all_db_handles()


@pytest.mark.asyncio
async def test_repeated_hub_walk_reuses_all_41_pages_after_reconnect(tmp_path, monkeypatch):
    from gateway import rpc_latency, session_stored_reads
    from gateway.session_controls import AuthorityConnection
    from persistence.conversation.messages import NewMessage

    store, owner = await _native(tmp_path, monkeypatch, 2)
    peer = AuthorityConnection(owner.authority, object(), {'provider': 'local', 'user_id': 'native',
                               'profile_id': str(tmp_path), 'instance_id': 'owner'})

    async def walk(client):
        pages = []
        options = {'order': 'latest', 'limit': 3}
        for _ in range(41):
            page = await rpc(client, 'session.transcript', **options)
            pages.append(page)
            if not page['next_cursor']:
                break
            options['cursor'] = page['next_cursor']
        return pages

    try:
        await rpc(owner, 'session.resume')
        db = store.persistence
        db.messages.append_batch('chat0000', [NewMessage(role='assistant', content=f'row {i}',
            display_kind='hidden' if i == 15 else None) for i in range(121)])
        expected = await walk(owner)
        assert len(expected) == 41 and not expected[-1]['next_cursor']
        assert sum(len(p['rows']) for p in expected) == 122
        append_message(db, 'chat0001', 'assistant', 'unrelated')
        with monkeypatch.context() as mp:
            mp.setattr(session_stored_reads, 'read_page', lambda *a, **kw: pytest.fail('walk reloaded'))
            assert await walk(peer) == expected
        append_message(db, 'chat0000', 'assistant', 'new')
        with rpc_latency.observe('session.transcript'):
            first = await rpc(owner, 'session.transcript', order='latest', limit=3)
            assert first['rows'][-1]['text'] == 'new'
            assert rpc_latency.current_stages()['miss_revision'] == 1
    finally:
        await peer.close()
        await owner.close()
        store.close_all_db_handles()


@pytest.mark.asyncio
async def test_read_marker_reuses_sensitive_pages_but_reprojects_on_reconnect(tmp_path, monkeypatch):
    from gateway import rpc_latency, session_stored_reads
    from gateway.session_controls import AuthorityConnection
    from persistence.conversation.messages import NewMessage

    store, client = await _native(tmp_path, monkeypatch, 2)
    identity = {'provider': 'local', 'user_id': 'native', 'profile_id': str(tmp_path), 'instance_id': 'owner'}
    peer = AuthorityConnection(client.authority, object(), identity)
    marker = 'fixture redaction on a resumed page'
    try:
        await rpc(client, 'session.resume')
        db = store.persistence
        db.messages.append_batch('chat0000', [NewMessage(role='assistant', content=str(i), reasoning=marker,
            display_kind='hidden' if i == 12 else None) for i in range(503)])
        params = {'limit': 500, 'order': 'latest'}
        first = await rpc(client, 'session.transcript', **params)
        assert len(first['rows']) == 499 and first['next_cursor']
        params2 = {**params, 'cursor': first['next_cursor']}
        older = await rpc(client, 'session.transcript', **params2)
        assert [row['text'] for row in older['rows'][-3:]] == ['0', '1', '2']
        append_message(db, 'chat0001', 'assistant', 'unrelated')
        register_vault_redaction_value(marker)
        with monkeypatch.context() as mp:
            mp.setattr(session_stored_reads, 'read_page', lambda *a, **kw: pytest.fail('page reloaded'))
            for options, original in [(params, first), (params2, older)]:
                with rpc_latency.observe('session.transcript', options):
                    page = await rpc(peer, 'session.transcript', **options)
                    assert rpc_latency.current_stages()['page_hit_pct'] == 100
                assert page['rows'][-1]['reasoning'] == '«redacted-vault-secret»'
                assert marker not in str(page) and marker not in getattr(page, 'text', '')
                assert page['next_cursor'] == original['next_cursor']
        clear_vault_redaction_values()
        assert await rpc(peer, 'session.transcript', **params) == first
        append_message(db, 'chat0000', 'assistant', 'appended')
        assert (await rpc(peer, 'session.transcript', **params))['rows'][-1]['text'] == 'appended'
    finally:
        clear_vault_redaction_values()
        await peer.close()
        await client.close()
        store.close_all_db_handles()
