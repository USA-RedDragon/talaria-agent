import time

import pytest

from tests.fixtures.legacy_seed import append_message
from tests.gateway.test_poll_reads import rpc
from tests.gateway.test_session_list_deep_limit import _native

CHILD = 'chat0001'
BRIEF = {'goal': 'child goal\n' + 'goal line\n' * 300, 'context': 'child context\n' + 'context line\n' * 300}


def _hub_poll(client, cursor):
    options = {'subagent_id': 'sa-0-live', 'limit': 200, 'order': 'oldest', 'tool_details': 4000}
    if cursor:
        options['cursor'] = cursor
    return rpc(client, 'session.transcript', 'chat0000', **options)


async def _sync(client, cursor):
    page = await _hub_poll(client, cursor)
    return page, page['next_cursor'] or cursor


@pytest.fixture
def counted(monkeypatch):
    import gateway.session_poll_cache as poll_cache
    import gateway.session_stored_reads as stored_reads
    import gateway.session_transcript_subagent as subagent

    counts = {'read_page': 0, 'encode': 0}
    read_page, encode = stored_reads.read_page, poll_cache._encode

    def counted_read_page(*args, **kwargs):
        counts['read_page'] += 1
        return read_page(*args, **kwargs)

    def counted_encode(*args, **kwargs):
        counts['encode'] += 1
        return encode(*args, **kwargs)

    monkeypatch.setattr(stored_reads, 'read_page', counted_read_page)
    monkeypatch.setattr(poll_cache, '_encode', counted_encode)
    monkeypatch.setattr(subagent, '_pane', lambda authority, live, ref, subagent_id, scope, generation: (
        CHILD, True, BRIEF, (CHILD,), (None, None)))
    return counts


@pytest.mark.asyncio
async def test_hub_subagent_sync_polls_hit_when_idle_and_read_only_the_delta(tmp_path, monkeypatch, counted):
    store, client = await _native(tmp_path, monkeypatch, 3)
    db = store.persistence
    try:
        await rpc(client, 'session.resume', 'chat0000')
        for n in range(40):
            append_message(db, CHILD, 'user' if n % 2 else 'assistant', f'step {n} ' + 'x' * 300)
        first, cursor = await _sync(client, None)
        assert len(first['rows']) == 42 and first['goal'] == BRIEF['goal']

        counted.update(read_page=0, encode=0)
        for n in range(5):
            idle, cursor = await _sync(client, cursor)
            assert not idle['rows'] and not idle['reset']
            append_message(db, 'chat0002', 'assistant', f'other {n}')
        assert counted == {'read_page': 0, 'encode': 0}

        for n in range(5):
            append_message(db, CHILD, 'assistant', f'new step {n}')
            delta, cursor = await _sync(client, cursor)
            assert not delta['reset'] and [row['text'] for row in delta['rows']] == [f'new step {n}']
            for _ in range(3):
                idle, cursor = await _sync(client, cursor)
                assert not idle['rows'] and not idle['reset']
        assert counted['read_page'] == 5
    finally:
        await client.close()
        store.close_all_db_handles()


@pytest.mark.asyncio
async def test_hub_subagent_sync_timing(tmp_path, monkeypatch, counted):
    store, client = await _native(tmp_path, monkeypatch, 2)
    db = store.persistence
    try:
        await rpc(client, 'session.resume', 'chat0000')
        for n in range(150):
            append_message(db, CHILD, 'user' if n % 2 else 'assistant', f'step {n} ' + 'x' * 600)
        _, cursor = await _sync(client, None)
        started = time.perf_counter()
        for n in range(40):
            if n % 4 == 0:
                append_message(db, CHILD, 'assistant', f'new step {n}')
            _, cursor = await _sync(client, cursor)
        elapsed = time.perf_counter() - started
        print(f'subagent sync replay: 40 polls {elapsed * 1000:.1f} ms read_page={counted["read_page"]}'
              f' encode={counted["encode"]}')
    finally:
        await client.close()
        store.close_all_db_handles()


@pytest.mark.asyncio
async def test_subagent_detail_pages_refresh_sidecars_on_cache_hit(tmp_path, monkeypatch, counted):
    from agent.redact_vault_values import clear_vault_redaction_values, register_vault_redaction_value
    from persistence.conversation.messages import NewMessage

    store, client = await _native(tmp_path, monkeypatch, 2)
    marker = 'fixture commentary marker'
    try:
        await rpc(client, 'session.resume')
        items = [{'role': 'assistant', 'type': 'message', 'phase': 'commentary',
                  'content': [{'type': 'output_text', 'text': marker}]}]
        store.persistence.messages.append_batch(CHILD, [NewMessage(
            role='assistant', content='reply', reasoning=marker, codex_message_items=items,
            reasoning_details=[{'private': 'never-project'}])])
        params = {'subagent_id': 'sa-0-live', 'order': 'oldest', 'limit': 200, 'tool_details': 8192}
        first = await rpc(client, 'session.transcript', **params)
        assert marker in str(first) and 'never-project' not in str(first)
        register_vault_redaction_value(marker)
        second = await rpc(client, 'session.transcript', **params)
        assert counted['read_page'] == 1
        assert marker not in str(second) and 'never-project' not in str(second)
        client.authority.__dict__.pop('_transcript_cache', None)
        assert await rpc(client, 'session.transcript', **params) == second
    finally:
        clear_vault_redaction_values()
        await client.close()
        store.close_all_db_handles()
