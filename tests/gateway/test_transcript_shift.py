import json

import pytest

from agent.phase_cpu import snapshot
from gateway.phase_cpu_report import _transcript, _window_delta
from persistence.conversation.messages import NewMessage
from tests.fixtures.storage_holder import raw_holder
from tests.gateway.test_poll_reads import rpc
from tests.gateway.test_session_list_deep_limit import _native
from tests.gateway.test_transcript_session_cache import _forget


def _mixed(i):
    if i % 3 == 1:
        return NewMessage(role='tool', content=f'result {i}', tool_call_id=f'call-{i-1}', tool_name='terminal')
    calls = ({'id': f'call-{i}', 'type': 'function', 'function': {
        'name': 'terminal', 'arguments': json.dumps({'command': f'echo {i}'})}},) if i % 3 == 0 else ()
    return NewMessage(role='assistant', content=f'row {i} 🌐', reasoning=f'reason {i}', tool_calls=calls)


async def _walk(client, limit, *, cap=None, on_page=None):
    cursor = None
    pages = []
    for _ in range(50):
        result = await rpc(client, 'session.transcript', order='latest', cursor=cursor, limit=limit, tool_details=40)
        encoded = json.dumps(result, ensure_ascii=False)
        assert getattr(result, 'text', encoded) == encoded
        pages.append(encoded)
        if on_page:
            on_page(len(pages))
        cursor = result['next_cursor']
        if not cursor or len(pages) == cap:
            return pages
    pytest.fail('cursor failed to reach the oldest row')


@pytest.mark.asyncio
async def test_cold_walk_uses_fragment_encoding_for_the_frame(tmp_path, monkeypatch):
    from gateway import session_poll_cache

    store, client = await _native(tmp_path, monkeypatch, 1)
    try:
        await rpc(client, 'session.resume')
        store.persistence.messages.append_batch('chat0000', [_mixed(i) for i in range(99)])
        encode = session_poll_cache._encode
        calls = []

        def counted(result, frame, **kwargs):
            if result.get('session_id') == 'chat0000' and 'rows' in result:
                calls.append(kwargs.get('rows') is not None)
            return encode(result, frame, **kwargs)

        monkeypatch.setattr(session_poll_cache, '_encode', counted)
        previous = snapshot()
        pages = await _walk(client, 35)
        details = _transcript(_window_delta(snapshot(), previous))
        assert calls == [True] * len(pages)
        assert details['latest']['shift_cold'] == 1
        assert details['older']['shift_gap'] == len(pages) - 1
        assert details['latest']['shift_saved'] == 1
    finally:
        await client.close()
        store.close_all_db_handles()


@pytest.mark.asyncio
async def test_shifted_walk_only_materializes_the_append(tmp_path, monkeypatch):
    from persistence.sqlite.conversation._store import stored_reads

    store, client = await _native(tmp_path, monkeypatch, 1)
    db = store.persistence
    try:
        await rpc(client, 'session.resume')
        db.messages.append_batch('chat0000', [_mixed(i) for i in range(1101)])
        assert len(await _walk(client, 500)) == 3
        original = stored_reads.transcript_segment_page
        loaded = []

        def counted(*args, **kwargs):
            rows, firsts, before = original(*args, **kwargs)
            loaded.extend(row['id'] for row in rows)
            return rows, firsts, before

        with monkeypatch.context() as mp:
            mp.setattr(stored_reads, 'transcript_segment_page', counted)
            previous = snapshot()
            for start, stop in ((1101, 1104), (1104, 1105), (1105, 1113)):
                db.messages.append_batch('chat0000', [_mixed(i) for i in range(start, stop)])
                shifted = await _walk(client, 500)
                assert await _walk(client, 500) == shifted
            details = _transcript(_window_delta(snapshot(), previous))
        _forget(client)
        assert shifted == await _walk(client, 500)
        assert len(loaded) <= 18
        assert sum(v.get('rows_encoded', 0) for v in details.values()) <= 18
    finally:
        await client.close()
        store.close_all_db_handles()


@pytest.mark.asyncio
async def test_shift_refits_using_escaped_unicode_width(tmp_path, monkeypatch):
    from gateway import session_stored_reads

    store, client = await _native(tmp_path, monkeypatch, 1)
    db = store.persistence
    try:
        await rpc(client, 'session.resume')
        monkeypatch.setattr(session_stored_reads, 'PAGE_BYTES', 4400)
        db.messages.append_batch('chat0000', [_mixed(i) for i in range(108)])
        assert len(await _walk(client, 50)) > 3
        db.messages.append_batch('chat0000', [NewMessage(role='assistant', content='🌐' * 130, reasoning='new')])
        previous = snapshot()
        actual = await _walk(client, 50)
        details = _transcript(_window_delta(snapshot(), previous))
        _forget(client)
        assert actual == await _walk(client, 50)
        assert details['latest']['rows_encoded'] == 1
        assert details['older']['rows_reused'] > 60
    finally:
        await client.close()
        store.close_all_db_handles()


def _compacted(i):
    from agent.context_compressor import SUMMARY_PREFIX

    if i % 27 == 0:
        return NewMessage(role='assistant', content=f'{SUMMARY_PREFIX}\n## Goal\nsummary {i}', compressed_summary=True)
    if i % 27 == 1:
        return NewMessage(role='assistant', content=f'answer {i}')
    return _mixed(i)


@pytest.mark.asyncio
async def test_shifted_hub_walk_reuses_handoffs_across_page_edges(tmp_path, monkeypatch):
    from gateway import session_transcript_window

    store, client = await _native(tmp_path, monkeypatch, 1)
    db = store.persistence
    try:
        await rpc(client, 'session.resume')
        db.messages.append_batch('chat0000', [_compacted(i) for i in range(2100)])

        def append(page):
            if page in (4, 19):
                db.messages.append_batch('chat0000', [_mixed(2201 + 3 * page)])

        initial = await _walk(client, 50, cap=40, on_page=append)
        assert len(initial) == 40
        assert all('"row_kind": "compaction"' in page for page in initial)
        db.messages.append_batch('chat0000', [_mixed(i) for i in range(2100, 2106)])
        previous = snapshot()
        shifted = await _walk(client, 50, cap=40)
        details = _transcript(_window_delta(snapshot(), previous))
        _forget(client)
        monkeypatch.setattr(session_transcript_window, 'fragments', lambda *args: None)
        assert shifted == await _walk(client, 50, cap=40)
        assert details['older'].get('rows_reused', 0) > 1800
        assert details['latest']['rows_encoded'] == 8
    finally:
        await client.close()
        store.close_all_db_handles()


@pytest.mark.asyncio
async def test_shift_retains_large_rows_under_shared_cache_budget(tmp_path, monkeypatch):
    from gateway.session_poll_cache import TranscriptCache

    store, client = await _native(tmp_path, monkeypatch, 1)
    db = store.persistence
    try:
        await rpc(client, 'session.resume')
        monkeypatch.setattr(TranscriptCache, 'BYTES', 2 * 1024 * 1024)
        db.messages.append_batch('chat0000', [NewMessage(role='assistant', content=f'{i} ' + 'x' * 2400)
                                               for i in range(1200)])
        await _walk(client, 200)
        db.messages.append_batch('chat0000', [_mixed(1202)])
        previous = snapshot()
        shifted = await _walk(client, 200)
        details = _transcript(_window_delta(snapshot(), previous))
        _forget(client)
        assert shifted == await _walk(client, 200)
        assert details['older'].get('rows_reused', 0) >= 1000
    finally:
        await client.close()
        store.close_all_db_handles()


@pytest.mark.asyncio
async def test_shift_requires_intact_triggers(tmp_path, monkeypatch):
    store, client = await _native(tmp_path, monkeypatch, 1)
    db = store.persistence
    try:
        await rpc(client, 'session.resume')
        db.messages.append_batch('chat0000', [_mixed(i) for i in range(99)])
        raw_holder(db)._execute_write(lambda conn: conn.execute('DROP TRIGGER messages_display_revision_update'))
        await _walk(client, 35)
        raw_holder(db)._execute_write(lambda conn: conn.execute(
            "UPDATE messages SET display_metadata=json_object('note','edit') WHERE id=42"))
        db.messages.append_batch('chat0000', [_mixed(101)])
        shifted = await _walk(client, 35)
        _forget(client)
        assert shifted == await _walk(client, 35)
    finally:
        await client.close()
        store.close_all_db_handles()


@pytest.mark.asyncio
async def test_shift_rejects_replacement_or_rewrite_plus_append(tmp_path, monkeypatch):
    store, client = await _native(tmp_path, monkeypatch, 1)
    db = store.persistence
    try:
        await rpc(client, 'session.resume')
        db.messages.append_batch('chat0000', [_mixed(i) for i in range(99)])
        for update in ("UPDATE messages SET content='rewrite' WHERE id=42",
                       "INSERT OR REPLACE INTO messages(id, session_id, role, content, timestamp) "
                       "VALUES(42, 'chat0000', 'assistant', 'replacement', 123)",
                       "DELETE FROM messages WHERE id=42"):
            await _walk(client, 35)
            raw_holder(db)._execute_write(lambda conn: conn.execute(update))
            db.messages.append_batch('chat0000', [_mixed(101)])
            actual = await _walk(client, 35)
            _forget(client)
            assert actual == await _walk(client, 35)
    finally:
        await client.close()
        store.close_all_db_handles()
