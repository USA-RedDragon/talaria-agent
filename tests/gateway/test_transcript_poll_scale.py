import random
import time
from collections import defaultdict

import pytest

from agent.authorship import metadata, typed
from persistence.conversation.messages import NewMessage
from tests.fixtures.legacy_seed import append_message, create_session
from tests.gateway.test_poll_reads import rpc
from tests.gateway.test_session_list_deep_limit import _native
from tests.gateway.test_session_list_scale import _statements
from tests.gateway.test_session_transcript_poll import _rotate


@pytest.mark.asyncio
async def test_large_transcript_poll_reuses_the_window_across_pages_and_polls(tmp_path, monkeypatch):
    store, client = await _native(tmp_path, monkeypatch, 1799)
    db = store.persistence
    try:
        sid = 'long-legacy'
        create_session(db, sid, source='tui', model='m', cwd=str(tmp_path))
        append_message(db, sid, 'user', 'initial question')
        append_message(db, sid, 'assistant', 'initial response')
        db.messages.append_batch(sid, [NewMessage(role='assistant' if i % 2 else 'user',
                                                   content=f'row {i} ' + 'x' * 350, timestamp=100 + i,
                                                   display_metadata=None if i % 2 else metadata(typed()))
                                       for i in range(1997)])
        tip = 'compressed-tip'
        _rotate(db, sid, tip, {'role': 'assistant', 'content': 'carried answer', 'timestamp': 3000})
        materialized = []
        original = type(db.messages).display_generations

        def counted(*args, **kwargs):
            materialized.append(1)
            return original(*args, **kwargs)

        monkeypatch.setattr(type(db.messages), 'display_generations', counted)
        stats = defaultdict(list)

        async def request(label, cursor=None):
            start = time.process_time_ns()
            page = await rpc(client, 'session.transcript', sid, order='oldest', limit=500, cursor=cursor)
            elapsed = time.process_time_ns() - start
            stats[label].append(elapsed / 1e6)
            return page

        await rpc(client, 'session.transcript', 'chat0000', order='oldest', limit=500)
        with monkeypatch.context() as mp, _statements(mp) as sql:
            cursor, row_count, full_sql = None, 0, []
            for _ in range(4):
                sql.clear()
                page = await request('full', cursor)
                cursor = page['next_cursor']
                row_count += len(page['rows'])
                full_sql.append(len(sql))
            assert row_count == 2000
            full_windows = len(materialized)
            unchanged_sql, delta_sql = [], []
            for tick in range(6):
                for seq in range(5 + (tick % 3 != 0)):
                    writer = 1 + ((tick * 7 + seq) % 20)
                    append_message(db, f'chat{writer:04d}', 'assistant', f'noise {tick}.{seq}')
                sql.clear()
                unchanged = await request('unchanged', cursor)
                unchanged_sql.append(len(sql))
                assert unchanged == {'session_id': sid, 'rows': [], 'next_cursor': cursor, 'reset': False}
                append_message(db, tip, 'assistant', f'new {tick}')
                sql.clear()
                delta = await request('delta', cursor)
                delta_sql.append(len(sql))
                assert not delta['reset'] and [row['text'] for row in delta['rows']] == [f'new {tick}']
                cursor = delta['next_cursor']
        print(f"transcript poll: CPU ms {dict(stats)} SQL full={full_sql} unchanged={unchanged_sql} delta={delta_sql} "
              f"lineage reads full={full_windows} total={len(materialized)}")
        assert full_windows == 1
        assert max(full_sql) <= 33
        assert max(unchanged_sql) <= 12
        assert len(materialized) == full_windows
        assert max(delta_sql) <= 34
        assert sum(stats['delta']) / len(stats['delta']) < 20
        assert sum(stats['unchanged']) / len(stats['unchanged']) < 5
    finally:
        await client.close()
        store.close_all_db_handles()


@pytest.mark.asyncio
@pytest.mark.parametrize('seed', [13, 41])
async def test_rotated_polls_match_the_full_pager_across_mutations_and_reconnects(tmp_path, monkeypatch, seed):
    from gateway.session_authority import initialize_session_authority
    from session_rules.turns import MODEL_ONLY_DISPLAY_METADATA_KEY
    from tests.fixtures.storage_holder import raw_holder
    from tests.gateway.test_session_stored_reads import _legacy_owner
    from tests.gateway.test_session_stored_reads import _native as connect

    store, db, runner = _legacy_owner(tmp_path, monkeypatch)
    authority = await initialize_session_authority(runner, profile_id=str(tmp_path), instance_id='owner')
    client = connect(authority, tmp_path, 'native')
    rng = random.Random(seed)
    tip = 'tui-tip'
    sid = 'old-tui'
    cursor = None
    write = raw_holder(db)._execute_write
    try:
        for step in range(36):
            operation = rng.choice(('append', 'append', 'user', 'duplicate', 'hidden', 'rewrite', 'harness', 'tool', 'none'))
            if operation in ('append', 'hidden'):
                append_message(db, tip, 'assistant', f'answer {step}', display_metadata=(
                    {MODEL_ONLY_DISPLAY_METADATA_KEY: True} if operation == 'hidden' else None))
            elif operation in ('user', 'duplicate'):
                append_message(db, tip, 'user', f'question {step}' if operation == 'user' else 'before compression',
                               authorship=typed())
            elif operation == 'tool':
                call = f'call-{step}'
                append_message(db, tip, 'assistant', '', tool_calls=[{
                    'id': call, 'type': 'function', 'function': {'name': 'read_file', 'arguments': '{}'}}])
                append_message(db, tip, 'tool', f'output {step}', tool_call_id=call)
            elif operation == 'harness':
                append_message(db, tip, 'user', 'Review the conversation above and update the skill library',
                               authorship=typed())
                append_message(db, tip, 'assistant', 'hidden curator answer')
            elif operation == 'rewrite':
                write(lambda conn: conn.execute("UPDATE messages SET reasoning = ? WHERE id ="
                                                 " (SELECT MAX(id) FROM messages WHERE session_id = ? AND role = 'assistant')",
                                                 (f'reason {step}', tip)))
            if step % 9 == 0:
                await client.close()
                client = connect(authority, tmp_path, 'native')
            options = {'limit': rng.choice((1, 3, 200)), 'cursor': cursor,
                       'inline_images': bool(step % 2), 'tool_details': rng.choice((0, 150))}
            page = await rpc(client, 'session.transcript', sid, **options)
            with monkeypatch.context() as mp:
                cached = authority.__dict__.pop('_transcript_cache', None)
                mp.setattr(type(db.messages), 'transcript_lineage_suffix', lambda *args: None)
                try:
                    control = await rpc(client, 'session.transcript', sid, **options)
                finally:
                    authority._transcript_cache = cached
            assert page == control, (seed, step, operation)
            cursor = page['next_cursor']
    finally:
        await client.close()
        store.close_all_db_handles()
