import asyncio
import threading

import pytest

from gateway.config import GatewayConfig, Platform
from gateway.platforms.event import MessageEvent
from gateway.run import GatewayRunner
from gateway.session import SessionSource, SessionStore
from tests.fixtures.storage_read import transcript_rows
from tests.fixtures.storage_seed import seed_messages


@pytest.mark.asyncio
@pytest.mark.parametrize('agent_persisted', [True, False])
@pytest.mark.parametrize('platform', [Platform.LOCAL, Platform.TELEGRAM])
async def test_successful_turn_only_submits_transcript_rows_the_gateway_owns(
    tmp_path, monkeypatch, agent_persisted, platform,
):
    store = SessionStore(tmp_path / 'sessions', GatewayConfig())
    runner = object.__new__(GatewayRunner)
    runner.session_store = store
    runner._session_db = None

    async def refresh(*_):
        pass

    runner._refresh_agent_cache_message_count = refresh
    source = SessionSource(platform=platform, chat_id='synthetic', user_id='synthetic')
    entry = await asyncio.to_thread(store.get_or_create_session, source)
    sid = entry.session_id
    db = store._persistence_for_session_id(sid)
    rows = [
        {'role': 'user', 'content': 'input 🧪'},
        {'role': 'assistant', 'content': 'output \\ "keep"'},
    ]
    if agent_persisted:
        await asyncio.to_thread(seed_messages, db, sid, *rows)
    submissions = []
    original = store.append_to_transcript

    def append(session_id, row, skip_db=False):
        assert threading.get_ident() != loop_thread
        submissions.append((session_id, row['role']))
        original(session_id, row, skip_db=skip_db)

    loop_thread = threading.get_ident()
    monkeypatch.setattr(store, 'append_to_transcript', append)
    await runner._hmwa_persist_turn_transcript(
        event=MessageEvent(text=rows[0]['content'], source=source, message_id='message-1'),
        source=source, session_entry=entry, session_key=entry.session_key,
        agent_result={'agent_persisted': agent_persisted, 'history_offset': 0, 'last_prompt_tokens': 123},
        agent_messages=rows, prepared=runner._PreparedTurn([], '', rows[0]['content'], None, None, None, sid, 'o'),
        response=rows[-1]['content'], agent_failed_early=False, hidden_reasoning_incomplete=False,
        is_context_overflow_failure=False,
    )
    durable = await asyncio.to_thread(transcript_rows, db, sid)
    assert [{key: row[key] for key in ('role', 'content')} for row in durable if row['role'] != 'session_meta'] == rows
    expected = [] if platform == Platform.LOCAL else [(sid, 'session_meta')]
    if not agent_persisted:
        expected.extend((sid, row['role']) for row in rows)
    assert submissions == expected
    assert entry.last_prompt_tokens == 123


@pytest.mark.asyncio
@pytest.mark.parametrize('platform,chat_type,expected', [
    (Platform.LOCAL, 'dm', []),
    (Platform.TELEGRAM, 'group', []),
    (Platform.TELEGRAM, 'dm', ['recover', 'topic']),
])
async def test_turn_route_only_submits_topic_checks_for_telegram_dms(tmp_path, monkeypatch, platform, chat_type, expected):
    store = SessionStore(tmp_path / 'sessions', GatewayConfig())
    runner = object.__new__(GatewayRunner)
    runner.session_store = store
    runner._cache_session_source = lambda *_: None
    source = SessionSource(platform=platform, chat_id='synthetic', user_id='synthetic', chat_type=chat_type)
    event = MessageEvent(text='offline', source=source)
    loop_thread = threading.get_ident()
    probes = []

    def track(label, original):
        def record(value):
            assert threading.get_ident() != loop_thread
            probes.append(label)
            return original(value)
        return record

    for label, attr in [('recover', '_recover_telegram_lobby_thread_id'), ('topic', '_is_telegram_topic_lane')]:
        monkeypatch.setattr(runner, attr, track(label, getattr(runner, attr)))

    resolved, entry, key = await runner._hmwa_resolve_session(event, source)
    assert resolved is source
    assert key == entry.session_key
    assert probes == expected
