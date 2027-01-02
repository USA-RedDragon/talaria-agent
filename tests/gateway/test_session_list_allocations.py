import asyncio
from contextlib import closing
import json
import sqlite3

from gateway import session_live_listing
from gateway.config import Platform
from gateway.session import SessionSource
from gateway.session_authority import LiveSession
from gateway.session_controls import AuthorityConnection
from tests.fixtures.storage_holder import policy_key, raw_holder
from tests.gateway.test_session_list_poll_cache import _direct, _poll, poll_store


def test_live_picker_builds_only_page_entries(poll_store, monkeypatch):
    owner, _ = poll_store
    mounts = [f'local-{i:064x}' for i in range(1029)]
    children = [f'child-{i}' for i in range(40)]
    with closing(sqlite3.connect(raw_holder(owner.persistence).db_path)) as db, db:
        db.executemany("INSERT INTO sessions(id, source, started_at) VALUES (?, 'telegram', ?)",
                       ((sid, i) for i, sid in enumerate(mounts)))
        db.executemany("INSERT INTO sessions(id, source, started_at, parent_session_id) "
                       "VALUES (?, 'subagent', 1, ?)", ((sid, mounts[-1]) for sid in children))
        db.executemany("INSERT INTO sessions(id, source, started_at) VALUES (?, 'tool', 1)",
                       ((f'other-{i}',) for i in range(15896 - len(mounts) - len(children))))
        db.execute("UPDATE sessions SET ended_at=2 WHERE source='telegram'")
        db.executemany("INSERT INTO state_meta(key, value) VALUES (?, ?)",
                       ((policy_key(sid), json.dumps({'entry': {'session_id': sid}})) for sid in mounts))
    for sid in mounts + children:
        live = LiveSession(SessionSource(platform=Platform.TELEGRAM, chat_id=sid), sid)
        if sid in mounts[-5:]:
            live.subscribers['viewer'] = object()
        owner.sessions[sid] = live
    client = AuthorityConnection(owner, object(), {'user_id': 'viewer'})
    built = []

    def track(factory):
        def counted(*args, **kwargs):
            built.append(factory.__name__)
            return factory(*args, **kwargs)
        return counted

    async def poll():
        response = await client.dispatch({'id': 1, 'method': 'session.list', 'params': {
            'scope': 'live', 'limit': 3, 'picker': True, 'include_hidden': True}})
        return response['result']['sessions']

    expected = asyncio.run(poll())
    assert [row['id'] for row in expected] == mounts[:-4:-1]
    for name in ('SessionRef', 'SessionHandle', 'LiveEntry'):
        monkeypatch.setattr(session_live_listing, name, track(getattr(session_live_listing, name)))
    with closing(sqlite3.connect(raw_holder(owner.persistence).db_path)) as db, db:
        db.execute("UPDATE sessions SET message_count=message_count+1 WHERE source='subagent'")
    assert json.dumps(asyncio.run(poll())) == json.dumps(expected)
    assert len(built) <= len(expected)
    first = owner.persistence.sessions.live_listing_facts(mounts)
    second = owner.persistence.sessions.live_listing_facts(mounts)
    assert sum(first.rows[sid] is not second.rows[sid] for sid in mounts) == 0
    from gateway import rpc_latency
    from persistence.sqlite.conversation._store import live_listing

    with monkeypatch.context() as mp, rpc_latency.observe('session.list'):
        mp.setattr(live_listing, '_MAX_BATCH_INPUT', 1)
        assert owner.persistence.sessions.live_listing_facts(mounts) == first
        assert rpc_latency.current_stages().get('live_fallback_rows') == len(mounts)
    owner.sessions[mounts[-6]].subscribers['viewer'] = object()
    owner.sessions[mounts[-1]].subscribers.clear()
    assert [row['id'] for row in asyncio.run(poll())] == mounts[-2:-5:-1]


def test_picker_reuses_unchanged_facts_on_a_visible_edit(poll_store, monkeypatch):
    from persistence.sqlite.conversation import sessions

    owner, actor = poll_store
    path = raw_holder(owner.persistence).db_path
    with closing(sqlite3.connect(path)) as db, db:
        db.executemany("INSERT INTO sessions(id, source, started_at) VALUES (?, 'cli', ?)",
                       ((f'chat-{i}', i) for i in range(2019)))
    first = _poll(owner, actor, limit=20000)
    assert len(first['sessions']) == 2019
    with closing(sqlite3.connect(path)) as db, db:
        db.execute("UPDATE sessions SET cwd='/changed', git_branch='new' WHERE id='chat-1808'")
        db.execute("INSERT INTO messages(session_id, role, content, timestamp) "
                   "VALUES ('chat-1808','assistant','latest',5000)")
    built = []
    original = sessions.PickerSegment

    def counted(**kwargs):
        built.append(kwargs)
        return original(**kwargs)

    with monkeypatch.context() as mp:
        mp.setattr(sessions, 'PickerSegment', counted)
        actual = _poll(owner, actor, limit=20000)
    assert actual['sessions'][0]['cwd'] == '/changed'
    assert actual['sessions'][0]['last_reply'] == 'latest'
    assert json.dumps(actual) == json.dumps(_direct(owner, actor, limit=20000))
    assert len(built) <= 1
    built.clear()
    with monkeypatch.context() as mp:
        mp.setattr(sessions, 'PickerSegment', counted)
        mixed = owner.persistence.sessions.picker_session_facts(
            ['chat-0', 'chat-1', 'chat-2'], ['chat-0', 'chat-1', 'chat-1808'], ['chat-0', 'chat-1', 'chat-1808'])
    assert set(mixed.roots) == {'chat-0', 'chat-1', 'chat-2'}
    assert set(mixed.segments) == set(mixed.last_replies) == {'chat-0', 'chat-1', 'chat-1808'}
    assert mixed.last_replies['chat-1808'] == 'latest'
    assert not built
