import asyncio
import json
from contextlib import asynccontextmanager

import pytest

from tests.gateway.test_session_list_deep_limit import _native
from tui_gateway.ws import WSTransport, _dispatch_request


class Socket:
    def __init__(self):
        self.sent = []

    async def send_text(self, payload):
        self.sent.append(payload)


@asynccontextmanager
async def viewer(tmp_path, monkeypatch, mode, count=4):
    monkeypatch.setenv('TALARIA_REVISION_VIEWS', mode)
    store, conn = await _native(tmp_path, monkeypatch, count)
    try:
        yield store, conn, WSTransport(Socket(), asyncio.get_running_loop())
    finally:
        await conn.close()
        store.close_all_db_handles()


def request(rid, **changes):
    return {'id': rid, 'method': 'session.list', 'params': {'scope': 'stored', 'picker': True, **changes}}


async def prepare(conn, ws, rid, **changes):
    return await _dispatch_request(conn, request(rid, **changes), 'session.list', ws)


async def send(conn, ws, rid, **changes):
    assert await ws.write_async(await prepare(conn, ws, rid, **changes))
    return ws.ws.sent[-1]


@pytest.mark.asyncio
async def test_warm_socket_skips_decode_and_rechecks_before_send(tmp_path, monkeypatch):
    from gateway import session_poll_cache

    async with viewer(tmp_path, monkeypatch, 'on') as (store, conn, ws):
        first = await send(conn, ws, 1)
        assert len(json.loads(first)['result']['sessions']) == 4
        decoded = []
        decode = session_poll_cache._decode
        monkeypatch.setattr(session_poll_cache, '_decode', lambda *a: decoded.append(1) or decode(*a))
        assert await send(conn, ws, 2) == first.replace('"id": 1', '"id": 2', 1)
        assert not decoded
        pending = await prepare(conn, ws, 3)
        store.persistence.sessions.set_title('chat0001', 'new title')
        assert await ws.write_async(pending)
        assert 'new title' in ws.ws.sent[-1]

@pytest.mark.asyncio
@pytest.mark.parametrize('change_every', [19, 1])
async def test_picker_replay(tmp_path, monkeypatch, change_every):
    import hashlib
    from time import process_time_ns

    from gateway.session_controls import AuthorityConnection
    from tests.fixtures.storage_holder import raw_holder
    from tests.fixtures.storage_seed import seed_messages, seed_session

    async with viewer(tmp_path, monkeypatch, 'off', 210) as (store, control, ws):
        db = store.persistence
        holder = raw_holder(db)
        lanes = [f'worker-{n}' for n in range(40)]
        for sid in lanes:
            seed_session(db, sid, 'subagent', model_config={'_delegate_from': 'chat0209'})

        def connect(mode):
            monkeypatch.setenv('TALARIA_REVISION_VIEWS', mode)
            return AuthorityConnection(control.authority, ws, control._identity)

        clients = [control, connect('on'), connect('shadow')]
        count = len(lanes) * 6
        committed = asyncio.Barrier(len(lanes))
        viewed = asyncio.Barrier(len(lanes))
        cpu = [0, 0, 0]
        hashes = [hashlib.sha256() for _ in clients]
        polls = changed = size = write_cpu = hits = comparisons = 0
        previous = await send(control, ws, 0, limit=200)
        assert len(json.loads(previous)['result']['sessions']) == 200
        for client in clients[1:]:
            assert previous == await send(client, ws, 0, limit=200)
        wave_start = process_time_ns()

        async def lane(n, sid):
            for k in range(6):
                await asyncio.to_thread(seed_messages, db, sid, {'role': 'assistant', 'content': f'{sid}/{k}'})
                await committed.wait()
                if n == 0:
                    await view(k)
                await viewed.wait()

        async def disconnect():
            nonlocal hits, comparisons
            hits += clients[1].revision_views.hits
            comparisons += clients[2].revision_views.comparisons
            assert clients[2].revision_views.mismatches == 0
            for client in clients[1:]:
                await client.close()

        async def view(k):
            nonlocal polls, previous, changed, size, write_cpu, wave_start
            write_cpu += process_time_ns() - wave_start
            for step in range(k * len(lanes), (k + 1) * len(lanes)):
                if step == count // 2:
                    await disconnect()
                    clients[1:] = [connect('on'), connect('shadow')]
                if step % 3 == 2:
                    continue
                polls += 1
                if polls % change_every == 0:
                    await asyncio.to_thread(db.sessions.set_title, 'chat0209', f'new {polls} 🦎')
                pair = [None] * 3
                for arm in ((0, 1, 2) if polls % 4 in (0, 1) else (1, 0, 2)):
                    start = process_time_ns()
                    text = await send(clients[arm], ws, polls, limit=200)
                    cpu[arm] += process_time_ns() - start
                    pair[arm] = text.encode()
                    hashes[arm].update(len(pair[arm]).to_bytes(8, 'big') + pair[arm])
                    ws.ws.sent.clear()
                assert pair[0] == pair[1] == pair[2]
                size += len(pair[0])
                changed += text.split('"result": ', 1)[1] != previous.split('"result": ', 1)[1]
                previous = text
            wave_start = process_time_ns()

        try:
            async with asyncio.timeout(90):
                await asyncio.gather(*(lane(i, sid) for i, sid in enumerate(lanes)))
        finally:
            await disconnect()
        assert changed == polls // change_every
        assert len({item.digest() for item in hashes}) == 1
        assert comparisons == polls + 1
        if change_every > 1:
            assert hits >= polls - changed - 2
        for sid in lanes:
            rows = holder._read_all('SELECT content FROM messages WHERE session_id=? ORDER BY id', (sid,))
            assert [r[0] for r in rows] == [f'{sid}/{k}' for k in range(6)]
        print('interval', change_every, 'markers', count, 'polls', polls, 'hits', hits,
              'bytes', size, 'sha', hashes[0].hexdigest(), 'off/on/shadow ms/marker',
              [v / count / 1e6 for v in cpu], 'common write ms/marker', write_cpu / count / 1e6)

@pytest.mark.asyncio
async def test_subscription_never_reuses_a_changed_policy(tmp_path, monkeypatch):
    from agent import redact_phone_policy
    from gateway import session_listing

    async with viewer(tmp_path, monkeypatch, 'on') as (_, conn, ws):
        views = conn.revision_views
        first = await send(conn, ws, 1)
        pending = await prepare(conn, ws, 2)
        monkeypatch.setattr(redact_phone_policy, 'display_revision', lambda: ('changed',))
        assert await ws.write_async(pending)
        assert ws.ws.sent[-1] == first.replace('"id": 1', '"id": 2', 1)
        await send(conn, ws, 3)
        assert views.renders == 2
        conn.authority.adopt_agent('chat0000', 2, object())
        await send(conn, ws, 4)
        assert views.renders == 3
        rule = session_listing.owner_rule()
        from dataclasses import replace
        monkeypatch.setattr(session_listing, 'owner_rule', lambda: replace(rule, host_subject='new-subject'))
        await send(conn, ws, 5)
        assert views.renders == 4
        assert len(views.cache._held) == 1


@pytest.mark.asyncio
async def test_shadow_compares_rendered_bytes_without_serving_them(tmp_path, monkeypatch):
    async with viewer(tmp_path, monkeypatch, 'shadow') as (_, conn, ws):
        views = conn.revision_views
        first = await send(conn, ws, 1)
        page = next(iter(views.cache._held.values()))
        monkeypatch.setattr(page, 'clean', 'not the page')
        assert await send(conn, ws, 2) == first.replace('"id": 1', '"id": 2', 1)
        assert (views.comparisons, views.mismatches) == (2, 1)


@pytest.mark.asyncio
async def test_external_writer_and_authorization_at_send(tmp_path, monkeypatch):
    from contextlib import closing
    import sqlite3
    from tests.fixtures.storage_holder import raw_holder
    from gateway.session_controls import AuthorityConnection

    async with viewer(tmp_path, monkeypatch, 'on') as (store, conn, ws):
        await send(conn, ws, 1)
        pending = await prepare(conn, ws, 2)
        with closing(sqlite3.connect(raw_holder(store.persistence).db_path)) as other, other:
            other.execute('INSERT INTO state_meta(key,value) VALUES (?,?)',
                          ('gateway.history_control.v1.chat0001', '["home","another-owner"]'))
        assert await ws.write_async(pending)
        assert 'chat0001' not in ws.ws.sent[-1]
        pending = await prepare(conn, ws, 3)
        conn.authority._native_legacy_transports.clear()
        assert await ws.write_async(pending)
        assert json.loads(ws.ws.sent[-1])['result']['sessions'] == []
        for permissions, reason in [([], 'permission_denied'), (['session:read'], None)]:
            peer = AuthorityConnection(conn.authority, ws, {**conn._identity, 'capabilities': permissions})
            try:
                reply = json.loads(await send(peer, ws, 4))
                if reason:
                    assert reply['error']['message'] == reason
                else:
                    assert reply['result']['sessions'] == []
                assert not peer.revision_views.cache._held
            finally:
                await peer.close()

@pytest.mark.asyncio
async def test_untrusted_shape_and_policy_race(tmp_path, monkeypatch):
    from agent import redact_phone_policy
    from gateway import session_listing

    async with viewer(tmp_path, monkeypatch, 'on') as (_, conn, ws):
        await send(conn, ws, 1, limit=1)
        bad = json.loads(await send(conn, ws, 2, limit=True))
        assert bad['error']['message'] == 'invalid_params'
        current = [1]
        original = session_listing._page_visible

        def race(*args):
            current[0] = 2
            return original(*args)

        monkeypatch.setattr(redact_phone_policy, 'display_revision', lambda: current[0])
        await send(conn, ws, 3, limit=1)
        monkeypatch.setattr(session_listing, '_page_visible', race)
        await send(conn, ws, 4, limit=1)
        assert current[0] == 2
        assert conn.revision_views.discarded >= 1


@pytest.mark.asyncio
async def test_schema_loss_and_new_owner_do_not_reuse_bytes(tmp_path, monkeypatch):
    from contextlib import closing
    import sqlite3
    from tests.fixtures.storage_holder import raw_holder

    async with viewer(tmp_path, monkeypatch, 'on') as (store, conn, ws):
        await send(conn, ws, 1)
        holder = raw_holder(store.persistence)
        with closing(sqlite3.connect(holder.db_path)) as other, other:
            other.execute('DROP TRIGGER session_row_revision_update')
            other.execute("UPDATE sessions SET title='new owner' WHERE id='chat0000'")
        assert 'new owner' in await send(conn, ws, 2)
        with closing(sqlite3.connect(holder.db_path)) as other, other:
            other.execute("UPDATE sessions SET title='second change' WHERE id='chat0000'")
        assert 'second change' in await send(conn, ws, 22)
        assert conn.revision_views.hits == 0
        with closing(sqlite3.connect(holder.db_path)) as other, other:
            other.execute('UPDATE runtime_epoch SET epoch=epoch+1')
        await send(conn, ws, 3)
        assert conn.revision_views.hits == 0

@pytest.mark.asyncio
async def test_commit_hint_only_changes_scheduling(tmp_path, monkeypatch):
    from gateway.session_controls import AuthorityConnection

    async with viewer(tmp_path, monkeypatch, 'on') as (store, conn, ws):
        peer = AuthorityConnection(conn.authority, ws, conn._identity)
        try:
            for client in (conn, peer):
                await send(client, ws, 1)
                await send(client, ws, 2)
                assert client.revision_views.prepared == 1
            assert conn.revision_views.feed is peer.revision_views.feed
            for tick in range(4):
                title = f'commit {tick}'
                store.persistence.sessions.set_title('chat0002', title)
                for client in (peer, conn):
                    assert title in await send(client, ws, tick + 3)
            for client in (conn, peer):
                assert client.revision_views.prepared == 5
                assert client.revision_views.direct >= 1
        finally:
            await peer.close()

@pytest.mark.asyncio
async def test_sparse_changed_rows_and_capacity(tmp_path, monkeypatch):
    async with viewer(tmp_path, monkeypatch, 'on') as (store, conn, ws):
        views = conn.revision_views
        await send(conn, ws, 1)
        await send(conn, ws, 2)
        store.persistence.sessions.set_title('chat0001', 'changed 🦎 "sessions": []')
        wire = await send(conn, ws, 3)
        assert wire == json.dumps(await conn.dispatch(request(3)), ensure_ascii=False)
        assert views.cache.reused_rows == 3
        monkeypatch.setattr(views.cache, 'byte_limit', 128)
        await send(conn, ws, 4, query='changed')
        assert views.cache._size == 0
        assert not views.cache._held


@pytest.mark.asyncio
async def test_restart_reopens_without_a_view(tmp_path, monkeypatch):
    from gateway.session_authority import initialize_session_authority
    from gateway.session_controls import AuthorityConnection
    from gateway import turn_carry
    from tests.fixtures.storage_seed import seed_session, seed_messages

    async with viewer(tmp_path, monkeypatch, 'on') as (store, conn, ws):
        authority = conn.authority
        runner = authority.runner
        runner.session_authority = authority
        for n in range(40):
            sid = f'child-{n}'
            seed_session(store.persistence, sid, 'subagent', model_config={'_delegate_from': 'chat0001'})
            seed_messages(store.persistence, sid, {'role': 'assistant', 'content': f'marker/{n}'})
        first = await send(conn, ws, 1)
        await send(conn, ws, 2)
        assert conn.revision_views.hits == 1
        pending = await prepare(conn, ws, 3)
        turn_carry._carry_listing_verdicts(runner)
        authority.retired = True
        await conn.close()
        successor = await initialize_session_authority(runner, profile_id=str(tmp_path), instance_id='new')
        assert successor.epoch != authority.epoch
        peer = AuthorityConnection(successor, ws, {**conn._identity, 'instance_id': 'new'})
        try:
            assert await send(peer, ws, 1) == first
            assert peer.revision_views.hits == 0
            assert await ws.write_async(pending)
            assert not json.loads(ws.ws.sent[-1]).get('result', {}).get('sessions')
        finally:
            await peer.close()

@pytest.mark.asyncio
async def test_recreated_trigger_does_not_certify_old_rows(tmp_path, monkeypatch):
    from contextlib import closing
    import sqlite3
    from tests.fixtures.storage_holder import raw_holder

    async with viewer(tmp_path, monkeypatch, 'on') as (store, conn, ws):
        await send(conn, ws, 1)
        holder = raw_holder(store.persistence)
        with closing(sqlite3.connect(holder.db_path)) as other, other:
            sql = other.execute("SELECT sql FROM sqlite_master WHERE name='session_row_revision_update'").fetchone()[0]
            other.execute('DROP TRIGGER session_row_revision_update')
            other.execute("UPDATE sessions SET title='changed externally' WHERE id='chat0000'")
            other.execute(sql)
        assert 'changed externally' in await send(conn, ws, 2)

@pytest.mark.asyncio
async def test_non_socket_callers_receive_isolated_snapshots(tmp_path, monkeypatch):
    async with viewer(tmp_path, monkeypatch, 'on') as (_, conn, ws):
        reply = await conn.dispatch(request(1))
        assert len(reply['result']['sessions']) == 4
        reply['result']['sessions'].clear()
        assert len((await conn.dispatch(request(2)))['result']['sessions']) == 4
        assert conn.revision_views.renders == 1
        assert conn.revision_views.hits == 1
        assert len(json.loads(await send(conn, ws, 3))['result']['sessions']) == 4


@pytest.mark.asyncio
async def test_shadow_failure_is_observational(tmp_path, monkeypatch):
    async with viewer(tmp_path, monkeypatch, 'shadow') as (_, conn, ws):
        first = await send(conn, ws, 1)

        def unavailable(*args):
            raise OSError('scope temporarily unavailable')

        monkeypatch.setattr(conn.revision_views, 'scope', unavailable)
        assert await send(conn, ws, 2) == first.replace('"id": 1', '"id": 2', 1)
        assert conn.revision_views.mismatches == 1

@pytest.mark.asyncio
async def test_explicit_home_rechecks_native_access_and_unknown_mode_is_off(tmp_path, monkeypatch):
    from gateway.session_controls import AuthorityConnection
    from hermes_cli.profiles import profile_matches_home

    async with viewer(tmp_path, monkeypatch, 'unknown') as (_, control, ws):
        assert control.revision_views is None
        monkeypatch.setenv('TALARIA_REVISION_VIEWS', 'on')
        conn = AuthorityConnection(control.authority, ws, control._identity)
        try:
            assert profile_matches_home('default', tmp_path)
            first = await send(conn, ws, 1, profile='default')
            assert first == await send(control, ws, 1, profile='default')
            pending = await prepare(conn, ws, 2, profile='default')
            conn.authority._native_legacy_transports.pop(conn.actor.transport_id)
            assert await ws.write_async(pending)
            assert json.loads(ws.ws.sent[-1])['result']['sessions'] == []
        finally:
            await conn.close()


@pytest.mark.asyncio
@pytest.mark.parametrize('mode', ['shadow', 'on'])
async def test_churn_keeps_the_last_proven_page(tmp_path, monkeypatch, mode):
    from tests.fixtures.storage_seed import seed_messages, seed_session

    async with viewer(tmp_path, monkeypatch, mode) as (store, conn, ws):
        db = store.persistence
        seed_session(db, 'worker', 'subagent', model_config={'_delegate_from': 'chat0003'})
        for n in range(3):
            db.sessions.set_title('chat0003', f'change {n}')
            last = await send(conn, ws, 1)
        views = conn.revision_views
        assert views.direct
        seed_messages(db, 'worker', {'role': 'assistant', 'content': 'unrelated'})
        assert await send(conn, ws, 1) == last
        assert views.renders == 3
        assert not views.mismatches


@pytest.mark.asyncio
@pytest.mark.parametrize('mode', ['shadow', 'on'])
async def test_wide_picker_retains_bounded_text_without_losing_rows(tmp_path, monkeypatch, mode):
    async with viewer(tmp_path, monkeypatch, mode, 540) as (store, conn, ws):
        store.persistence.sessions.set_title('chat0001', 'wide 🦎')
        views = conn.revision_views
        monkeypatch.setattr(views.cache, 'byte_limit', 420_000)
        first = await send(conn, ws, 1, limit=20000)
        assert 'wide 🦎' in first
        assert await send(conn, ws, 1, limit=20000) == first
        assert views.renders == 1
        assert not views.mismatches
        assert 0 < views.cache._size <= views.cache.byte_limit
        assert isinstance(next(iter(views.cache._held.values())).clean, bytes)
        assert json.dumps(await conn.dispatch(request(1, limit=20000)), ensure_ascii=False) == first
        assert views.renders == 1


@pytest.mark.asyncio
async def test_shadow_compares_the_cached_wire_text_without_reencoding(tmp_path, monkeypatch):
    from tui_gateway.transport import EncodedFrame

    async with viewer(tmp_path, monkeypatch, 'shadow') as (_, conn, ws):
        first = await send(conn, ws, 1)
        encoded = []
        dumps = json.dumps

        def count(obj, *args, **kwargs):
            if isinstance(obj, EncodedFrame) and 'sessions' in obj:
                encoded.append(1)
            return dumps(obj, *args, **kwargs)

        monkeypatch.setattr(json, 'dumps', count)
        assert await send(conn, ws, 1) == first
        assert not encoded
        assert conn.revision_views.comparisons == 2
        assert not conn.revision_views.mismatches
