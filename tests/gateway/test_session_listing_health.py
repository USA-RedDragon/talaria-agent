import asyncio

import pytest

from tests.gateway.fixtures.loop_health import heartbeat_during, held_lock
from tests.gateway.test_session_subagent_finished_roster import _two_chats


@pytest.mark.asyncio
@pytest.mark.parametrize('method', ['session.list', 'session.active_list'])
async def test_session_listing_keeps_loop_responsive(tmp_path, monkeypatch, method):
    async with _two_chats(tmp_path, monkeypatch) as (connection, authority, ref, _, _, _):
        warm = await connection.dispatch({'id': 0, 'method': method, 'params': {}})
        assert 'result' in warm
        lock = authority.sessions[ref.session_id].event_stream.lock
        async with held_lock(lock) as release:
            work = asyncio.create_task(connection.dispatch({'id': 1, 'method': method, 'params': {}}))
            try:
                await heartbeat_during(work)
            finally:
                release.set()
                result = await work
        assert ref.session_id in {row['id'] for row in result['result']['sessions']}


@pytest.mark.asyncio
async def test_session_replay_keeps_loop_responsive(tmp_path, monkeypatch):
    async with _two_chats(tmp_path, monkeypatch) as (connection, authority, ref, _, _, _):
        stream = authority.sessions[ref.session_id].event_stream
        epoch, sequence = stream.watermark()
        async with held_lock(stream.lock) as release:
            work = asyncio.create_task(connection.events_since(ref, {'replay_epoch': epoch, 'last_sequence': sequence}))
            try:
                await heartbeat_during(work)
            finally:
                release.set()
                result = await work
        assert not result['snapshot_required']
