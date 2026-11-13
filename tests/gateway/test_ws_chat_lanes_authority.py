"""A prompt.submit that waits for its chat's mutation lock holds only that chat's frames.

A hub socket carries every chat of a user. On the serial lane a submit parked on one chat's
``mutation_lock`` (a turn-start claim, a model switch) left every later frame on the socket
unanswered: ``session.list`` and another chat's submit timed out behind it.

The real ``handle_ws`` lanes and a real session authority; only the chat's lock is held by the test.
"""
import asyncio
import json

import pytest

from tests.gateway.test_surface_admission import _authority
from tests.fixtures.legacy_seed import create_session


class _Socket:
    def __init__(self, authority):
        self.scope = {'hermes.session_authority': authority}
        self.inbound = asyncio.Queue()
        self.replies = {}
        self.arrived = asyncio.Event()

    async def accept(self, **_kw):
        pass

    async def send_text(self, line):
        for part in line.splitlines():
            frame = json.loads(part)
            if 'id' in frame and 'method' not in frame:
                self.replies[frame['id']] = frame
                self.arrived.set()

    async def receive_text(self):
        frame = await self.inbound.get()
        if frame is None:
            from tui_gateway.ws import _WebSocketDisconnect
            raise _WebSocketDisconnect()
        return json.dumps(frame)

    async def close(self, **_kw):
        pass

    def send(self, request_id, method, **params):
        self.inbound.put_nowait({'jsonrpc': '2.0', 'id': request_id, 'method': method, 'params': params})

    async def reply(self, request_id, timeout=10):
        async def arrived():
            while request_id not in self.replies:
                self.arrived.clear()
                await self.arrived.wait()
            return self.replies[request_id]
        return await asyncio.wait_for(arrived(), timeout)


@pytest.mark.asyncio
async def test_a_submit_waiting_for_its_chats_lock_does_not_hold_the_rest_of_the_socket(tmp_path, monkeypatch):
    from gateway.config import Platform
    from gateway.session import SessionSource
    from gateway.session_authority import LiveSession
    from tui_gateway import server
    from tui_gateway import ws as ws_mod

    monkeypatch.setattr(ws_mod, '_start_backend_liveness', lambda: None)
    monkeypatch.setattr(server, '_ensure_skin_watcher', lambda: None)
    monkeypatch.setattr(server, '_ensure_lease_watcher', lambda: None)
    monkeypatch.setattr(server, '_WS_ORPHAN_REAP_GRACE_S', 0)
    answered = []

    async def answer(event):
        answered.append(event.text)
        return 'ok'
    authority = await _authority(tmp_path, monkeypatch, answer)
    create_session(authority.persistence, 't', source='telegram')
    authority.sessions['t'] = LiveSession(SessionSource(platform=Platform.TELEGRAM, chat_id='d'), 't')

    sock = _Socket(authority)
    task = asyncio.create_task(ws_mod.handle_ws(sock, auth_identity={'user_id': 'owner'}))
    lock = authority.sessions['s'].mutation_lock
    try:
        for sid in ('s', 't'):
            sock.send(f'resume-{sid}', 'session.resume', session_id=sid)
            assert 'result' in await sock.reply(f'resume-{sid}'), sock.replies[f'resume-{sid}']
        await lock.acquire()  # a turn-start claim or a model switch on chat s
        try:
            sock.send('stuck', 'prompt.submit', session_id='s', submission_id='stuck', text='to s')
            sock.send('list', 'session.list')
            sock.send('other', 'prompt.submit', session_id='t', submission_id='other', text='to t')
            listed = await sock.reply('list', timeout=5)
            assert 'result' in listed, listed
            other = await sock.reply('other', timeout=5)
            assert other.get('result', {}).get('status') == 'queued', other
            assert 'stuck' not in sock.replies
        finally:
            lock.release()
        stuck = await sock.reply('stuck')
        assert stuck.get('result', {}).get('status') == 'queued', stuck
        for sid in ('s', 't'):
            await authority.sessions[sid].task
    finally:
        sock.inbound.put_nowait(None)
        await asyncio.wait_for(task, 30)
    assert sorted(answered) == ['to s', 'to t']
