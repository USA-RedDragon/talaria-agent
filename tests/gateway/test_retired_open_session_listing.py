"""A local chat that left memory while its row is open still lists, as resumable."""
from types import SimpleNamespace

import pytest

from gateway.session_contract import SessionActor

_CAPS = frozenset({'session:create', 'session:read', 'session:submit'})


@pytest.fixture
def make_authority(tmp_path, monkeypatch):
    from gateway import run
    from gateway.config import GatewayConfig
    from gateway.session import SessionStore
    from gateway.session_authority import initialize_session_authority
    monkeypatch.setattr(run, '_load_gateway_config', lambda: {'platform_toolsets': {'cli': []}})

    async def build():
        store = SessionStore(tmp_path / 'sessions', GatewayConfig())
        runner = SimpleNamespace(session_store=store, _session_db=store.persistence, adapters={}, _draining=False)
        return await initialize_session_authority(runner, profile_id=str(tmp_path / 'home'), instance_id='i')
    return build


def _create(authority, request_id):
    from gateway.session_local import create_local_session
    actor = SessionActor('owner', authority.profile_id, _CAPS, 'socket')
    return create_local_session(authority, actor, {'request_id': request_id, 'source': 'gui', 'cwd': '/',
                                                  'model': 'frozen', 'toolsets': []})


def _retire(authority, sid):
    from gateway.session_retirement import retire_idle
    from gateway.session_viewer_close import _physical_target
    live = authority.sessions[sid]
    assert retire_idle(authority, sid, live, _physical_target(authority, sid))
    assert sid not in authority.sessions


@pytest.mark.asyncio
async def test_an_open_chat_that_retired_from_memory_is_still_offered(make_authority):
    authority = await make_authority()
    from gateway.session_listing import _stored_closed
    ref = _create(authority, 'reopened')
    from gateway.session_local_recovery import restorable_receipt
    _receipt, entry = restorable_receipt(authority, ref.session_id)
    assert authority.persistence.sessions.get(entry.session_id).ended_at is None
    _retire(authority, ref.session_id)
    actor = SessionActor('owner', authority.profile_id, _CAPS, 'peer')
    assert _stored_closed(authority, actor, ref.session_id)


@pytest.mark.asyncio
async def test_an_open_chat_with_queued_input_is_not_offered_as_stored(make_authority):
    from gateway.session_listing import _stored_closed
    authority = await make_authority()
    sid = _create(authority, 'queued').session_id
    authority.persistence.admissions.admit(epoch=authority.epoch, principal_id=authority.sessions[sid].source.user_id,
                                           session_id=sid, request_id='r1', payload={'text': 'queued'})
    authority.sessions.pop(sid)
    actor = SessionActor('owner', authority.profile_id, _CAPS, 'peer')
    assert not _stored_closed(authority, actor, sid)
