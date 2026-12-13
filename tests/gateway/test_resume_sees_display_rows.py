"""A display-only row written after a resume read is in the next resume (the cached lineage read moves with it)."""
from types import SimpleNamespace

import pytest

from gateway.session_authority import SessionAuthority
from gateway.session_controls import AuthorityConnection
from gateway.session_local import create_local_session
from tests.fixtures.storage_seed import seed_messages
from tests.gateway.fixtures.storage_handles import storage_handle


@pytest.mark.asyncio
async def test_a_command_row_stored_after_a_resume_shows_in_the_next_resume(tmp_path, monkeypatch):
    from gateway import run
    from gateway.config import GatewayConfig
    from gateway.session import SessionStore
    from gateway.session_display_rows import record_command

    monkeypatch.setattr(run, '_load_gateway_config', dict)
    store = SessionStore(tmp_path / 'sessions', GatewayConfig())
    db = store.persistence
    epoch = db.runtime.begin_epoch(instance_id='owner')
    runner = SimpleNamespace(session_store=store, _session_db=db, adapters={}, _draining=False,
                             _evict_cached_agent=lambda route: None,
                             _resolve_session_agent_runtime=lambda **k: ('frozen', {}))
    authority = SessionAuthority(runner, profile_id=str(tmp_path), instance_id='owner',
                                 persistence=storage_handle(db.scope.profile_dir), epoch=epoch)
    owner = AuthorityConnection(authority, object(), {'user_id': 'human'})
    ref = create_local_session(authority, owner.actor, dict(request_id='rows', source='cli', cwd=str(tmp_path),
                                                              model='frozen', toolsets=[]))
    seed_messages(db, ref.session_id, {'role': 'user', 'content': 'hello'})
    seed_messages(db, ref.session_id, {'role': 'assistant', 'content': 'hi'})

    from gateway.session_local_recovery import local_history, prepare_history

    async def shown():
        prepared = await prepare_history(authority, ref)
        return [m.get('display_kind') for m in local_history(authority, ref, prepared)]

    before = await shown()
    assert 'slash_command' not in before
    assert await record_command(authority, ref.session_id, '/usage', 'tokens')
    assert 'slash_command' in await shown()
