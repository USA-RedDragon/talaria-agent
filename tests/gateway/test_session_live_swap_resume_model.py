"""A live model swap that ends its turn with no follow-up still shows its model after a resume."""
import asyncio
import json
import threading
from types import SimpleNamespace

import pytest

from tests.fixtures.storage_read import session_row
from tests.gateway.fixtures.storage_handles import storage_handle
from tests.gateway.test_session_live_model_swap import _fake_agent
from tests.gateway.test_session_mutation_model_busy import _mutate
from tests.waiting import async_wait_until

pytestmark = pytest.mark.usefixtures('authority_cwd_in_tmp')


def _owner(tmp_path, monkeypatch, handle):
    """A busy-test owner whose session follows a real profile config (a hub chat), no model pinned."""
    from gateway import run
    from gateway.config import GatewayConfig
    from gateway.run_turn_prepare import GatewayTurnPrepareMixin
    from gateway.session import SessionStore
    from gateway.session_authority import SessionAuthority
    from gateway.session_controls import AuthorityConnection
    from gateway.session_local import create_local_session
    from hermes_cli import model_switch
    from hermes_constants import get_hermes_home
    home = get_hermes_home()
    home.mkdir(parents=True, exist_ok=True)
    monkeypatch.setattr(run, '_hermes_home', home)
    (home / 'config.yaml').write_text(json.dumps({'model': {
        'provider': 'custom', 'base_url': 'http://127.0.0.1:9/v1', 'api_key': 'k'}}))
    monkeypatch.setattr(model_switch, 'switch_model', lambda **k: model_switch.ModelSwitchResult(
        success=True, new_model=k['raw_input'], target_provider='custom', base_url='http://127.0.0.1:9/v1'))
    store = SessionStore(tmp_path / 'sessions', GatewayConfig())
    db = store.persistence
    runner = SimpleNamespace(session_store=store, _session_db=db, adapters={}, _draining=False,
                             _evict_cached_agent=lambda route: None, _cached_agent_for=lambda route: None,
                             _handle_message=handle)
    runner._resolve_session_agent_runtime = lambda **k: GatewayTurnPrepareMixin._resolve_session_agent_runtime(
        runner, **k)
    runner._adapter_for_source = lambda source: runner.adapters.get(source.platform)
    authority = SessionAuthority(runner, profile_id='owned', instance_id='owner',
                                 persistence=storage_handle(db.scope.profile_dir),
                                 epoch=db.runtime.begin_epoch(instance_id='owner'))
    runner.session_authority = authority
    owner = AuthorityConnection(authority, object(), {'user_id': 'human'})
    ref = create_local_session(authority, owner.actor, dict(
        request_id='m', source='gui', cwd=str(tmp_path), toolsets=[], follow_profile_config=True, model='created'))
    return store, db, authority, owner, ref


@pytest.mark.asyncio
async def test_a_resume_between_a_live_swap_and_its_commit_shows_the_swapped_model(tmp_path, monkeypatch):
    """The turn ended, its boundary commit has not landed (the session was still busy), and a resume's policy
    refresh evicted the swapped agent: the header must name the model the chat runs, not no model or the old one."""
    from gateway import session_deferred_pick
    from gateway.session_contract import Submission
    from gateway.session_live_switch import live_switch_hook
    started, release = threading.Event(), asyncio.Event()

    async def handle(event):
        started.set()
        await release.wait()
        return 'ok'
    store, db, authority, owner, ref = _owner(tmp_path, monkeypatch, handle)
    agent = _fake_agent()
    hook = live_switch_hook(authority, ref.session_id)
    real_commit = session_deferred_pick._commit

    def approved():
        stored = db.runtime.deferred_pick(ref.session_id)
        return stored is not None and 'approved' in stored.pick

    async def resume(request_id):
        return (await owner.dispatch({'id': request_id, 'method': 'session.resume',
                                      'params': {'session_id': ref.session_id}}))['result']
    try:
        turn = await authority.submit(owner.actor, Submission('running', ref, {'text': 'RUNNING'}, 'queue'))
        await async_wait_until(started.is_set, timeout=10, what='the turn is running')
        assert (await _mutate(owner, db, ref, 'pick', 'swapped'))['result']['status'] == 'deferred'
        await async_wait_until(approved, timeout=10, what='the pick is approved')
        await asyncio.to_thread(hook, agent)
        assert [s['new_model'] for s in agent.swaps] == ['swapped']

        async def busy(*args):
            return None  # the commit waits for the next boundary, as a still-held transcript does
        monkeypatch.setattr(session_deferred_pick, '_commit', busy)
        release.set()
        await async_wait_until(lambda: db.admissions.get(admission_id=turn.admission_id).status == 'terminal',
                               timeout=10, what='the turn ended')
        assert db.runtime.deferred_pick(ref.session_id).pick['live_applied'] == 'swapped'
        assert session_row(db, ref.session_id)['model'] == 'created'  # nothing durable yet
        info = (await resume(3))['info']
        assert info['model'] == 'swapped', info
        # The pending slot is not a second source of truth: once the commit lands it is consumed, and the
        # stored policy answers on its own.
        monkeypatch.setattr(session_deferred_pick, '_commit', real_commit)
        await session_deferred_pick.apply_deferred_pick(authority, ref, authority.sessions[ref.session_id])
        assert db.runtime.deferred_pick(ref.session_id) is None
        assert session_row(db, ref.session_id)['model'] == 'swapped'
        assert (await resume(4))['info']['model'] == 'swapped'
    finally:
        release.set()
        await owner.close()
        store.close_all_db_handles()
