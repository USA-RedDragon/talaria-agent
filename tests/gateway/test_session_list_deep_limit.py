"""``session.list`` answers a read of a whole history, so the hub can find chats past the newest page.

Invariants:
  1. A stored listing with limit 20000 is accepted and returns every row, not only the first 200.
  2. A limit of 0 or past 20000 is still refused (``invalid_params``).
  3. The live listing takes the same limit.
"""
import pytest
from tests.fixtures.legacy_seed import append_message, create_session, end_session


async def _native(tmp_path, monkeypatch, count):
    from gateway import run
    from gateway.config import GatewayConfig
    from gateway.session import SessionStore
    from gateway.session_authority import initialize_session_authority
    from gateway.session_controls import AuthorityConnection
    from types import SimpleNamespace

    monkeypatch.setenv('HERMES_HOME', str(tmp_path))
    monkeypatch.setattr(run, '_load_gateway_config', lambda config_path=None: {'platform_toolsets': {'cli': []}})
    store = SessionStore(tmp_path / 'sessions', GatewayConfig())
    db = store.persistence
    for n in range(count):
        sid = f'chat{n:04d}'
        create_session(db, sid, source='cli', model='m', cwd=str(tmp_path))
        append_message(db, sid, 'user', f'{sid} question')
        append_message(db, sid, 'assistant', f'{sid} answer')
        end_session(db, sid, 'cli_exit')
    runner = SimpleNamespace(session_store=store, _session_db=db, adapters={}, _draining=False,
                             _cached_agent_for=lambda route: None)
    runner._adapter_for_source = lambda source: runner.adapters.get(source.platform)
    authority = await initialize_session_authority(runner, profile_id=str(tmp_path), instance_id='owner')
    native = AuthorityConnection(authority, object(), {'provider': 'local', 'user_id': 'native',
        'profile_id': str(tmp_path), 'instance_id': 'owner'})
    return store, native


@pytest.mark.asyncio
async def test_legacy_page_checks_ownership_in_bulk_after_a_write(tmp_path, monkeypatch):
    from tests.fixtures.storage_holder import raw_holder
    from tests.gateway.test_session_list_scale import _statements

    store, native = await _native(tmp_path, monkeypatch, 60)
    try:
        async def page():
            reply = await native.dispatch({'id': 1, 'method': 'session.list', 'params': {'scope': 'stored', 'limit': 200}})
            return {row['session_id'] for row in reply['result']['sessions']}

        before = await page()
        assert len(before) == 60
        raw_holder(store.persistence)._execute_write(lambda conn: conn.execute(
            'INSERT INTO state_meta(key,value) VALUES(?,?)',
            ('gateway.history_control.v1.chat0003', '["home","another-owner"]')))
        with _statements(monkeypatch) as statements:
            assert await page() == before - {'chat0003'}
        assert len(statements) < 20
    finally:
        await native.close()
        store.close_all_db_handles()


@pytest.mark.asyncio
async def test_a_deep_stored_listing_reads_past_the_first_200(tmp_path, monkeypatch):
    store, native = await _native(tmp_path, monkeypatch, 230)
    try:
        async def listing(**params):
            return await native.dispatch({'id': 1, 'method': 'session.list', 'params': {'scope': 'stored', **params}})

        reply = await listing(limit=200, picker=True)
        assert len(reply['result']['sessions']) == 200
        reply = await listing(limit=20000, picker=True)
        assert 'result' in reply, reply
        assert len(reply['result']['sessions']) == 230
        assert (await listing(limit=20000, include_hidden=True))['result']['sessions']
        for bad in (0, 20001):
            assert (await listing(limit=bad)).get('error'), bad
        live = await native.dispatch({'id': 2, 'method': 'session.list', 'params': {'scope': 'live', 'limit': 20000}})
        assert 'result' in live, live
    finally:
        await native.close()
        store.close_all_db_handles()
