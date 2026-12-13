"""``subagent.list`` also names the chat's finished subagents, from stored data, so they outlive a reload.

The live roster forgets a child when it ends. A viewer that reloads (or leaves a chat and returns) then
lost every finished subagent. The finished ones are read from the chat's stored delegate children
(``source='subagent'`` sessions that descend from it) joined with the durable subagent record, and only the
chat's own: another chat's children, with a same-looking marker, never appear.
"""
from contextlib import asynccontextmanager
from pathlib import Path

import pytest

from gateway.config import GatewayConfig
from gateway.run import GatewayRunner
from gateway.run_runtime import initialize_gateway_runtime
from gateway.runtime_ownership import process_ownership
from gateway.session_ancillary import physical_target
from gateway.session_authorities import owner_scope
from gateway.session_controls import AuthorityConnection
from gateway.session_local import create_local_session
from gateway.session_persistence import authority_persistence
from persistence_assembly import close_stores_under
from tests.fixtures.storage_seed import seed_messages, seed_session


def _child(store, session_id, parent, subagent_id, goal, *, end_reason='agent_close', model='m-1'):
    seed_session(store, session_id, 'subagent', parent_session_id=parent, model=model,
                 model_config={'_delegate_from': parent, '_subagent_id': subagent_id, '_delegate_goal': goal},
                 end_reason=end_reason)
    seed_messages(store, session_id, {'role': 'user', 'content': goal})


@pytest.mark.asyncio
async def test_finished_subagents_are_listed_from_stored_data_and_only_this_chats(tmp_path, monkeypatch):
    async with _two_chats(tmp_path, monkeypatch) as (connection, authority, mine, other, mine_sid, other_sid):
        store = authority_persistence(authority)
        _child(store, 'c-ok', mine_sid, 'sa-0-ok', 'MINE_OK_GOAL')
        _child(store, 'c-stopped', mine_sid, 'sa-0-stopped', 'MINE_STOPPED_GOAL', end_reason='interrupted', model='m-2')
        _child(store, 'c-other', other_sid, 'sa-0-other', 'OTHER_CHAT_GOAL')

        reply = await connection.dispatch({'id': 1, 'method': 'subagent.list', 'params': {'session_id': mine.session_id}})
        result = reply.get('result')
        assert result is not None, reply
        finished = {row['subagent_id']: row for row in result['finished']}
        assert set(finished) == {'sa-0-ok', 'sa-0-stopped'}, finished
        ok = finished['sa-0-ok']
        assert (ok['goal'], ok['model'], ok['child_session_id']) == ('MINE_OK_GOAL', 'm-1', 'c-ok')
        assert ok['started_at'] and ok['ended_at'] and ok['status'] == 'completed'
        assert finished['sa-0-stopped']['status'] == 'interrupted'
        assert 'OTHER_CHAT_GOAL' not in str(result)

        reply = await connection.dispatch({'id': 2, 'method': 'subagent.list', 'params': {'session_id': other.session_id}})
        assert [row['subagent_id'] for row in reply['result']['finished']] == ['sa-0-other']


def _receipt(home, proc_id, route, owner, command, output, *, exit_code=0):
    import json
    directory = home / 'logs' / 'process-results'
    directory.mkdir(parents=True, exist_ok=True)
    (directory / f'{proc_id}.json').write_text(json.dumps({
        'id': proc_id, 'command': command, 'cwd': '/', 'task_id': owner, 'owner_task_id': owner,
        'session_key': route, 'parent_session_id': owner, 'started_at': 1000.0, 'exit_code': exit_code,
        'completion_reason': 'exited', 'termination_source': '', 'notify_on_complete': False, 'output': output}))


@pytest.mark.asyncio
async def test_a_finished_background_command_outlives_the_registry_and_is_only_this_chats(tmp_path, monkeypatch):
    async with _two_chats(tmp_path, monkeypatch) as (connection, authority, mine, other, mine_sid, other_sid):
        from hermes_constants import get_hermes_home
        home = get_hermes_home()
        _receipt(home, 'proc_mine', authority.sessions[mine.session_id].route, mine_sid, 'sleep 1; echo MINE_OUT', 'MINE_OUT\n')
        _receipt(home, 'proc_other', authority.sessions[other.session_id].route, other_sid, 'echo OTHER_OUT', 'OTHER_OUT\n')

        reply = await connection.dispatch({'id': 1, 'method': 'process.list', 'params': {'session_id': mine.session_id}})
        rows = reply['result']['processes']
        assert [r['session_id'] for r in rows] == ['proc_mine'], reply
        assert rows[0]['status'] == 'exited' and rows[0]['exit_code'] == 0 and 'MINE_OUT' in rows[0]['output_tail']
        assert rows[0]['started_epoch'] == 1000.0 and rows[0]['exited_at']
        assert 'OTHER_OUT' not in str(reply)


@asynccontextmanager
async def _two_chats(tmp_path, monkeypatch):
    from gateway import run
    monkeypatch.setattr(run, '_load_gateway_config', lambda *a: {
        'platform_toolsets': {'cli': [], 'tui': []},
        'model': {'provider': 'custom', 'base_url': 'http://127.0.0.1:9/v1', 'api_key': 'loopback-only'}})
    root = tmp_path / '.hermes'
    root.mkdir(mode=0o700)
    monkeypatch.setattr(Path, 'home', lambda: tmp_path)
    monkeypatch.setenv('HERMES_HOME', str(root))
    config = GatewayConfig()
    config.multiplex_profiles = True
    config._runtime_profile_homes = (('default', root),)
    runner = GatewayRunner(config)
    process_ownership.reserve([root])
    connection = None
    try:
        await initialize_gateway_runtime(runner)
        authority = runner.session_authorities.for_home(root)
        connection = AuthorityConnection(authority, object(), {'user_id': 'human'})
        with owner_scope(authority):
            mine = create_local_session(authority, connection.actor, dict(
                request_id='mine', source='tui', cwd=str(tmp_path), model='default-a', toolsets=[]))
            other = create_local_session(authority, connection.actor, dict(
                request_id='other', source='tui', cwd=str(tmp_path), model='default-a', toolsets=[]))
        yield connection, authority, mine, other, physical_target(authority, mine), physical_target(authority, other)
    finally:
        if connection is not None:
            await connection.close()
        for authority in list(getattr(runner, 'session_authorities', []) or []):
            close_stores_under(authority.persistence.scope.profile_dir)
        process_ownership.release(root)
