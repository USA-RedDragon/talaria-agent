"""A background command the user stops from the hub sidebar reaches the agent that started it.

``process.kill`` (the sidebar's Stop) is the user's action, not the agent's: the chat is told once, whatever the
command's ``notify_on_complete``. Idle chat: the notice runs as one turn (Hermes-authored, the card says the user
stopped it). Running turn: the notice rides the turn's next tool result (the steer transfer), never interrupts
it, and does not run a second time after the turn. An agent's own kill adds nothing. Real registry and process;
the real gateway runner and session authority with a stub agent and a recording turn.
"""
import asyncio
from types import SimpleNamespace

import pytest

from agent import background_notices
from persistence_assembly import close_stores_under
from tests.gateway.test_mid_turn_subagent_results import Agent, _queued, _running_turn, _settled, _statuses
from tests.gateway.test_session_end_delegations import _admissions, _local, _notes
from tests.gateway.test_unviewed_completion_notes import _target
from tests.tools.test_hub_stop_notice import _settled as _process_started
from tools.process_registry import process_registry

pytestmark = [pytest.mark.platforms("linux"), pytest.mark.live_system_guard_bypass]


@pytest.fixture(autouse=True)
def _clean_registry():
    yield
    for session in list(process_registry._running.values()):
        process_registry.kill_process(session.id)


def _job(authority, ref, target, notify):
    route = authority.sessions[ref.session_id].route
    session = process_registry.spawn_local('sleep 60', task_id=target, owner_task_id=target, session_key=route)
    session.notify_on_complete = notify
    session.parent_session_id = target
    _process_started(session)
    return session


def _connection(authority):
    from gateway.session_contract import SessionActor
    actor = SessionActor('test-owner', 'default', frozenset({'session:control', 'session:read'}), 'fixture')
    return SimpleNamespace(authority=authority, actor=actor)


async def _stop(authority, ref, session):
    from gateway.session_ancillary import kill_process
    result = await kill_process(_connection(authority), ref, {'session_id': ref.session_id, 'process_id': session.id})
    for _ in range(100):  # the notice is delivered by a task the Stop does not wait for
        await asyncio.sleep(0.05)
        if _admissions(authority, ref):
            break
    return result


def _turns(runner):
    seen = []

    async def handle(event):
        seen.append(event.text)
        return 'ok'
    runner._handle_message = handle
    return seen


@pytest.mark.asyncio
@pytest.mark.parametrize('notify', [True, False], ids=['notify', 'no_notify'])
async def test_a_stop_from_the_sidebar_starts_exactly_one_turn_that_says_the_user_stopped_it(tmp_path, monkeypatch, notify):
    runner, authority, ref, _actor = await _local(tmp_path, monkeypatch)
    try:
        target = _target(runner, authority, ref)
        session = _job(authority, ref, target, notify)
        result = await _stop(authority, ref, session)
        assert result['status'] == 'killed', result
        rows = _admissions(authority, ref)
        assert len(rows) == 1, rows
        assert rows[0]['payload']['text'].startswith(f'[IMPORTANT: Background process {session.id} stopped by the user')
        assert 'Command: sleep 60' in rows[0]['payload']['text']
        assert process_registry.is_completion_consumed(session.id), 'the process watcher must not deliver it again'
        turns = _turns(runner)
        await authority._drain(ref)
        assert len(turns) == 1 and f'Background process {session.id} stopped by the user' in turns[0]
    finally:
        close_stores_under(authority.persistence.scope.profile_dir)


@pytest.mark.asyncio
async def test_an_agents_own_kill_starts_no_turn(tmp_path, monkeypatch):
    runner, authority, ref, _actor = await _local(tmp_path, monkeypatch)
    try:
        session = _job(authority, ref, _target(runner, authority, ref), True)
        assert process_registry.kill_process(session.id)['status'] == 'killed'  # process_manage kill
        await asyncio.sleep(1.0)
        assert _admissions(authority, ref) == []
    finally:
        close_stores_under(authority.persistence.scope.profile_dir)


@pytest.mark.asyncio
@pytest.mark.parametrize('notify', [True, False], ids=['notify', 'no_notify'])
async def test_a_stop_during_a_running_turn_rides_its_next_tool_result_and_runs_no_second_turn(tmp_path, monkeypatch, notify):
    """The turn is waiting on the command with process_manage: its next result (the wait's) carries the stop."""
    runner, authority, ref, _actor = await _local(tmp_path, monkeypatch)
    try:
        target = _target(runner, authority, ref)
        session = _job(authority, ref, target, notify)
        agent = Agent(target)
        turn, drain = await _running_turn(runner, authority, ref, agent)
        await _stop(authority, ref, session)
        await _settled(authority)
        queued = _queued(agent)
        assert len(queued) == 1 and f'Background process {session.id} stopped by the user' in queued[0], queued
        assert agent.steers == [], 'a stop notice is Hermes-authored: it never takes the user steer channel'
        assert _statuses(authority, ref) == [('terminal', 'steering')]

        message = {'role': 'tool', 'tool_call_id': 'c1', 'content': '{"status": "running"}'}  # process_manage wait/poll
        background_notices.attach_to_tool_message(agent, message)
        assert 'stopped by the user' in message['content'] and 'Command: sleep 60' in message['content']

        turn.release.set()
        await asyncio.wait_for(drain, 30)
        assert turn.seen == ['FIRST'], 'the notice must not run again as a turn of its own'
        assert _statuses(authority, ref) == [('terminal', 'steered')]
        assert _notes(authority, target) == []
    finally:
        close_stores_under(authority.persistence.scope.profile_dir)


@pytest.mark.asyncio
async def test_a_stop_no_tool_result_carried_runs_after_the_turn(tmp_path, monkeypatch):
    """The turn answered without another tool call: the stop goes back to its queue place (once)."""
    runner, authority, ref, _actor = await _local(tmp_path, monkeypatch)
    try:
        target = _target(runner, authority, ref)
        session = _job(authority, ref, target, False)
        agent = Agent(target)
        turn, drain = await _running_turn(runner, authority, ref, agent)
        await _stop(authority, ref, session)
        await _settled(authority)
        turn.release.set()
        await asyncio.wait_for(drain, 30)
        assert _queued(agent) == []
        assert _statuses(authority, ref) == [('terminal', 'completed')]
        assert len(turn.seen) == 2 and turn.seen[0] == 'FIRST', 'the stop runs once, after the turn'
        assert f'Background process {session.id} stopped by the user' in turn.seen[1]
    finally:
        close_stores_under(authority.persistence.scope.profile_dir)
