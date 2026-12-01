"""A Stop takes back every input no turn read, with the interrupt: steers and queued messages come back to the
client with their submission ids and none is delivered later."""
import asyncio
import threading

import pytest

from agent.interrupt_control import InterruptControlMixin
from gateway import session_finite
from tests.fixtures.legacy_seed import list_session_admissions
from tests.gateway.test_prompt_queued_controls import _call, _completions, _connection, _ledger, interactive
from tests.gateway.test_prompt_queued_transfer import _drained
from tests.gateway.test_session_authority_cancel_settlement import _authority, _submit


class StopAgent(InterruptControlMixin):
    """The agent's own steer and Stop code, with only the state they read."""

    def __init__(self):
        self._pending_steer, self._pending_steer_lock = None, threading.Lock()
        self._pending_redirect, self._pending_redirect_lock = None, threading.Lock()
        self._hard_interrupt_requested = threading.Event()
        self._execution_thread_id = None
        self._active_children, self._active_children_lock = [], threading.Lock()
        self._interrupt_requested = False
        self.quiet_mode = True
        self.drained = []


@pytest.mark.asyncio
async def test_a_stop_returns_every_unread_input_with_its_submission_id_and_none_runs_later(tmp_path, monkeypatch):
    db, authority = _authority(tmp_path, monkeypatch)
    interactive(db)
    agent, claimed, release, ran, frames = StopAgent(), asyncio.Event(), asyncio.Event(), [], []

    async def execute(authority, ref, row):
        ran.append(row['payload']['text'])
        authority.adopt_agent(ref.session_id, row['generation'], agent)
        claimed.set()
        await asyncio.wait_for(release.wait(), 30)
        return 'done'
    monkeypatch.setattr(session_finite, 'execute_finite_admission', execute)
    authority.sessions['s'].event_stream.observers.add(frames.append)
    with db:
        running = await _submit(authority, 'running')
        await asyncio.wait_for(claimed.wait(), 30)
        steered = await _submit(authority, 'steered')
        await _submit(authority, 'queued-1')
        await _submit(authority, 'queued-2')
        conn = _connection(authority)
        reply = await _call(conn, 'prompt.steer_queued', admission_id=steered.admission_id)
        assert 'error' not in reply, reply
        assert agent.steer('typed elsewhere')

        stopped = await _call(conn, 'session.interrupt', execution_generation=running.execution_generation or
                              authority._handle(running.ref).execution_generation)
        assert 'error' not in stopped, stopped
        withdrawn = stopped['result']['withdrawn_inputs']
        assert [(w['kind'], w['submission_id'], w['text']) for w in withdrawn] == [
            ('steer', 'steered', 'steered'), ('steer', None, 'typed elsewhere'),
            ('queued', 'queued-1', 'queued-1'), ('queued', 'queued-2', 'queued-2')]
        assert withdrawn[0]['admission_id'] == steered.admission_id
        assert agent._drain_pending_steer() is None and agent._drain_leftover_steer() is None

        release.set()
        await _drained(authority)
        await asyncio.sleep(0.2)
        await _drained(authority)
        ledger = _ledger(db)
    assert ran == ['running'], 'no withdrawn input becomes a turn after the Stop'
    assert agent._drain_pending_steer() is None
    assert ledger == [('running', 'terminal', 'completed'), ('steered', 'terminal', 'interrupted'),
                           ('queued-1', 'terminal', 'cancelled'), ('queued-2', 'terminal', 'cancelled')]
    assert (steered.admission_id, 'cancelled') in _completions(frames)


@pytest.mark.asyncio
async def test_a_stop_with_nothing_unread_answers_an_empty_list(tmp_path, monkeypatch):
    db, authority = _authority(tmp_path, monkeypatch)
    interactive(db)
    agent, claimed, release = StopAgent(), asyncio.Event(), asyncio.Event()

    async def execute(authority, ref, row):
        authority.adopt_agent(ref.session_id, row['generation'], agent)
        claimed.set()
        await asyncio.wait_for(release.wait(), 30)
        return 'done'
    monkeypatch.setattr(session_finite, 'execute_finite_admission', execute)
    with db:
        running = await _submit(authority, 'running')
        await asyncio.wait_for(claimed.wait(), 30)
        stopped = await _call(_connection(authority), 'session.interrupt',
                              execution_generation=authority._handle(running.ref).execution_generation)
        release.set()
        await _drained(authority)
        pending = list_session_admissions(db, session_id='s', pending_only=True)
    assert stopped['result']['withdrawn_inputs'] == []
    assert pending == []
