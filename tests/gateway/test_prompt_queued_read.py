"""A transfer's ``read`` flag: the moment a running turn consumes a steer (or a background notice) the gateway
handed it, a fresh ``session.info`` pending list tells viewers, while the row stays ``started``/``steering``
until the claim settles."""
import asyncio
import json
from functools import partial

import pytest

from agent import background_notices
from gateway import session_finite
from gateway.session_completion_steer import _deliver_notice
from gateway.session_queued_controls import _register
from gateway.session_contract import Submission
from tests.gateway.test_prompt_queued_controls import _call, _connection, _ledger, interactive
from tests.gateway.test_prompt_queued_transfer import BufferedAgent, _drained
from tests.gateway.test_session_authority_cancel_settlement import ACTOR, REF, _authority, _submit
from tests.waiting import async_wait_until

pytestmark = pytest.mark.usefixtures("authority_cwd_in_tmp")


class Turn:
    def __init__(self, monkeypatch, agent):
        self.agent, self.claimed, self.release = agent, asyncio.Event(), asyncio.Event()

        async def execute(authority, ref, row):
            authority.adopt_agent(ref.session_id, row['generation'], agent)
            self.claimed.set()
            await asyncio.wait_for(self.release.wait(), 30)
            return 'done'
        monkeypatch.setattr(session_finite, 'execute_finite_admission', execute)


def _infos(frames):
    return [f['params']['payload']['pending'] for f in frames if f['params']['type'] == 'session.info']


def _row(frames, admission_id, index=-1):
    rows = [row for row in _infos(frames)[index] if row['admission_id'] == admission_id]
    return rows[0] if rows else None


def _ever_read(frames, admission_id):
    return any(row.get('read') for pending in _infos(frames) for row in pending if row['admission_id'] == admission_id)


async def _published(frames, admission_id):
    await async_wait_until(lambda: (_row(frames, admission_id) or {}).get('read') is True, timeout=30,
                           what='the read update was published')
    return _row(frames, admission_id)


def _submit_row(authority, request_id, text, **payload):
    return authority.submit(ACTOR, Submission(request_id=request_id, ref=REF,
                                              payload={'text': text, **payload}, intent='queue'))


@pytest.mark.asyncio
async def test_a_drain_that_reads_a_transfer_publishes_it_read_and_nothing_else_changes(tmp_path, monkeypatch):
    db, authority = _authority(tmp_path, monkeypatch)
    interactive(authority.persistence)
    agent, frames = BufferedAgent(), []
    turn = Turn(monkeypatch, agent)
    authority.sessions['s'].event_stream.observers.add(frames.append)
    with db:
        await _submit(authority, 'running')
        await asyncio.wait_for(turn.claimed.wait(), 30)
        queued = await _submit_row(authority, 'hub:steer-1', 'please also do x')
        reply = await _call(_connection(authority), 'prompt.steer_queued', admission_id=queued.admission_id)
        assert 'error' not in reply, reply
        before = _row(frames, queued.admission_id)
        assert (before['status'], before['steering']) == ('started', True)
        assert not before.get('read'), before
        count = len(_infos(frames))
        assert await asyncio.to_thread(agent._drain_pending_steer) == 'please also do x'  # the turn's executor thread
        row = await _published(frames, queued.admission_id)
        print('PENDING ROW', json.dumps(row, sort_keys=True))
        assert {k: v for k, v in row.items() if k != 'text'} == {**{k: v for k, v in before.items() if k != 'text'}, 'read': True}
        assert len(_infos(frames)) == count + 1, 'one publication per drain'
        assert _ledger(authority.persistence)[-1] == ('hub:steer-1', 'terminal', 'steering')
        turn.release.set()
        await _drained(authority)
    assert _ledger(authority.persistence)[-1] == ('hub:steer-1', 'terminal', 'steered')
    assert _row(frames, queued.admission_id) is None


@pytest.mark.asyncio
async def test_a_ticketless_steer_drain_publishes_nothing(tmp_path, monkeypatch):
    db, authority = _authority(tmp_path, monkeypatch)
    interactive(authority.persistence)
    agent, frames = BufferedAgent(), []
    turn = Turn(monkeypatch, agent)
    authority.sessions['s'].event_stream.observers.add(frames.append)
    with db:
        await _submit(authority, 'running')
        await asyncio.wait_for(turn.claimed.wait(), 30)
        queued = await _submit(authority, 'later')
        await _call(_connection(authority), 'prompt.steer_queued', admission_id=queued.admission_id)
        agent.steer('typed straight into the turn')
        count = len(_infos(frames))
        await asyncio.to_thread(agent._drain_pending_steer)  # it takes both; only the ticketed one is a transfer
        await _published(frames, queued.admission_id)
        agent.steer('another ticketless one')
        await asyncio.to_thread(agent._drain_pending_steer)
        await asyncio.sleep(0.2)
        assert len(_infos(frames)) == count + 1
        turn.release.set()
        await _drained(authority)


@pytest.mark.asyncio
async def test_an_unread_steer_that_a_stopped_turn_returns_never_shows_read(tmp_path, monkeypatch):
    db, authority = _authority(tmp_path, monkeypatch)
    interactive(authority.persistence)
    agent, frames = BufferedAgent(), []
    turn = Turn(monkeypatch, agent)
    authority.sessions['s'].event_stream.observers.add(frames.append)
    with db:
        await _submit(authority, 'running')
        await asyncio.wait_for(turn.claimed.wait(), 30)
        queued = await _submit(authority, 'follow-up')
        await _call(_connection(authority), 'prompt.steer_queued', admission_id=queued.admission_id)
        turn.release.set()  # the turn ends without any drain having taken the text
        await _drained(authority)
        await async_wait_until(lambda: _ledger(authority.persistence)[-1][1:] == ('terminal', 'completed'),
                               timeout=30, what='the returned prompt ran as its own turn')
        await _drained(authority)
    assert not _ever_read(frames, queued.admission_id)


@pytest.mark.asyncio
async def test_each_kind_of_transfer_reads_only_after_its_own_consumption(tmp_path, monkeypatch):
    """A user steer (``hub:`` request id), another agent's message (an injected ``agent_message`` row with a
    ``hermes-hub-agent-am_`` request id) and a process notice, all transferred mid-turn."""
    db, authority = _authority(tmp_path, monkeypatch)
    interactive(authority.persistence)
    agent, frames = BufferedAgent(), []
    turn = Turn(monkeypatch, agent)
    authority.sessions['s'].event_stream.observers.add(frames.append)
    from gateway.session_persistence import authority_persistence
    from gateway.session_runtime_workers import tracked_write
    with db:
        await _submit(authority, 'running')
        await asyncio.wait_for(turn.claimed.wait(), 30)
        conn = _connection(authority)
        user = await _submit_row(authority, 'hub:abc-user', 'user words')
        peer = await _submit_row(authority, 'hermes-hub-agent-am_123', 'peer words',
                                 injected_kind='agent_message')
        notice = await _submit_row(authority, 'notice-1', 'process finished')
        ids = {'user': user.admission_id, 'peer': peer.admission_id, 'notice': notice.admission_id}

        def reads():
            return {name: bool((_row(frames, admission_id) or {}).get('read')) for name, admission_id in ids.items()}
        assert 'error' not in await _call(conn, 'prompt.steer_queued', admission_id=user.admission_id)
        assert reads() == {'user': False, 'peer': False, 'notice': False}
        await asyncio.to_thread(agent._drain_pending_steer)
        await async_wait_until(lambda: reads()['user'], timeout=30, what='the user steer read update')
        assert reads() == {'user': True, 'peer': False, 'notice': False}

        assert 'error' not in await _call(conn, 'prompt.steer_queued', admission_id=peer.admission_id)
        assert reads() == {'user': True, 'peer': False, 'notice': False}
        assert _row(frames, ids['peer'])['authorship'] == {'by': 'hermes', 'kind': 'agent_message'}
        await asyncio.to_thread(agent._drain_pending_steer)
        await async_wait_until(lambda: reads()['peer'], timeout=30, what='the agent message read update')
        assert reads() == {'user': True, 'peer': True, 'notice': False}

        # The process notice goes the background-result way (gateway/session_completion_steer.py).
        generation = authority._handle(REF).execution_generation
        live = authority.sessions['s']
        with live.event_stream.lock:
            _register(authority, 's', generation, notice.admission_id)
        await tracked_write(authority, partial(authority_persistence(authority).admissions.steer,
                                               epoch=authority.epoch, admission_id=notice.admission_id,
                                               generation=generation))
        with live.event_stream.lock:
            assert _deliver_notice(authority, 's', generation, agent, notice.admission_id, 'process finished')
        authority._publish_pending(REF)
        assert reads() == {'user': True, 'peer': True, 'notice': False}
        await asyncio.to_thread(agent._drain_pending_steer)  # a steer drain is not a tool result
        await asyncio.sleep(0.2)
        assert reads()['notice'] is False
        await asyncio.to_thread(background_notices.attach_to_tool_message, agent,
                                {'role': 'tool', 'tool_call_id': 'c1', 'content': 'out'})
        await async_wait_until(lambda: reads()['notice'], timeout=30, what='the notice read update')
        for admission_id in ids.values():
            row = _row(frames, admission_id)
            assert (row['status'], row['steering'], row['read']) == ('started', True, True)
        turn.release.set()
        await _drained(authority)
