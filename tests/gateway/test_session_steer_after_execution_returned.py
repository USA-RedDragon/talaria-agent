"""A steer for a claim whose execution already returned is not buffered on the cached agent.

The claim stays ``started`` (so the handle reads ``running``) until its settlement commits, but the turn
finalizer has already drained the agent's steer buffer. A steer accepted in that window sits in the cached
agent until some LATER turn's first drain injects it: the user's old message reaches the model as if it
had just been typed, in whatever context the chat is in by then. The reply must be the contract's
"not corrected, queue it as the next prompt": ``rejected`` with ``delivered: False``.
"""
import asyncio
from types import SimpleNamespace

import pytest

from agent.interrupt_control import InterruptControlMixin
from gateway.session_busy_controls import correct
from tests.gateway.test_session_authority_cancel_settlement import ACTOR, REF, _authority, _submit, _wire_turn_agent


class Agent(InterruptControlMixin):
    def __init__(self):
        self._pending_steer = None
        self._interrupt_requested = False

    def interrupt(self, *args, **kwargs):
        self._interrupt_requested = True


@pytest.mark.asyncio
async def test_steer_after_the_execution_returned_is_rejected_and_never_buffered(tmp_path, monkeypatch):
    from gateway import session_finite

    db, authority = _authority(tmp_path, monkeypatch)
    agent = Agent()
    authority.runner._cached_agent_for = lambda key: agent
    wired, release = asyncio.Event(), asyncio.Event()

    async def execute(authority, ref, row):
        await asyncio.to_thread(_wire_turn_agent, authority, row['generation'], agent)
        wired.set()
        await asyncio.wait_for(release.wait(), 5)
        return 'done'
    monkeypatch.setattr(session_finite, 'execute_finite_admission', execute)

    connection = SimpleNamespace(authority=authority, actor=ACTOR)
    with db:
        await _submit(authority, 'turn')
        await asyncio.wait_for(wired.wait(), 5)
        generation = authority._handle(REF).execution_generation
        # The execution returned: its stamp is cleared, the settlement has not committed yet.
        with authority.sessions['s'].event_stream.lock:
            authority.executing.pop('s', None)

        reply = await correct(connection, REF, {'session_id': 's', 'text': 'too late',
                                               'execution_generation': generation}, verb='steer')

        assert reply['status'] == 'rejected' and reply.get('delivered') is False, reply
        assert agent._pending_steer is None, 'the late steer sits in the cached agent for a later turn'
        release.set()
        await asyncio.wait_for(authority.sessions['s'].task, 5)
        assert agent._pending_steer is None
