"""``steer_read_callback``: a drain that consumes ticketed steers (or a tool result that carries a ticketed
background notice) tells the gateway which tickets the turn has now READ, so a viewer learns it mid-turn."""
import threading

from agent import background_notices
from agent.interrupt_control import InterruptControlMixin


class Agent(InterruptControlMixin):
    def __init__(self, callback=None):
        self._pending_steer, self._pending_steer_lock = None, threading.Lock()
        if callback is not None:
            self.steer_read_callback = callback


def test_a_drained_ticketed_steer_calls_the_callback_once_with_its_ticket():
    calls = []
    agent = Agent(calls.append)
    assert agent.steer('hello', ticket='adm-1')
    assert calls == [], 'nothing is read before a drain'
    assert agent._drain_pending_steer() == 'hello'
    assert calls == [['adm-1']]
    assert agent._drain_pending_steer() is None
    assert calls == [['adm-1']], 'an empty drain reads nothing'


def test_every_ticket_of_one_drain_is_reported_together_without_the_ticketless_ones():
    calls = []
    agent = Agent(calls.append)
    agent.steer('a', ticket='adm-1')
    agent.steer('typed')
    agent.steer('b', ticket='adm-2')
    agent._drain_pending_steer()
    assert calls == [['adm-1', 'adm-2']]


def test_a_ticketless_drain_never_calls_the_callback():
    calls = []
    agent = Agent(calls.append)
    agent.steer('plain')
    assert agent._drain_pending_steer() == 'plain'
    assert calls == []


def test_an_agent_without_the_hook_drains_as_before():
    agent = Agent()
    agent.steer('x', ticket='adm-1')
    assert agent._drain_pending_steer() == 'x'
    assert agent.withdraw_steer('adm-1') is False  # consumed


def test_a_raising_callback_never_breaks_the_drain():
    def boom(tickets):
        raise RuntimeError('viewer gone')
    agent = Agent(boom)
    agent.steer('x', ticket='adm-1')
    assert agent._drain_pending_steer() == 'x'
    assert agent.withdraw_steer('adm-1') is False, 'the steer still counts as read'


def test_the_callback_runs_outside_the_steer_lock():
    held = []
    agent = Agent()
    agent.steer_read_callback = lambda tickets: held.append(agent._pending_steer_lock.acquire(blocking=False))
    agent.steer('x', ticket='adm-1')
    agent._drain_pending_steer()
    assert held == [True]


def test_the_finalizer_leftover_drain_keeps_ticketed_steers_and_reports_nothing():
    calls = []
    agent = Agent(calls.append)
    agent.steer('t', ticket='adm-1')
    agent._drain_leftover_steer()
    assert calls == []


def test_a_notice_carried_by_a_tool_result_reports_its_ticket():
    calls = []
    agent = Agent(calls.append)
    background_notices.queue_notice(agent, 'adm-9', 'RESULT')
    message = {'role': 'tool', 'tool_call_id': 'c1', 'content': 'out'}
    assert calls == []
    background_notices.attach_to_tool_message(agent, message)
    assert calls == [['adm-9']]
    background_notices.attach_to_tool_message(agent, {'role': 'tool', 'tool_call_id': 'c2', 'content': 'x'})
    assert calls == [['adm-9']]
    assert background_notices.consumed(agent, 'adm-9') is True
    assert background_notices.consumed(agent, 'other') is False


def test_a_raising_callback_never_breaks_a_notice_attach():
    def boom(tickets):
        raise RuntimeError('x')
    agent = Agent(boom)
    background_notices.queue_notice(agent, 'adm-9', 'RESULT')
    message = {'role': 'tool', 'tool_call_id': 'c1', 'content': 'out'}
    background_notices.attach_to_tool_message(agent, message)
    assert 'RESULT' in message['content']
