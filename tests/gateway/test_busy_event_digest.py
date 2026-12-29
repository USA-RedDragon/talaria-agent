"""Background events that arrive while a chat is busy run as ONE digest turn at the next turn boundary
(``sessions.busy_event_digest``); a person's message is never merged into it or moved behind it."""
import asyncio
import json
import threading

import pytest

from agent.interrupt_control import InterruptControlMixin
from gateway import session_finite
from gateway.platforms.event import MessageEvent
from tests.fixtures.legacy_seed import admit_session_input, list_session_admissions
from tests.gateway.test_session_authority_cancel_settlement import REF, _authority, _submit


class _Agent(InterruptControlMixin):
    def __init__(self):
        self._pending_steer, self._pending_steer_lock = None, threading.Lock()

    def clear_interrupt(self, *args, **kwargs):
        return True


class _Turns:
    """Every claimed turn adopts an agent; the first one runs until ``release``."""

    def __init__(self, monkeypatch):
        self.ran, self.rows, self.claimed, self.release = [], [], asyncio.Event(), asyncio.Event()

        async def execute(authority, ref, row):
            self.ran.append(row['payload']['text'])
            self.rows.append(row)
            authority.adopt_agent(ref.session_id, row['generation'], _Agent())
            if len(self.ran) == 1:
                self.claimed.set()
                await asyncio.wait_for(self.release.wait(), 30)
            return 'done'
        monkeypatch.setattr(session_finite, 'execute_finite_admission', execute)


def _viewed(authority):
    authority.sessions['s'].subscribers['viewer'] = object()


def _config(tmp_path, enabled=True, debounce=0):
    (tmp_path / 'config.yaml').write_text(
        f'sessions:\n  busy_event_digest: {"true" if enabled else "false"}\n'
        f'  busy_event_digest_debounce_s: {debounce}\n')


def _event(authority, identity, text):
    """A producer's background event committed to the FIFO (process notice, subagent result, Bot Chat
    message, goal continuation), as ``admit_automation`` stores it."""
    request_id = identity if isinstance(identity, str) else json.dumps(identity, separators=(',', ':'))
    row = admit_session_input(authority.persistence, epoch=authority.epoch, principal_id='automation:route', session_id='s',
                              request_id=request_id, payload={'text': text, 'local_automation_v1': {
                                  'owner': 's', 'identity': request_id}})
    authority._schedule(REF)
    return row


EVENTS = [
    (['completion', 'proc_a', 1.0], '[IMPORTANT: proc_a finished]'),
    (['watch_match', 'proc_b', 'e1'], '[IMPORTANT: proc_b matched "ready"]'),
    ('bot:dlv1', '[Agent message am_0123456789abcdef from peer]\nplease check'),
    (['async_delegation', 'deleg_1', 0], '[ASYNC DELEGATION COMPLETE — deleg_1]\nresult'),
    (['goal-continuation', 'route', 'u1'], 'Continue toward the goal.'),
]


async def _drained(authority):
    task = authority.sessions['s'].task
    if task is not None:
        await asyncio.wait_for(task, 30)


def _ledger(db):
    return [(row['request_id'], row['status'], row['outcome'])
            for row in list_session_admissions(db, session_id='s', pending_only=False)]


@pytest.mark.asyncio
@pytest.mark.parametrize('preclaim', [True, False])
async def test_digest_empty_probe_uses_one_worker_job(tmp_path, monkeypatch, preclaim):
    from gateway.session_event_digest import absorb_followers, await_burst

    db, authority = _authority(tmp_path, monkeypatch)
    _config(tmp_path, debounce=2)
    live = authority.sessions['s']
    row = {'seq': 1, 'principal_id': 'automation:route',
           'payload': {'text': 'offline', 'local_automation_v1': {'identity': 'offline'}}}
    submissions = []
    to_thread = asyncio.to_thread

    async def offload(fn, *args, **kwargs):
        submissions.append(fn)
        return await to_thread(fn, *args, **kwargs)

    monkeypatch.setattr(asyncio, 'to_thread', offload)
    with db:
        if preclaim:
            await await_burst(authority, REF, live)
        else:
            assert await absorb_followers(authority, REF, live, row) is row
    assert len(submissions) == 1


@pytest.mark.asyncio
async def test_events_during_a_turn_start_one_digest_turn_at_its_boundary(tmp_path, monkeypatch):
    db, authority = _authority(tmp_path, monkeypatch)
    _viewed(authority)
    _config(tmp_path)
    turns = _Turns(monkeypatch)
    with db:
        await _submit(authority, 'running')
        await asyncio.wait_for(turns.claimed.wait(), 30)
        for identity, text in EVENTS:
            _event(authority, identity, text)
        for _ in range(20):
            await asyncio.sleep(0)
        assert turns.ran == ['running'], 'no event starts a turn while one runs'
        turns.release.set()
        await _drained(authority)
        ledger = _ledger(db)
    assert len(turns.ran) == 2, turns.ran
    digest = turns.ran[1]
    assert digest.startswith('[5 background events arrived while this chat was busy.')
    positions = [digest.index(text) for _, text in EVENTS]
    assert positions == sorted(positions), 'arrival order'
    assert all(digest.count(text) == 1 for _, text in EVENTS), 'each full text once'
    assert '1/5 · completion · proc_a' in digest and '3/5 · agent_message · dlv1' in digest
    assert [e['source'] for e in turns.rows[1]['event_digest']] == [
        'completion', 'watch_match', 'agent_message', 'async_delegation', 'goal-continuation']
    outcomes = [outcome for _, _, outcome in ledger]
    assert outcomes == ['completed', 'completed', 'steered', 'steered', 'steered', 'steered']


@pytest.mark.asyncio
async def test_a_message_during_the_turn_is_never_merged_into_the_digest(tmp_path, monkeypatch):
    db, authority = _authority(tmp_path, monkeypatch)
    _viewed(authority)
    _config(tmp_path)
    turns = _Turns(monkeypatch)
    with db:
        await _submit(authority, 'running')
        await asyncio.wait_for(turns.claimed.wait(), 30)
        _event(authority, EVENTS[0][0], EVENTS[0][1])
        _event(authority, EVENTS[1][0], EVENTS[1][1])
        await _submit(authority, 'a person typed this')
        _event(authority, EVENTS[2][0], EVENTS[2][1])
        _event(authority, EVENTS[3][0], EVENTS[3][1])
        turns.release.set()
        await _drained(authority)
    assert len(turns.ran) == 4, turns.ran
    assert turns.ran[2] == 'a person typed this'
    assert EVENTS[0][1] in turns.ran[1] and EVENTS[1][1] in turns.ran[1]
    assert EVENTS[2][1] in turns.ran[3] and EVENTS[3][1] in turns.ran[3]
    assert not any('a person typed this' in text for text in (turns.ran[1], turns.ran[3]))


@pytest.mark.asyncio
async def test_with_the_switch_off_each_event_is_its_own_turn(tmp_path, monkeypatch):
    db, authority = _authority(tmp_path, monkeypatch)
    _viewed(authority)
    _config(tmp_path, enabled=False)
    turns = _Turns(monkeypatch)
    with db:
        await _submit(authority, 'running')
        await asyncio.wait_for(turns.claimed.wait(), 30)
        for identity, text in EVENTS:
            _event(authority, identity, text)
        turns.release.set()
        await _drained(authority)
    assert turns.ran == ['running', *(text for _, text in EVENTS)]
    assert not any('event_digest' in row for row in turns.rows)


@pytest.mark.asyncio
async def test_an_idle_burst_within_the_debounce_window_is_one_turn(tmp_path, monkeypatch):
    db, authority = _authority(tmp_path, monkeypatch)
    _viewed(authority)
    _config(tmp_path, debounce=1.0)
    ran = []

    async def execute(authority, ref, row):
        ran.append(row['payload']['text'])
        return 'done'
    monkeypatch.setattr(session_finite, 'execute_finite_admission', execute)
    with db:
        _event(authority, EVENTS[0][0], EVENTS[0][1])
        await asyncio.sleep(0.1)
        _event(authority, EVENTS[1][0], EVENTS[1][1])
        await _drained(authority)
    assert len(ran) == 1 and EVENTS[0][1] in ran[0] and EVENTS[1][1] in ran[0], ran


@pytest.mark.asyncio
async def test_a_message_ends_the_debounce_wait(tmp_path, monkeypatch):
    db, authority = _authority(tmp_path, monkeypatch)
    _viewed(authority)
    _config(tmp_path, debounce=20)
    ran = []

    async def execute(authority, ref, row):
        ran.append(row['payload']['text'])
        return 'done'
    monkeypatch.setattr(session_finite, 'execute_finite_admission', execute)
    with db:
        _event(authority, EVENTS[0][0], EVENTS[0][1])
        await asyncio.sleep(0.1)
        await _submit(authority, 'hello')
        await asyncio.wait_for(_drained(authority), 5)
    assert ran == [EVENTS[0][1], 'hello']


def test_the_digest_row_is_authored_by_hermes_as_a_batch_header():
    from gateway.response_filters import persisted_user_metadata_for_event
    from gateway.session_ingress import mark_event_digest
    event = MessageEvent(text='digest', internal=True)
    mark_event_digest(event, {'event_digest': [{'admission_id': 'a', 'source': 'completion', 'id': 'p'}]})
    assert persisted_user_metadata_for_event(event)['authorship'] == {'by': 'hermes', 'kind': 'batch_header'}
    plain = MessageEvent(text='one event', internal=True)
    mark_event_digest(plain, {})
    assert persisted_user_metadata_for_event(plain)['authorship'] == {'by': 'hermes', 'kind': 'note'}


@pytest.mark.asyncio
async def test_a_batched_bot_message_reports_the_digest_turns_reply(tmp_path, monkeypatch):
    from gateway.session_bot import _admission_outcome
    db, authority = _authority(tmp_path, monkeypatch)
    _viewed(authority)
    _config(tmp_path)
    turns = _Turns(monkeypatch)
    with db:
        await _submit(authority, 'running')
        await asyncio.wait_for(turns.claimed.wait(), 30)
        _event(authority, EVENTS[0][0], EVENTS[0][1])
        bot = _event(authority, 'bot:dlv1', EVENTS[2][1])
        turns.release.set()
        await _drained(authority)
        assert _admission_outcome(authority, bot['admission_id'])[0] == 'settled'


def test_only_background_events_are_digestible():
    from gateway.session_event_digest import digestible
    automation = {'principal_id': 'automation:route', 'intent': 'queue',
                  'payload': {'text': 'x', 'local_automation_v1': {'owner': 's'}}}
    assert digestible(automation)
    assert digestible({'principal_id': 'hub', 'intent': 'queue',
                       'payload': {'text': 'x', 'display_v1': {'injected': 'agent_message'}}})
    assert not digestible({'principal_id': 'human', 'intent': 'queue', 'payload': {'text': 'x'}})
    assert not digestible({**automation, 'payload': {'text': 'x', 'local_automation_v1': {'wake': True}}})
    assert not digestible({**automation, 'payload': {'text': 'x', 'local_automation_v1': {'heartbeat': 's'}}})
