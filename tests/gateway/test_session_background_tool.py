"""``session.background_tool`` moves a running foreground terminal command to the background.

A client sees a long foreground command (a build, a ``sleep`` poller) blocking the turn and asks
the owner to background it. The verb is fenced like ``session.steer`` (``session:control`` and the
running execution generation) and asks the turn agent's tool workers to yield
(``AIAgent.request_tool_yield``): the terminal tool hands the live process to the process registry
and returns; other tools ignore the request. ``tool_call_id`` narrows it to the one worker running
that call, and an id no worker runs yields nothing.
"""
import asyncio
import json
import os
import threading
import time
from contextlib import asynccontextmanager, contextmanager
from types import SimpleNamespace

import pytest

from agent.interrupt_control import InterruptControlMixin
from agent.tool_executor import _registered_tool_worker
from gateway.session_busy_controls import background_tool
from gateway.session_contract import SessionActor
from persistence.core.errors import AuthorityRefusal
from persistence_assembly import close_stores_under
from tests.gateway.test_session_authority_cancel_settlement import (
    ACTOR, REF, _authority, _submit, _wire_turn_agent)
from tools import interrupt as interrupt_mod
from tui_gateway.contracts.registry import CANONICAL_METHODS


def _yield_pending(thread_id):
    """Whether a yield is pending for *thread_id*, without taking it."""
    with interrupt_mod._lock:
        return thread_id in interrupt_mod._yield_threads


class Agent(InterruptControlMixin):
    _interrupt_requested = False
    _pending_steer = None
    _pending_redirect = None
    api_mode = "chat_completions"

    def __init__(self, executing=True):
        self._executing_tools = executing
        self._pending_steer_lock = threading.Lock()
        self._pending_redirect_lock = threading.Lock()
        self._tool_worker_threads = set()
        self._tool_worker_threads_lock = threading.Lock()
        self._tool_worker_call_ids = {}
        self._execution_thread_id = None


@contextmanager
def _workers(agent, *call_ids):
    """Park one registered tool worker per call id until the block exits; yields their tids."""
    release, ready, tids = threading.Event(), [], {}

    def run(call_id):
        with _registered_tool_worker(agent, call_id) as tid:
            tids[call_id] = tid
            ready.append(call_id)
            release.wait(10)

    threads = [threading.Thread(target=run, args=(call_id,), daemon=True) for call_id in call_ids]
    for thread in threads:
        thread.start()
    deadline = time.monotonic() + 5
    while len(ready) < len(call_ids) and time.monotonic() < deadline:
        time.sleep(0.01)
    try:
        yield tids
    finally:
        for tid in tids.values():
            interrupt_mod.consume_yield(tid)
        release.set()
        for thread in threads:
            thread.join(5)


@asynccontextmanager
async def _running_turn(tmp_path, monkeypatch, agent):
    """A claimed running turn whose adopted agent is *agent*; yields (authority, generation)."""
    from gateway import session_finite

    db, authority = _authority(tmp_path, monkeypatch)
    claimed, release = asyncio.Event(), asyncio.Event()

    async def execute(authority, ref, row):
        if agent is not None:
            await asyncio.to_thread(_wire_turn_agent, authority, row['generation'], agent)
        claimed.set()
        await asyncio.wait_for(release.wait(), 30)
        return 'done'

    monkeypatch.setattr(session_finite, 'execute_finite_admission', execute)
    with db:
        await _submit(authority, 'running')
        await asyncio.wait_for(claimed.wait(), 5)
        try:
            yield authority, authority._handle(REF).execution_generation
        finally:
            release.set()
            await asyncio.wait_for(authority.sessions['s'].task, 5)


async def _call(authority, params, actor=ACTOR):
    return await background_tool(SimpleNamespace(authority=authority, actor=actor), REF, params)


def _result(reply):
    CANONICAL_METHODS['session.background_tool'].result.model_validate(reply)
    return reply


@pytest.mark.asyncio
async def test_background_tool_asks_every_tool_worker_to_yield(tmp_path, monkeypatch):
    agent = Agent()
    async with _running_turn(tmp_path, monkeypatch, agent) as (authority, generation):
        with _workers(agent, 'call-a', 'call-b') as tids:
            reply = _result(await _call(authority, {'session_id': 's', 'execution_generation': generation}))

            assert reply == {'status': 'requested', 'count': 2, 'execution_generation': generation,
                             'authority_epoch': authority.epoch}
            assert all(_yield_pending(tid) for tid in tids.values())


@pytest.mark.asyncio
async def test_tool_call_id_yields_only_the_worker_running_that_call(tmp_path, monkeypatch):
    agent = Agent()
    async with _running_turn(tmp_path, monkeypatch, agent) as (authority, generation):
        with _workers(agent, 'call-a', 'call-b') as tids:
            reply = _result(await _call(authority, {'session_id': 's', 'execution_generation': generation,
                                                    'tool_call_id': 'call-b', 'profile': None}))

            assert (reply['status'], reply['count']) == ('requested', 1)
            assert _yield_pending(tids['call-b'])
            assert not _yield_pending(tids['call-a'])

            unknown = _result(await _call(authority, {'session_id': 's', 'execution_generation': generation,
                                                      'tool_call_id': 'call-gone'}))
            assert (unknown['status'], unknown['count']) == ('none', 0)
            assert not _yield_pending(tids['call-a'])


def test_a_worker_deregistering_drops_its_call_id():
    agent = Agent()
    with _workers(agent, 'call-a'):
        assert list(agent._tool_worker_call_ids.values()) == ['call-a']
    assert agent._tool_worker_call_ids == {} and agent._tool_worker_threads == set()


@pytest.mark.asyncio
async def test_none_when_the_agent_is_not_executing_tools(tmp_path, monkeypatch):
    agent = Agent(executing=False)
    async with _running_turn(tmp_path, monkeypatch, agent) as (authority, generation):
        with _workers(agent, 'call-a') as tids:
            reply = _result(await _call(authority, {'session_id': 's', 'execution_generation': generation}))

            assert (reply['status'], reply['count']) == ('none', 0)
            assert not _yield_pending(tids['call-a'])


@pytest.mark.asyncio
async def test_none_when_the_claimed_turn_has_no_agent(tmp_path, monkeypatch):
    async with _running_turn(tmp_path, monkeypatch, None) as (authority, generation):
        reply = _result(await _call(authority, {'session_id': 's', 'execution_generation': generation}))

        assert reply == {'status': 'none', 'count': 0, 'execution_generation': generation,
                         'authority_epoch': authority.epoch}


@pytest.mark.asyncio
async def test_a_stale_generation_is_refused(tmp_path, monkeypatch):
    agent = Agent()
    async with _running_turn(tmp_path, monkeypatch, agent) as (authority, generation):
        with _workers(agent, 'call-a') as tids:
            with pytest.raises(AuthorityRefusal) as refused:
                await _call(authority, {'session_id': 's', 'execution_generation': generation + 1})

            assert refused.value.reason == 'stale_generation'
            assert not _yield_pending(tids['call-a'])


@pytest.mark.parametrize('params', [
    {'session_id': 's'},
    {'session_id': 's', 'execution_generation': '1'},
    {'session_id': 's', 'execution_generation': True},
    {'session_id': 's', 'execution_generation': 1, 'tool_call_id': ''},
    {'session_id': 's', 'execution_generation': 1, 'tool_call_id': 7},
    {'session_id': 's', 'execution_generation': 1, 'text': 'not a steer'},
])
@pytest.mark.asyncio
async def test_invalid_params_are_refused(tmp_path, monkeypatch, params):
    db, authority = _authority(tmp_path, monkeypatch)
    with db, pytest.raises(AuthorityRefusal) as refused:
        await _call(authority, params)
    assert refused.value.reason == 'invalid_params'


@pytest.mark.asyncio
async def test_an_actor_without_session_control_is_refused(tmp_path, monkeypatch):
    agent = Agent()
    reader = SessionActor('human', 'owned', frozenset({'session:submit', 'session:read'}), 'cli')
    async with _running_turn(tmp_path, monkeypatch, agent) as (authority, generation):
        with _workers(agent, 'call-a') as tids:
            with pytest.raises(AuthorityRefusal) as refused:
                await _call(authority, {'session_id': 's', 'execution_generation': generation}, actor=reader)

            assert refused.value.reason == 'permission_denied'
            assert not _yield_pending(tids['call-a'])


@pytest.mark.asyncio
async def test_runtime_describe_advertises_tool_background(tmp_path, monkeypatch):
    from gateway.session_controls import AuthorityConnection
    from tests.gateway.test_local_source_labels import _authority as _store_authority

    authority, _store = await _store_authority(tmp_path, monkeypatch)
    monkeypatch.setenv('HERMES_HOME', authority.profile_id)
    conn = AuthorityConnection(authority, SimpleNamespace(write=lambda frame: None), {'user_id': 'owner'})
    try:
        described = await conn.dispatch({'id': 0, 'method': 'runtime.describe', 'params': {}})
        assert 'tool-background-v1' in described['result']['capabilities']
        assert 'session.background_tool' in CANONICAL_METHODS
    finally:
        await conn.close()
        close_stores_under(authority.persistence.scope.profile_dir)


@pytest.mark.platforms("linux")
@pytest.mark.live_system_guard_bypass
@pytest.mark.asyncio
async def test_background_tool_moves_a_running_terminal_command_to_the_background(tmp_path, monkeypatch):
    """The real terminal tool on a registered worker: the verb hands its live process to the
    registry and the tool call returns at once. The kill below needs real signal delivery
    (see tests/tools/test_terminal_yield_to_background.py)."""
    import psutil

    from tools.process_registry import process_registry
    from tools.terminal_tool import terminal_tool

    agent = Agent()
    res = {}

    def worker():
        with _registered_tool_worker(agent, 'call-term'):
            res['result'] = json.loads(terminal_tool('echo started; sleep 60; echo done',
                                                     task_id='background-tool-test', timeout=90))

    async with _running_turn(tmp_path, monkeypatch, agent) as (authority, generation):
        thread = threading.Thread(target=worker, daemon=True)
        thread.start()
        await asyncio.sleep(1.5)
        reply = await _call(authority, {'session_id': 's', 'execution_generation': generation,
                                        'tool_call_id': 'call-term'})
        assert (reply['status'], reply['count']) == ('requested', 1)

        await asyncio.to_thread(thread.join, 15)
        assert not thread.is_alive(), 'terminal tool still blocked after session.background_tool'
    r = res['result']
    try:
        assert r['status'] == 'yielded_to_background'
        assert r['exit_code'] is None and 'started' in r['output']
        assert os.path.exists(f"/proc/{r['pid']}")
        assert process_registry.poll(r['session_id'])['status'] == 'running'
        descendants = psutil.Process(r['pid']).children(recursive=True)
    finally:
        killed = process_registry.kill_process(r['session_id'])
    assert killed['status'] == 'killed', killed
    assert not any(process_registry._proc_alive(p) for p in descendants), 'orphaned descendant survived kill'
    evt = process_registry.completion_queue.get(timeout=5)
    assert evt['session_id'] == r['session_id']
