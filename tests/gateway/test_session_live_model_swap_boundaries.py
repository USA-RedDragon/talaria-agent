"""Where an approved live model swap may and may not land.

* A tool call in flight is never interrupted: the swap waits for the tool result and lands at the next model
  call, before that request.
* A swap to a smaller-window model compacts through the shared pre-request compaction path (the one automatic
  compaction uses), with no second confirmation.
"""
import asyncio
import threading
from types import SimpleNamespace

import pytest

from tests.gateway.test_session_live_model_swap import _fake_agent, _guarded_owner, asks
from tests.gateway.test_session_mutation_model_busy import _mutate
from tests.fixtures.storage_read import session_row
from tests.waiting import async_wait_until


async def _approve(owner, db, ref, events):
    snap = session_row(db, ref.session_id)
    await owner.dispatch({'id': 9, 'method': 'session.mutate', 'params': {
        'session_id': ref.session_id, 'request_id': 'confirmed', 'expected_revision': snap['runtime_revision'],
        'expected_generation': snap['runtime_generation'], 'operation': 'model',
        'payload': {'model': 'guarded', 'confirm': asks(events)[0]['confirm']}}})


def _loop_agent(agent, hook):
    """The attributes ``begin_iteration`` reads, on top of *agent*, with the real hook installed."""
    agent.__dict__.update(
        _interrupt_requested=False, quiet_mode=True, _drain_pending_redirect=lambda: None,
        _checkpoint_mgr=SimpleNamespace(new_turn=lambda: None), _budget_grace_call=False,
        iteration_budget=SimpleNamespace(consume=lambda: True), _touch_activity=lambda *_: None,
        _route_switch_hook=hook, _api_call_count=0, _fallback_activated=False)
    return agent


def _begin(agent, count):
    from agent.turn_iteration_prep import begin_iteration
    verdict = begin_iteration(agent, messages=[], conversation_history=[], original_user_message='hi',
                              api_call_count=count, interrupted=False, _turn_exit_reason='unknown')
    assert verdict.action == 'fallthrough'


@pytest.mark.asyncio
async def test_a_tool_call_in_flight_is_not_interrupted_by_an_approved_swap(tmp_path, monkeypatch):
    from gateway.session_contract import Submission
    from gateway.session_live_switch import live_switch_hook
    started, release = threading.Event(), asyncio.Event()
    events, order = [], []

    async def handle(event):
        started.set()
        await release.wait()
        return 'ok'
    store, db, authority, owner, ref = await _guarded_owner(tmp_path, monkeypatch, handle, events)
    agent = _fake_agent()
    inner_switch = agent.switch_model
    agent.switch_model = lambda **kw: (order.append(('switch', agent.model)), inner_switch(**kw))[1]
    _loop_agent(agent, live_switch_hook(authority, ref.session_id))
    tool_started, tool_gate = threading.Event(), threading.Event()

    def slow_tool():
        order.append(('tool_start', agent.model))
        tool_started.set()
        assert tool_gate.wait(10)
        order.append(('tool_end', agent.model))

    def turn_loop():  # the agent thread: request 1, its tool call, then request 2
        _begin(agent, 0)
        order.append(('request', agent.model))
        slow_tool()
        _begin(agent, 1)
        order.append(('request', agent.model))
    try:
        await authority.submit(owner.actor, Submission('running', ref, {'text': 'RUNNING'}, 'queue'))
        await async_wait_until(started.is_set, timeout=10, what='the turn is running')
        assert (await _mutate(owner, db, ref, 'pick', 'guarded'))['result']['status'] == 'deferred'
        await async_wait_until(lambda: asks(events), timeout=10, what='asked')
        loop = asyncio.create_task(asyncio.to_thread(turn_loop))
        await async_wait_until(tool_started.is_set, timeout=10, what='the tool call is executing')
        await _approve(owner, db, ref, events)  # approved while the tool runs
        await asyncio.sleep(0.2)
        # The tool call is untouched: no switch, model unchanged, tool still executing.
        assert agent.swaps == [] and agent.model == 'frozen' and not loop.done()
        assert order == [('request', 'frozen'), ('tool_start', 'frozen')], order
        tool_gate.set()
        await asyncio.wait_for(loop, 10)
        # It lands at the next model call: after the tool result, before the request.
        assert order == [('request', 'frozen'), ('tool_start', 'frozen'), ('tool_end', 'frozen'),
                         ('switch', 'frozen'), ('request', 'guarded')], order
        assert [s['new_model'] for s in agent.swaps] == ['guarded']
        assert len(asks(events)) == 1
    finally:
        tool_gate.set()
        release.set()
        await owner.close()
        store.close_all_db_handles()


@pytest.mark.asyncio
async def test_a_swap_to_a_smaller_window_compacts_through_the_shared_path_without_a_second_ask(
        tmp_path, monkeypatch):
    from agent.context_compressor import ContextCompressor
    from agent.turn_preflight import PreflightGateVerdict, run_preflight_compression
    from gateway.session_contract import Submission
    from gateway.session_live_switch import live_switch_hook
    started, release = threading.Event(), asyncio.Event()
    events = []

    async def handle(event):
        started.set()
        await release.wait()
        return 'ok'
    store, db, authority, owner, ref = await _guarded_owner(tmp_path, monkeypatch, handle, events)
    compressor = ContextCompressor(model='frozen', threshold_percent=0.5, quiet_mode=True,
                                   config_context_length=400_000, protect_first_n=1, protect_last_n=1)
    old_threshold = compressor.threshold_tokens
    compressed = []
    agent = _fake_agent()

    def switch(**kw):
        agent.swaps.append(kw)
        agent.model = kw['new_model']
        compressor.update_model(model=kw['new_model'], context_length=128_000, base_url=kw['base_url'],
                                provider=kw['new_provider'])
    agent.switch_model = switch

    def compress(messages, system_message, **kw):  # the shared compaction path both triggers call
        compressed.append(kw.get('trigger'))
        return messages[-1:], system_message
    agent.__dict__.update(context_compressor=compressor, compression_enabled=True, session_id='s1',
                          max_compression_attempts=3, _compression_feasibility_checked=True,
                          _emit_status=lambda _m: None, _safe_print=lambda *_a: None, _compress_context=compress,
                          iteration_budget=SimpleNamespace(refund=lambda: None))
    hook = live_switch_hook(authority, ref.session_id)
    tokens = 100_000  # past the small window's trigger, well under the old one
    messages = [{'role': 'user', 'content': 'x'}, {'role': 'assistant', 'content': 'y'},
                {'role': 'user', 'content': 'z'}]

    def preflight():
        verdict = PreflightGateVerdict(
            action='fallthrough', pending_moa_prepared_request=None, messages=list(messages),
            active_system_prompt='sys', conversation_history=None, api_call_count=1, compression_attempts=0,
            final_response=None, failed=False, _turn_exit_reason=None, _compression_timeout_exhausted=False,
            _preflight_compression_blocked=False, _provider_overflow_recovery_pending=False,
            _last_preflight_pressure=0)
        return run_preflight_compression(
            agent, verdict, compressor=compressor, request_pressure_tokens=tokens,
            provider_overflow_preflight=False, defer_preflight=lambda _t: False, moa_prepared_request=None,
            system_message='sys', user_message='z', max_compression_attempts=3, effective_task_id='task')
    try:
        await authority.submit(owner.actor, Submission('running', ref, {'text': 'RUNNING'}, 'queue'))
        await async_wait_until(started.is_set, timeout=10, what='the turn is running')
        assert (await _mutate(owner, db, ref, 'pick', 'guarded'))['result']['status'] == 'deferred'
        await async_wait_until(lambda: asks(events), timeout=10, what='asked')
        await _approve(owner, db, ref, events)
        # Before the swap the conversation fits: the request goes out as is.
        assert tokens < old_threshold and preflight().action == 'fallthrough' and compressed == []
        await asyncio.to_thread(hook, agent)
        assert [s['new_model'] for s in agent.swaps] == ['guarded']
        assert compressor.context_length == 128_000 and compressor.threshold_tokens < tokens
        assert compressed == []  # the swap itself compacts nothing; the request's preflight does
        verdict = await asyncio.to_thread(preflight)
        assert verdict.action == 'continue' and compressed == ['pre_api'], (verdict.action, compressed)
        assert len(asks(events)) == 1, asks(events)  # no second confirmation_required
    finally:
        release.set()
        await owner.close()
        store.close_all_db_handles()
