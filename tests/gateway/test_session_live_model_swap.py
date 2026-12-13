"""A model swap made while a turn runs asks once and lands at the turn's next model call.

The user's approval is recorded with the pending pick and honoured when it is applied, even when the
context grew past a guard threshold meanwhile; an unanswered card never drops an approved swap; the
running turn's next request (between tool results and the request, never inside a tool call) uses the
new model.
"""
import asyncio
import threading
from types import SimpleNamespace

import pytest

from tests.fixtures.storage_read import conversation, session_row
from tests.fixtures.storage_seed import seed_messages
from tests.gateway.test_session_mutation_model_busy import _mutate, _owner, _run_turn, _running_model
from tests.waiting import async_wait_until


async def _guarded_owner(tmp_path, monkeypatch, handle, events):
    from agent.usage_anchor import USAGE_ANCHOR_MODEL_CONFIG_KEY, capture_usage_anchor
    from hermes_cli import model_selection_guards
    monkeypatch.setattr(model_selection_guards, '_context_cache_threshold', lambda: 1000)
    store, db, authority, owner, ref = _owner(tmp_path, monkeypatch, handle)
    authority.runner._cached_agent_for = lambda route: None
    stream = authority.sessions[ref.session_id].event_stream
    publish = stream.publish
    stream.publish = lambda sid, payload, **k: (events.append((k.get('event_type'), payload)),
                                                publish(sid, payload, **k))[1]
    seed_messages(db, ref.session_id, {'role': 'user', 'content': 'hello'}, {'role': 'assistant', 'content': 'hi'})
    grow(db, ref, 250_000)
    return store, db, authority, owner, ref


def grow(db, ref, tokens):
    from agent.usage_anchor import USAGE_ANCHOR_MODEL_CONFIG_KEY, capture_usage_anchor
    db.sessions.patch_model_config(ref.session_id, {USAGE_ANCHOR_MODEL_CONFIG_KEY: capture_usage_anchor(
        tokens, 10, conversation(db, ref.session_id))})


def asks(events):
    return [p for t, p in events if t == 'session.updated' and p.get('status') == 'confirmation_required']


@pytest.mark.asyncio
async def test_one_approval_is_enough_when_the_context_grows_before_the_swap_applies(tmp_path, monkeypatch):
    from gateway.session_contract import Submission
    started = {'RUNNING': threading.Event(), 'FOLLOW': threading.Event()}
    release = {'RUNNING': asyncio.Event(), 'FOLLOW': asyncio.Event()}
    seen, events, state = [], [], {}

    async def handle(event):
        seen.append((event.text, _running_model(state['authority'], state['ref'])))
        if event.text in started:
            started[event.text].set()
            await release[event.text].wait()
        return 'ok'
    store, db, authority, owner, ref = await _guarded_owner(tmp_path, monkeypatch, handle, events)
    state.update(authority=authority, ref=ref)
    try:
        await authority.submit(owner.actor, Submission('running', ref, {'text': 'RUNNING'}, 'queue'))
        await async_wait_until(started['RUNNING'].is_set, timeout=10, what='the first turn is running')
        assert (await _mutate(owner, db, ref, 'pick', 'guarded'))['result']['status'] == 'deferred'
        # The question is put now, while the turn runs, not at the turn's end.
        await async_wait_until(lambda: asks(events), timeout=10, what='the guarded pick asked while running')
        ask = asks(events)[0]
        await authority.submit(owner.actor, Submission('follow', ref, {'text': 'FOLLOW'}, 'queue'))
        release['RUNNING'].set()
        await async_wait_until(started['FOLLOW'].is_set, timeout=10, what='the follower is running')
        # The user answers while the follower runs: the swap waits for it, approved once.
        snap = session_row(db, ref.session_id)
        confirmed = await owner.dispatch({'id': 9, 'method': 'session.mutate', 'params': {
            'session_id': ref.session_id, 'request_id': 'confirmed', 'expected_revision': snap['runtime_revision'],
            'expected_generation': snap['runtime_generation'], 'operation': 'model',
            'payload': {'model': 'guarded', 'confirm': ask['confirm']}}})
        assert confirmed['result']['status'] == 'deferred', confirmed
        grow(db, ref, 600_000)  # the context grew while the turn ran
        release['FOLLOW'].set()
        await _run_turn(authority, owner, db, ref, 'AFTER')
        assert len(asks(events)) == 1, asks(events)
        assert seen[-1] == ('AFTER', 'guarded')
        assert session_row(db, ref.session_id)['model'] == 'guarded'
    finally:
        for gate in release.values():
            gate.set()
        await owner.close()
        store.close_all_db_handles()


def _fake_agent():
    swaps = []
    agent = SimpleNamespace(model='frozen', provider='custom', base_url='http://127.0.0.1:9/v1', api_key='',
                            swaps=swaps)
    agent.switch_model = lambda **kw: (swaps.append(kw), setattr(agent, 'model', kw['new_model']))[1]
    return agent


@pytest.mark.asyncio
async def test_an_approved_swap_lands_at_the_next_model_call_of_the_running_turn(tmp_path, monkeypatch):
    from gateway.session_contract import Submission
    from gateway.session_live_switch import live_switch_hook
    started, release = threading.Event(), asyncio.Event()
    events, state = [], {}

    async def handle(event):
        started.set()
        await release.wait()
        return 'ok'
    store, db, authority, owner, ref = await _guarded_owner(tmp_path, monkeypatch, handle, events)
    state.update(authority=authority, ref=ref)
    agent = _fake_agent()
    hook = live_switch_hook(authority, ref.session_id)
    try:
        await authority.submit(owner.actor, Submission('running', ref, {'text': 'RUNNING'}, 'queue'))
        await async_wait_until(started.is_set, timeout=10, what='the turn is running')
        assert (await _mutate(owner, db, ref, 'pick', 'guarded'))['result']['status'] == 'deferred'
        await async_wait_until(lambda: asks(events), timeout=10, what='asked')
        # Unanswered: the model call boundary leaves the guarded pick alone.
        await asyncio.to_thread(hook, agent)
        assert agent.swaps == [] and agent.model == 'frozen'
        snap = session_row(db, ref.session_id)
        await owner.dispatch({'id': 9, 'method': 'session.mutate', 'params': {
            'session_id': ref.session_id, 'request_id': 'confirmed', 'expected_revision': snap['runtime_revision'],
            'expected_generation': snap['runtime_generation'], 'operation': 'model',
            'payload': {'model': 'guarded', 'confirm': asks(events)[0]['confirm']}}})
        # Approved: the very next boundary swaps in place, once.
        await asyncio.to_thread(hook, agent)
        await asyncio.to_thread(hook, agent)
        assert [s['new_model'] for s in agent.swaps] == ['guarded'], agent.swaps
        assert len(asks(events)) == 1
        applied = [p for t, p in events if t == 'session.updated' and p.get('status') == 'applied']
        assert applied and applied[-1]['model'] == 'guarded', events
        release.set()
        await _run_turn(authority, owner, db, ref, 'AFTER')
        assert len(asks(events)) == 1
        assert session_row(db, ref.session_id)['model'] == 'guarded'
    finally:
        release.set()
        await owner.close()
        store.close_all_db_handles()


def test_the_turn_loop_asks_for_the_swap_before_each_request_only():
    from agent.turn_iteration_prep import begin_iteration
    calls = []
    budget = SimpleNamespace(consume=lambda: True)
    agent = SimpleNamespace(
        _interrupt_requested=False, quiet_mode=True, _drain_pending_redirect=lambda: None,
        _checkpoint_mgr=SimpleNamespace(new_turn=lambda: None), _budget_grace_call=False, iteration_budget=budget,
        _touch_activity=lambda *_: None, _route_switch_hook=lambda a: calls.append(a._api_call_count),
        _api_call_count=0, _fallback_activated=False)
    verdict = begin_iteration(agent, messages=[], conversation_history=[], original_user_message='hi',
                              api_call_count=0, interrupted=False, _turn_exit_reason='unknown')
    assert verdict.action == 'fallthrough' and calls == [0]  # before the request's own counter moves


def test_a_failing_swap_hook_never_stops_the_turn():
    from agent.turn_iteration_prep import begin_iteration
    budget = SimpleNamespace(consume=lambda: True)

    def boom(agent):
        raise RuntimeError('resolver down')
    agent = SimpleNamespace(
        _interrupt_requested=False, quiet_mode=True, _drain_pending_redirect=lambda: None,
        _checkpoint_mgr=SimpleNamespace(new_turn=lambda: None), _budget_grace_call=False, iteration_budget=budget,
        _touch_activity=lambda *_: None, _route_switch_hook=boom, _api_call_count=0, _fallback_activated=False)
    verdict = begin_iteration(agent, messages=[], conversation_history=[], original_user_message='hi',
                              api_call_count=0, interrupted=False, _turn_exit_reason='unknown')
    assert verdict.action == 'fallthrough'


@pytest.mark.asyncio
async def test_an_unanswered_card_keeps_the_pick_pending_and_a_failed_live_swap_lands_at_the_boundary(
        tmp_path, monkeypatch):
    from gateway.session_contract import Submission
    from gateway.session_live_switch import live_switch_hook
    started, release = threading.Event(), asyncio.Event()
    events, state = [], {}

    async def handle(event):
        if event.text == 'RUNNING':
            started.set()
            await release.wait()
        return 'ok'
    store, db, authority, owner, ref = await _guarded_owner(tmp_path, monkeypatch, handle, events)
    state.update(authority=authority, ref=ref)
    agent = _fake_agent()
    agent.switch_model = lambda **kw: (_ for _ in ()).throw(RuntimeError('client rebuild failed'))
    hook = live_switch_hook(authority, ref.session_id)
    try:
        await authority.submit(owner.actor, Submission('running', ref, {'text': 'RUNNING'}, 'queue'))
        await async_wait_until(started.is_set, timeout=10, what='the turn is running')
        assert (await _mutate(owner, db, ref, 'pick', 'guarded'))['result']['status'] == 'deferred'
        await async_wait_until(lambda: asks(events), timeout=10, what='asked')
        release.set()
        await _run_turn(authority, owner, db, ref, 'NEXT')
        # Nobody answered: the pick is still pending, not applied and not dropped.
        assert session_row(db, ref.session_id)['model'] == 'frozen'
        assert not [p for t, p in events if p.get('status') == 'refused']
        assert len(asks(events)) == 1
        from gateway.session_persistence import authority_persistence
        slot = authority_persistence(authority).runtime.deferred_pick(ref.session_id)
        assert slot is not None and slot.pick['payload'] == {'model': 'guarded'}
        # Answered later, with the live swap failing: the next boundary commits it, with no second question.
        snap = session_row(db, ref.session_id)
        done = await owner.dispatch({'id': 9, 'method': 'session.mutate', 'params': {
            'session_id': ref.session_id, 'request_id': 'confirmed', 'expected_revision': snap['runtime_revision'],
            'expected_generation': snap['runtime_generation'], 'operation': 'model',
            'payload': {'model': 'guarded', 'confirm': asks(events)[0]['confirm']}}})
        assert done['result']['model'] == 'guarded', done
        await asyncio.to_thread(hook, agent)  # nothing pending now: a no-op
        assert len(asks(events)) == 1
    finally:
        release.set()
        await owner.close()
        store.close_all_db_handles()
