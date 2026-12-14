"""A newer model pick supersedes the pick still stored for the session (``sessions.newest_pick_supersedes``)."""
import asyncio
import json
from pathlib import Path
import threading

import pytest

from tests.fixtures.storage_holder import raw_holder
from tests.fixtures.storage_read import conversation, session_row
from tests.fixtures.storage_seed import seed_messages
from tests.gateway.test_session_mutation_model_busy import _owner, _run_turn
from tests.waiting import async_wait_until


async def _guarded_setup(tmp_path, monkeypatch, enabled):
    """A session whose context trips the large-context guard, with a guarded pick stored and asked."""
    from agent.usage_anchor import USAGE_ANCHOR_MODEL_CONFIG_KEY, capture_usage_anchor
    from gateway.session_contract import Submission
    from hermes_cli import model_selection_guards, model_switch
    monkeypatch.setattr(model_selection_guards, '_context_cache_threshold', lambda: 1000)
    started, release = threading.Event(), asyncio.Event()
    events = []

    async def handle(event):
        if event.text.startswith('RUNNING'):
            started.set()
            await release.wait()
        return 'ok'
    store, db, authority, owner, ref = _owner(tmp_path, monkeypatch, handle)
    if enabled:
        (Path(db.scope.profile_dir) / 'config.yaml').write_text('sessions:\n  newest_pick_supersedes: true\n')
    switch = model_switch.switch_model
    monkeypatch.setattr(model_switch, 'switch_model', lambda **k: model_switch.ModelSwitchResult(
        success=False, new_model='', target_provider='') if k['raw_input'] == 'gone' else switch(**k))
    authority.runner._cached_agent_for = lambda route: None
    stream = authority.sessions[ref.session_id].event_stream
    publish = stream.publish
    monkeypatch.setattr(stream, 'publish', lambda sid, payload, **k: (
        events.append((k.get('event_type'), payload)), publish(sid, payload, **k))[1])
    seed_messages(db, ref.session_id, {'role': 'user', 'content': 'hello'}, {'role': 'assistant', 'content': 'hi'})
    db.sessions.patch_model_config(ref.session_id, {USAGE_ANCHOR_MODEL_CONFIG_KEY: capture_usage_anchor(
        250_000, 10, conversation(db, ref.session_id))})
    await authority.submit(owner.actor, Submission('running', ref, {'text': 'RUNNING'}, 'queue'))
    await async_wait_until(started.is_set, timeout=10, what='the first turn is running')
    assert (await _mutate(owner, db, ref, 'pick-a', 'model-a'))['result']['status'] == 'deferred'
    await async_wait_until(lambda: _asks(events), timeout=10, what='the stored pick asked')
    release.set()
    await async_wait_until(lambda: authority.sessions[ref.session_id].task is None
                           or authority.sessions[ref.session_id].task.done(), timeout=10, what='the turn settled')
    return store, db, authority, owner, ref, events, (started, release)


def _asks(events):
    return [p for t, p in events if t == 'session.updated' and p.get('status') == 'confirmation_required']


def _stored(db, ref):
    with raw_holder(db)._read_ctx() as conn:
        row = conn.execute('SELECT value FROM state_meta WHERE key=?',
                           ('gateway.deferred_pick.v1.' + ref.session_id,)).fetchone()
    return json.loads(row[0]) if row else None


async def _mutate(owner, db, ref, rid, model, confirm=None, call=1, snap=None):
    snap = snap or session_row(db, ref.session_id)
    payload = {'model': model, **({'confirm': confirm} if confirm else {})}
    return await owner.dispatch({'id': call, 'method': 'session.mutate', 'params': {
        'session_id': ref.session_id, 'request_id': rid, 'expected_revision': snap['runtime_revision'],
        'expected_generation': snap['runtime_generation'], 'operation': 'model', 'payload': payload}})


async def _attach_ask(authority, ref, events):
    from gateway.session_deferred_pick import reask_on_attach
    before = len(_asks(events))
    await reask_on_attach(authority, ref, authority.sessions[ref.session_id])
    await async_wait_until(lambda: len(_asks(events)) > before, timeout=10, what='the stored pick asked again')
    return _asks(events)[-1]


@pytest.mark.asyncio
@pytest.mark.parametrize('enabled', [True, False])
async def test_a_newer_asked_pick_replaces_the_stored_one(tmp_path, monkeypatch, enabled):
    store, db, authority, owner, ref, events, _ = await _guarded_setup(tmp_path, monkeypatch, enabled)
    try:
        old = _asks(events)[0]
        assert old['target_model'] == 'model-a'
        newer = await _mutate(owner, db, ref, 'pick-b', 'model-b', call=2)
        assert newer.get('result', {}).get('status') == 'confirmation_required', newer
        stored = _stored(db, ref)
        assert stored['payload'] == {'model': 'model-a' if not enabled else 'model-b'}
        ask = await _attach_ask(authority, ref, events)
        assert ask['target_model'] == ('model-b' if enabled else 'model-a'), ask
        confirmed = await _mutate(owner, db, ref, 'confirm-a', 'model-a', confirm=old['confirm'], call=3)
        if enabled:
            assert confirmed['error']['data']['reason'] == 'pick_superseded', confirmed
            assert session_row(db, ref.session_id)['model'] == 'frozen'
            assert _stored(db, ref)['awaiting_confirm'] == newer['result']['confirm']
            done = await _mutate(owner, db, ref, 'confirm-b', 'model-b', confirm=newer['result']['confirm'], call=4)
            assert done['result']['model'] == 'model-b', done
            assert _stored(db, ref) is None
        else:
            assert confirmed['result'].get('model') == 'model-a', confirmed
    finally:
        await owner.close()
        store.close_all_db_handles()


@pytest.mark.asyncio
@pytest.mark.parametrize('enabled', [True, False])
async def test_a_newer_refused_pick_clears_the_stored_one(tmp_path, monkeypatch, enabled):
    store, db, _authority, owner, ref, events, _ = await _guarded_setup(tmp_path, monkeypatch, enabled)
    try:
        old = _asks(events)[0]
        refused = await _mutate(owner, db, ref, 'pick-gone', 'gone', call=2)
        assert refused['error']['data']['reason'] == 'model_resolution_failed', refused
        assert (_stored(db, ref) is None) is enabled
        confirmed = await _mutate(owner, db, ref, 'confirm-a', 'model-a', confirm=old['confirm'], call=3)
        if enabled:
            assert confirmed['error']['data']['reason'] == 'pick_superseded', confirmed
            assert session_row(db, ref.session_id)['model'] == 'frozen'
        else:
            assert confirmed['result'].get('model') == 'model-a', confirmed
    finally:
        await owner.close()
        store.close_all_db_handles()


@pytest.mark.asyncio
async def test_a_fence_refusal_leaves_the_stored_pick(tmp_path, monkeypatch):
    store, db, _authority, owner, ref, _events, _ = await _guarded_setup(tmp_path, monkeypatch, True)
    try:
        snap = session_row(db, ref.session_id)
        stale = await owner.dispatch({'id': 2, 'method': 'session.mutate', 'params': {
            'session_id': ref.session_id, 'request_id': 'stale', 'expected_revision': snap['runtime_revision'] + 7,
            'expected_generation': snap['runtime_generation'], 'operation': 'model', 'payload': {'model': 'model-b'}}})
        assert stale['error']['data']['reason'] == 'revision_conflict', stale
        assert _stored(db, ref)['payload'] == {'model': 'model-a'}
    finally:
        await owner.close()
        store.close_all_db_handles()


@pytest.mark.asyncio
async def test_a_newer_deferred_pick_supersedes_the_asked_one(tmp_path, monkeypatch):
    from gateway.session_contract import Submission
    store, db, authority, owner, ref, events, (started, release) = await _guarded_setup(tmp_path, monkeypatch, True)
    try:
        old = _asks(events)[0]
        started.clear()
        release.clear()
        await authority.submit(owner.actor, Submission('running2', ref, {'text': 'RUNNING2'}, 'queue'))
        await async_wait_until(started.is_set, timeout=10, what='a second turn is running')
        deferred = await _mutate(owner, db, ref, 'pick-b', 'model-b', call=2)
        assert deferred['result']['status'] == 'deferred', deferred
        stored = _stored(db, ref)
        # Asked right away (it is no longer held for the turn's end): its own question, not the old one's.
        assert stored['payload'] == {'model': 'model-b'} and stored['awaiting_confirm'] != old['confirm']
        confirmed = await _mutate(owner, db, ref, 'confirm-a', 'model-a', confirm=old['confirm'], call=3)
        assert confirmed['error']['data']['reason'] == 'pick_superseded', confirmed
        assert session_row(db, ref.session_id)['model'] == 'frozen'
        release.set()
    finally:
        release.set()
        await owner.close()
        store.close_all_db_handles()


@pytest.mark.asyncio
async def test_a_reasoning_level_stored_beside_the_pick_survives_a_newer_ask(tmp_path, monkeypatch):
    store, db, _authority, owner, ref, _events, _ = await _guarded_setup(tmp_path, monkeypatch, True)
    try:
        def add_level(conn):
            key = 'gateway.deferred_pick.v1.' + ref.session_id
            row = json.loads(conn.execute('SELECT value FROM state_meta WHERE key=?', (key,)).fetchone()[0])
            row['reasoning'] = {'principal_id': 'human', 'request_id': 'lvl', 'payload': {'effort': 'high'},
                                'application_id': 'deferred-pick:lvl'}
            conn.execute('UPDATE state_meta SET value=? WHERE key=?', (json.dumps(row), key))
        raw_holder(db)._execute_write(add_level)
        newer = await _mutate(owner, db, ref, 'pick-b', 'model-b', call=2)
        assert newer.get('result', {}).get('status') == 'confirmation_required', newer
        stored = _stored(db, ref)
        assert stored['payload'] == {'model': 'model-b'} and stored['reasoning']['payload'] == {'effort': 'high'}
    finally:
        await owner.close()
        store.close_all_db_handles()



@pytest.mark.asyncio
async def test_an_exact_retry_of_an_applied_confirm_gets_its_receipt_not_pick_superseded(tmp_path, monkeypatch):
    """The answer to the first send is lost (a restart took the connection): the same request id sent again is
    the same user action, so it returns what the first one did instead of a refusal naming a newer pick."""
    store, db, _authority, owner, ref, events, _ = await _guarded_setup(tmp_path, monkeypatch, True)
    try:
        old = _asks(events)[0]
        fences = session_row(db, ref.session_id)
        first = await _mutate(owner, db, ref, 'confirm-a', 'model-a', confirm=old['confirm'], call=2, snap=fences)
        assert first['result']['model'] == 'model-a', first
        assert session_row(db, ref.session_id)['model'] == 'model-a'
        again = await _mutate(owner, db, ref, 'confirm-a', 'model-a', confirm=old['confirm'], call=3, snap=fences)
        assert again.get('result', {}).get('model') == 'model-a', again
        # A different user action with the dead token is still refused.
        other = await _mutate(owner, db, ref, 'confirm-a-2', 'model-a', confirm=old['confirm'], call=4)
        assert other['error']['data']['reason'] == 'pick_superseded', other
    finally:
        await owner.close()
        store.close_all_db_handles()
