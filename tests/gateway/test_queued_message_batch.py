"""A person's messages queued behind a running turn run as ONE turn when the next one starts
(``gateway.session_message_batch``); a command or a non-user input ends the batch."""
import asyncio
import threading

import pytest

from gateway.session_message_batch import BATCH_MAX
from persistence.core.errors import AuthorityRefusal
from tests.fixtures.legacy_seed import (
    admit_session_input, claim_session_input, hand_off_session_input, list_session_admissions,
    recover_session_inputs)
from tests.gateway.test_busy_event_digest import _drained, _event, _ledger, _Turns
from tests.gateway.test_session_authority_cancel_settlement import _authority, _submit


def _interactive(tmp_path, monkeypatch):
    db, authority = _authority(tmp_path, monkeypatch)
    authority.launch_sources['s'] = 'cli'
    return db, authority


async def _queue_behind_a_turn(authority, turns, texts):
    await _submit(authority, 'running')
    await asyncio.wait_for(turns.claimed.wait(), 30)
    for index, text in enumerate(texts):
        await _submit(authority, f'm{index}', text)
    for _ in range(20):
        await asyncio.sleep(0)
    assert turns.ran == ['running']
    turns.release.set()
    await _drained(authority)


@pytest.mark.asyncio
async def test_twenty_queued_messages_run_as_one_turn_in_order(tmp_path, monkeypatch):
    db, authority = _interactive(tmp_path, monkeypatch)
    turns = _Turns(monkeypatch)
    texts = [f'message number {index}' for index in range(20)]
    with db:
        await _queue_behind_a_turn(authority, turns, texts)
        ledger = _ledger(db)
        later = [row['admission_id'] for row in list_session_admissions(db, session_id='s', pending_only=False)[2:]]
    assert turns.ran == ['running', '\n\n'.join(texts)]
    assert turns.rows[1]['message_batch'] == [turns.rows[1]['admission_id'], *later]
    assert [outcome for _, _, outcome in ledger] == ['completed', 'completed'] + ['steered'] * 19


@pytest.mark.asyncio
async def test_a_single_queued_message_runs_unchanged(tmp_path, monkeypatch):
    db, authority = _interactive(tmp_path, monkeypatch)
    turns = _Turns(monkeypatch)
    with db:
        await _queue_behind_a_turn(authority, turns, ['only one'])
    assert turns.ran == ['running', 'only one']
    assert 'message_batch' not in turns.rows[1]


@pytest.mark.asyncio
async def test_single_queued_message_reads_batch_preflight_in_one_worker_job(tmp_path, monkeypatch):
    from gateway.session_message_batch import absorb_queued_messages
    from tests.gateway.test_session_authority_cancel_settlement import REF

    db, authority = _interactive(tmp_path, monkeypatch)
    admit_session_input(db, epoch=authority.epoch, principal_id='human', session_id='s',
                        request_id='head', payload={'text': 'unchanged'})
    head = claim_session_input(db, epoch=authority.epoch, session_id='s')
    submitted = []
    to_thread = asyncio.to_thread

    async def offload(fn, *args, **kwargs):
        submitted.append(fn)
        return await to_thread(fn, *args, **kwargs)

    monkeypatch.setattr(asyncio, 'to_thread', offload)
    assert await absorb_queued_messages(authority, REF, authority.sessions['s'], head) is head
    assert len(submitted) == 1


@pytest.mark.asyncio
async def test_a_command_or_an_event_in_the_middle_splits_the_batch(tmp_path, monkeypatch):
    db, authority = _interactive(tmp_path, monkeypatch)
    turns = _Turns(monkeypatch)
    with db:
        await _submit(authority, 'running')
        await asyncio.wait_for(turns.claimed.wait(), 30)
        await _submit(authority, 'a', 'first')
        await _submit(authority, 'b', 'second')
        await _submit(authority, 'c', '/model fast')
        await _submit(authority, 'd', 'third')
        await _submit(authority, 'e', 'fourth')
        _event(authority, ['completion', 'proc_a', 1.0], '[IMPORTANT: proc_a finished]')
        await _submit(authority, 'f', 'fifth')
        turns.release.set()
        await _drained(authority)
    assert turns.ran == ['running', 'first\n\nsecond', '/model fast', 'third\n\nfourth',
                         '[IMPORTANT: proc_a finished]', 'fifth']


@pytest.mark.asyncio
async def test_a_producer_session_never_batches(tmp_path, monkeypatch):
    db, authority = _authority(tmp_path, monkeypatch)
    turns = _Turns(monkeypatch)
    with db:
        await _queue_behind_a_turn(authority, turns, ['one', 'two'])
    assert turns.ran == ['running', 'one', 'two']


def test_each_message_keeps_its_attachments_in_order():
    from gateway.session_message_batch import _batch_row
    rows = [{'admission_id': 'a', 'payload': {'text': 'see', 'attachments_v1': {'media': [{'p': 1}], 'media_types': ['image/png']}}},
            {'admission_id': 'b', 'payload': {'text': 'and'}},
            {'admission_id': 'c', 'payload': {'text': 'this', 'attachments_v1': {'media': [{'p': 2}], 'media_types': ['image/jpeg']}}}]
    row = _batch_row(rows[0], rows)
    assert row['payload']['text'] == 'see\n\nand\n\nthis'
    assert row['payload']['attachments_v1'] == {'media': [{'p': 1}, {'p': 2}], 'media_types': ['image/png', 'image/jpeg']}
    assert rows[0]['payload']['attachments_v1']['media'] == [{'p': 1}]


def _seeded(tmp_path, monkeypatch, count):
    db, authority = _authority(tmp_path, monkeypatch)
    for index in range(count):
        admit_session_input(db, epoch=authority.epoch, principal_id='human', session_id='s',
                            request_id=f'r{index}', payload={'text': f't{index}'})
    return db, authority


def test_the_batch_is_taken_in_one_write_and_a_concurrent_claimer_gets_nothing(tmp_path, monkeypatch):
    db, authority = _seeded(tmp_path, monkeypatch, 30)
    with db:
        head = claim_session_input(db, epoch=authority.epoch, session_id='s')
        ids = [row['admission_id'] for row in list_session_admissions(db, session_id='s') if row['status'] == 'queued']
        barrier, results = threading.Barrier(2), []

        def take():
            barrier.wait()
            try:
                results.append(db.admissions.steer_batch(epoch=authority.epoch, admission_ids=ids,
                                                         generation=head['generation']))
            except AuthorityRefusal as exc:
                results.append(exc.reason)
        threads = [threading.Thread(target=take) for _ in range(2)]
        for thread in threads:
            thread.start()
        for thread in threads:
            thread.join(30)
        assert claim_session_input(db, epoch=authority.epoch, session_id='s') is None
        ledger = _ledger(db)
    sizes = sorted(len(result) for result in results)
    assert sizes == [0, 29], results
    assert [status for _, status, _ in ledger] == ['started'] + ['terminal'] * 29


def test_a_batch_without_its_running_claim_is_refused_whole(tmp_path, monkeypatch):
    db, authority = _seeded(tmp_path, monkeypatch, 3)
    with db:
        ids = [row['admission_id'] for row in list_session_admissions(db, session_id='s')]
        with pytest.raises(AuthorityRefusal) as refused:
            db.admissions.steer_batch(epoch=authority.epoch, admission_ids=ids[1:], generation=1)
        assert refused.value.reason == 'session_idle'
        assert [status for _, status, _ in _ledger(db)] == ['queued'] * 3


def test_a_crash_after_the_claim_never_runs_the_batch_twice(tmp_path, monkeypatch):
    db, authority = _seeded(tmp_path, monkeypatch, 4)
    with db:
        head = claim_session_input(db, epoch=authority.epoch, session_id='s')
        ids = [row['admission_id'] for row in list_session_admissions(db, session_id='s') if row['status'] == 'queued']
        db.admissions.steer_batch(epoch=authority.epoch, admission_ids=ids, generation=head['generation'])
        hand_off_session_input(db, epoch=authority.epoch, admission_id=head['admission_id'],
                               generation=head['generation'], record={'prompts': []},
                               transfers=dict.fromkeys(ids, True))
        epoch = db.runtime.begin_epoch(instance_id='next')
        recover_session_inputs(db, epoch=epoch)
        resumed = claim_session_input(db, epoch=epoch, session_id='s')
        assert resumed['admission_id'] == head['admission_id'] and resumed['resume'] == {'prompts': []}
        assert claim_session_input(db, epoch=epoch, session_id='s') is None
        ledger = _ledger(db)
    assert ledger == [('r0', 'started', None)] + [(f'r{index}', 'terminal', 'steered') for index in (1, 2, 3)]


def test_a_lost_claim_settles_its_batch_interrupted_never_queued(tmp_path, monkeypatch):
    db, authority = _seeded(tmp_path, monkeypatch, 3)
    with db:
        head = claim_session_input(db, epoch=authority.epoch, session_id='s')
        ids = [row['admission_id'] for row in list_session_admissions(db, session_id='s') if row['status'] == 'queued']
        db.admissions.steer_batch(epoch=authority.epoch, admission_ids=ids, generation=head['generation'])
        recover_session_inputs(db, epoch=db.runtime.begin_epoch(instance_id='next'))
        ledger = _ledger(db)
    assert ledger == [('r0', 'unknown', None), ('r1', 'terminal', 'interrupted'), ('r2', 'terminal', 'interrupted')]


@pytest.mark.asyncio
async def test_the_batch_is_capped(tmp_path, monkeypatch):
    db, authority = _interactive(tmp_path, monkeypatch)
    turns = _Turns(monkeypatch)
    monkeypatch.setattr('gateway.session_message_batch.BATCH_MAX', 3)
    with db:
        await _queue_behind_a_turn(authority, turns, ['a', 'b', 'c', 'd', 'e'])
    assert turns.ran == ['running', 'a\n\nb\n\nc', 'd\n\ne']
    assert BATCH_MAX == 50


def test_steers_queued_during_a_turn_reach_the_next_boundary_as_one():
    from tests.gateway.test_busy_event_digest import _Agent
    agent = _Agent()
    for text in ('first steer', 'second steer', 'third steer'):
        assert agent.steer(text, yield_tools=False)
    assert agent._drain_pending_steer() == 'first steer\nsecond steer\nthird steer'
    assert agent._drain_pending_steer() is None
