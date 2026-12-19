"""Parent inbox verbs are session-scoped operations of the worker receipt stream."""

import pytest

from persistence import SessionId
from persistence.conversation.sessions import NewSession
from persistence.workers.delegations import WorkerDelegationPayload
from tests.contracts._reference._authority import InjectedFailure, authority_state
from tests.contracts._reference.workers.receipt import WRITE_FAILPOINT
from tests.contracts.conftest import require_failpoints
from tests.contracts.workers._support import SESSION, ident, refused, register, revision
from tests.contracts.workers.test_worker_compaction_contract import CHILD, _lease, _publication, _seed_rows
from tests.contracts.workers.test_worker_delegations_contract import BIRTH, PID, LedgerWorker, seed_delegations


@pytest.mark.parametrize(('verb', 'key', 'value'), [
    ('pending_delegation_results', 'limit', 1),
    ('ack_delegation_result', 'receipt_id', 'a-receipt'),
])
def test_inbox_payload_cannot_redirect_a_verified_session(backend, scope_a, verb, key, value):
    worker = LedgerWorker(backend, scope_a, seed_delegations(backend, scope_a))
    for fields, reason in [({'parent_session_id': 'foreign'}, 'permission_denied'),
                           ({}, 'invalid_params'),
                           ({'parent_session_id': SESSION, 'execution_id': 'other'}, 'invalid_params')]:
        with refused(reason):
            worker.call(verb, sequence=1, **{key: WorkerDelegationPayload({key: value, **fields})})
    with refused('invalid_params'):
        worker.call(verb, sequence=1, **{key: True})
    worker.dispatch(sequence=1)  # refused attempts consumed no sequence


def test_worker_completion_enters_inbox_once_independent_of_transport(backend, scope_a):
    worker = LedgerWorker(backend, scope_a, seed_delegations(backend, scope_a))
    worker.dispatch()
    worker.complete(sequence=2)
    worker.complete(sequence=2)
    assert worker.deliver('claim', 'transport')
    assert worker.deliver('ack', 'transport')
    rows = worker.store.coordination.pending_delegation_results(parent_session_id=SESSION)
    assert len(rows) == 1
    row = rows[0]
    assert row.receipt_id and row.delegation_id == worker.row().delegation_id
    assert row.state == 'completed' and row.result == {'summary': 'durable'}


def test_inbox_replays_the_snapshot_and_only_the_original_ack(backend, scope_a):
    worker = LedgerWorker(backend, scope_a, seed_delegations(backend, scope_a))
    worker.dispatch()
    worker.complete()
    before = revision(worker.store)
    [row] = worker.call('pending_delegation_results', sequence=3, limit=1)
    assert revision(worker.store) == before
    assert worker.call('ack_delegation_result', sequence=4, receipt_id=row.receipt_id) is True
    assert worker.call('ack_delegation_result', sequence=4, receipt_id=row.receipt_id) is True
    assert worker.call('ack_delegation_result', receipt_id=row.receipt_id) is False
    assert worker.call('pending_delegation_results', limit=1) == []
    assert worker.call('pending_delegation_results', sequence=3, limit=1) == [row]
    with refused('admission_conflict'):
        worker.call('pending_delegation_results', sequence=3, limit=2)
    assert worker.pending_event() is not None  # model ack is not a delivery ack
    assert revision(worker.store) == before + 1
    worker.call('finish')
    # Do not retain a full copy of every reminder beyond the worker's lifetime.
    with refused('stale_generation'):
        worker.call('pending_delegation_results', sequence=3, limit=1)
    assert worker.call('ack_delegation_result', sequence=4, receipt_id=row.receipt_id) is True


def test_inbox_survives_worker_replacement_but_is_not_shared_with_a_fork(backend, scope_a):
    epoch = seed_delegations(backend, scope_a)
    worker = LedgerWorker(backend, scope_a, epoch)
    worker.dispatch()
    worker.complete()
    [row] = worker.call('pending_delegation_results', limit=1)
    worker.call('finish')
    fork = SessionId('other-session')
    worker.store.sessions.create(NewSession(session_id=fork, source='cli', parent_session_id=SESSION))
    register(backend, scope_a, epoch, execution_id='fork', session_id=fork)
    other = dict(ident(epoch, session_id=fork, execution_id='fork'), worker_pid=PID, worker_birth=BIRTH)
    workers = worker.store.worker_executions
    assert workers.pending_delegation_results(**other, limit=10) == []
    assert workers.ack_delegation_result(**(other | {'sequence': 2}), receipt_id=row.receipt_id) is False
    register(backend, scope_a, epoch, execution_id='next')
    replacement = LedgerWorker(backend, scope_a, epoch, execution_id='next')
    assert replacement.call('pending_delegation_results', limit=10) == [row]
    assert replacement.call('ack_delegation_result', receipt_id=row.receipt_id) is True


def test_worker_rotation_uses_current_verified_parent_for_ancestor_results(backend, scope_a):
    epoch = seed_delegations(backend, scope_a)
    worker = LedgerWorker(backend, scope_a, epoch)
    worker.dispatch()
    worker.complete()
    _seed_rows(worker.store, 'before')
    _lease(worker.store)
    worker.call('publish_compression_child', publication=_publication(source='cli'))
    target = dict(ident(epoch, session_id=CHILD, sequence=4), worker_pid=PID, worker_birth=BIRTH)
    workers = worker.store.worker_executions
    [row] = workers.pending_delegation_results(**target, limit=1)
    assert row.result == {'summary': 'durable'}
    assert workers.ack_delegation_result(**(target | {'sequence': 5}), receipt_id=row.receipt_id) is True
    assert worker.store.coordination.pending_delegation_results(parent_session_id=SESSION) == []


def test_worker_completion_and_ack_roll_back_with_the_receipt(backend, scope_a):
    require_failpoints(backend)
    worker = LedgerWorker(backend, scope_a, seed_delegations(backend, scope_a))
    worker.dispatch()
    failpoints = authority_state(backend, scope_a).failpoints
    failpoints.arm(WRITE_FAILPOINT)
    with pytest.raises(InjectedFailure):
        worker.complete(sequence=2)
    assert worker.store.coordination.pending_delegation_results(parent_session_id=SESSION) == []
    worker.complete(sequence=2)
    [row] = worker.call('pending_delegation_results', limit=1)
    failpoints.arm(WRITE_FAILPOINT)
    with pytest.raises(InjectedFailure):
        worker.call('ack_delegation_result', sequence=4, receipt_id=row.receipt_id)
    assert worker.store.coordination.pending_delegation_results(parent_session_id=SESSION) == [row]
    assert worker.call('ack_delegation_result', sequence=4, receipt_id=row.receipt_id) is True
