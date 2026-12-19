"""Parent completion inbox: persistence contract for reads and explicit acknowledgments."""

import pytest

from persistence import SessionId
from persistence.authority.coordination import (
    DELEGATION_MAX_RETAINED_TERMINAL, DELEGATION_RESULT_MAX_LIMIT, DELEGATION_RETENTION_SECONDS,
    DelegationRecovery, DeliveryState,
)
from persistence.conversation.sessions import NewSession
from tests.contracts.authority.test_delegation_ledger_contract import (
    NOW, clock, complete, dispatch,
)

PARENT = SessionId("parent-1")
OTHER = SessionId("parent-2")


def test_compression_continuation_inherits_inbox_but_fork_does_not(backend, scope_a):
    store = backend.open(scope_a)
    store.sessions.create(NewSession(session_id=PARENT, source="cli"))
    complete(store.coordination, dispatch(store.coordination, "before-compression"))
    (receipt,) = store.coordination.pending_delegation_results(parent_session_id=PARENT)
    store.sessions.end(PARENT, "compression")
    store.sessions.create(NewSession(session_id=OTHER, source="cli", parent_session_id=PARENT))
    fork = SessionId("fork")
    store.sessions.create(NewSession(session_id=fork, source="cli", parent_session_id=PARENT,
                                     model_config={"_branched_from": PARENT}))
    assert store.coordination.pending_delegation_results(parent_session_id=fork) == []
    assert not store.coordination.ack_delegation_result(parent_session_id=fork, receipt_id=receipt.receipt_id)
    assert store.coordination.pending_delegation_results(parent_session_id=OTHER) == [receipt]
    assert store.coordination.ack_delegation_result(parent_session_id=OTHER, receipt_id=receipt.receipt_id)
    assert store.coordination.pending_delegation_results(parent_session_id=PARENT) == []


def test_inbox_ack_is_owner_scoped_and_separate_from_delivery(backend, scope_a, scope_b):
    coord = backend.open(scope_a).coordination
    did = dispatch(coord, "d-result")
    complete(coord, did, state="error")
    receipts = coord.pending_delegation_results(parent_session_id=PARENT)
    assert isinstance(receipts, list)
    (item,) = receipts
    assert isinstance(item.receipt_id, str) and item.receipt_id and item.receipt_id != did
    assert (item.delegation_id, item.state, item.result) == (did, "error", {"status": "error"})
    assert coord.pending_delegation_results(parent_session_id=OTHER) == []
    other_profile = backend.open(scope_b).coordination
    assert other_profile.pending_delegation_results(parent_session_id=PARENT) == []
    assert not other_profile.ack_delegation_result(parent_session_id=PARENT, receipt_id=item.receipt_id)
    assert not coord.ack_delegation_result(parent_session_id=OTHER, receipt_id=item.receipt_id)
    assert coord.pending_delegation_results(parent_session_id=PARENT) == receipts
    assert coord.ack_delegation_result(parent_session_id=PARENT, receipt_id=item.receipt_id)
    assert not coord.ack_delegation_result(parent_session_id=PARENT, receipt_id=item.receipt_id)
    assert coord.pending_delegation_results(parent_session_id=PARENT) == []
    assert coord.get_delegation(delegation_id=did).delivery_state == DeliveryState.PENDING


def test_inbox_keeps_results_past_the_replay_horizon_and_ledger_prune(backend, scope_a, clock):
    coord = backend.open(scope_a).coordination
    oldest = dispatch(coord, "oldest")
    complete(coord, oldest, state="interrupted")
    (receipt,) = coord.pending_delegation_results(parent_session_id=PARENT)
    clock[0] += DELEGATION_RETENTION_SECONDS + 1
    assert coord.take_replayable_completions() == ()
    assert coord.get_delegation(delegation_id=oldest).delivery_state == DeliveryState.DROPPED
    for i in range(DELEGATION_MAX_RETAINED_TERMINAL + 1):
        did = dispatch(coord, f"new-{i}", at=clock[0], parent="parent-2")
        complete(coord, did, at=clock[0])
    coord.prune_delegation_ledger()
    assert coord.get_delegation(delegation_id=oldest) is None
    if backend.capabilities.reopen_durability:
        backend.reopen()
    coord = backend.open(scope_a).coordination
    assert coord.pending_delegation_results(parent_session_id=PARENT) == [receipt]
    assert coord.ack_delegation_result(parent_session_id=PARENT, receipt_id=receipt.receipt_id)
    if backend.capabilities.reopen_durability:
        backend.reopen()
    assert backend.open(scope_a).coordination.pending_delegation_results(parent_session_id=PARENT) == []


def test_stale_receipt_does_not_ack_a_recompleted_delegation(backend, scope_a):
    coord = backend.open(scope_a).coordination
    for summary in ("first", "second"):
        did = dispatch(coord, "same-id")
        coord.record_delegation_completion(delegation_id=did, state="completed", completed_at=NOW,
                                           event={}, result={"summary": summary})
    first, second = coord.pending_delegation_results(parent_session_id=PARENT)
    assert [first.result, second.result] == [{"summary": "first"}, {"summary": "second"}]
    assert first.receipt_id != second.receipt_id
    assert coord.ack_delegation_result(parent_session_id=PARENT, receipt_id=first.receipt_id)
    assert not coord.ack_delegation_result(parent_session_id=PARENT, receipt_id=first.receipt_id)
    assert coord.pending_delegation_results(parent_session_id=PARENT) == [second]


def test_intermediate_auto_resume_results_are_not_pending(backend, scope_a):
    coord = backend.open(scope_a).coordination
    did = dispatch(coord, "wait-for-resume")
    coord.record_unit_child(delegation_id=did, entry={"task_index": 0})
    assert coord.pending_delegation_results(parent_session_id=PARENT) == []
    coord.record_delegation_completion(delegation_id=did, state="interrupted", completed_at=NOW,
                                       event={}, result={"waiting": True}, delivery="delivered")
    assert coord.pending_delegation_results(parent_session_id=PARENT) == []
    # Reopening a delivery claim isn't a new completion.
    coord.reopen_admitted_completion(delegation_id=did)
    assert coord.pending_delegation_results(parent_session_id=PARENT) == []


def test_pending_inbox_is_bounded_and_stably_oldest_first(backend, scope_a):
    coord = backend.open(scope_a).coordination
    expected = [f"d-{i:03}" for i in range(DELEGATION_RESULT_MAX_LIMIT + 2)]
    for did in reversed(expected):
        complete(coord, dispatch(coord, did), at=NOW)
    complete(coord, dispatch(coord, "last-by-id"), at=NOW - 1)
    expected.insert(0, "last-by-id")
    assert [r.delegation_id for r in coord.pending_delegation_results(parent_session_id=PARENT)] == expected[:10]
    assert [r.delegation_id for r in coord.pending_delegation_results(parent_session_id=PARENT, limit=2)] == expected[:2]
    assert [r.delegation_id for r in coord.pending_delegation_results(parent_session_id=PARENT, limit=10_000)] == expected[:100]
    assert coord.pending_delegation_results(parent_session_id=PARENT, limit=-1) == []


@pytest.mark.parametrize("delivery", ["pending", "delivered"])
def test_recovery_uses_the_same_inbox_policy(backend, scope_a, delivery):
    coord = backend.open(scope_a).coordination
    did = dispatch(coord, "abandoned")
    (inflight,) = coord.list_inflight_delegations()
    recovery = DelegationRecovery(delegation_id=did, expected_state=inflight.state,
                                  expected_updated_at=inflight.updated_at, completed_at=NOW,
                                  event={}, result={"status": "unknown"}, delivery=delivery)
    assert coord.recover_abandoned_delegations(recoveries=[recovery]) == 1
    assert coord.recover_abandoned_delegations(recoveries=[recovery]) == 0
    receipts = coord.pending_delegation_results(parent_session_id=PARENT)
    if delivery == "pending":
        (receipt,) = receipts
        assert (receipt.delegation_id, receipt.state, receipt.result) == (did, "unknown", {"status": "unknown"})
    else:
        assert receipts == []
