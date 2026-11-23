"""A replayed event published by a carried turn names its carrier in ``carried_from``; the
``session.events.since`` result contract must declare it."""

import pytest

from tui_gateway.contracts import registry as contracts


def _event(**extra):
    return {
        "type": "message.delta",
        "session_id": "s1",
        "payload": {"text": "hi"},
        "replay_epoch": "e1",
        "seq": 2,
        **extra,
    }


def _result(event):
    return {
        "events": [event],
        "latest_seq": 2,
        "last_sequence": 2,
        "epoch": "e0",
        "replay_epoch": "e1",
        "truncated": False,
        "snapshot_required": False,
        "count": 1,
    }


def test_events_since_result_accepts_carried_from():
    contract = contracts.CANONICAL_METHODS["session.events.since"]
    contracts.check_result(contract, _result(_event(carried_from={"replay_epoch": "199e7ec", "seq": 105427})))


def test_events_since_result_still_refuses_other_extra_keys():
    contract = contracts.CANONICAL_METHODS["session.events.since"]
    with pytest.raises(contracts.ContractViolation):
        contracts.check_result(contract, _result(_event(bogus=1)))


def test_events_since_result_rejects_malformed_carried_from():
    contract = contracts.CANONICAL_METHODS["session.events.since"]
    with pytest.raises(contracts.ContractViolation):
        contracts.check_result(contract, _result(_event(carried_from={"seq": "x"})))
