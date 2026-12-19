"""SQLite schema migration and transaction boundaries for the parent result inbox."""

import sqlite3
from contextlib import closing

import pytest

from persistence import SessionId
from persistence.sqlite._schema import reconcile_state_schema
from persistence.sqlite.admin import SQLiteStoreAdmin
from persistence_assembly import open_persistence, profile_scope
from tests.contracts.authority.test_delegation_ledger_contract import complete, dispatch

PARENT = SessionId("parent-1")


def _legacy_store(home):
    home.mkdir()
    scope = profile_scope(home=home)
    with open_persistence(scope) as store:
        coord = store.coordination
        complete(coord, dispatch(coord, "delivered"))
        assert coord.mark_delegation_delivered(delegation_id="delivered")
        complete(coord, dispatch(coord, "pending"), at=100.0, state="interrupted")
        complete(coord, dispatch(coord, "no-parent", parent=None))
        dispatch(coord, "inflight")
        dispatch(coord, "partial")
        coord.record_unit_child(delegation_id="partial", entry={"task_index": 0})
    # Remove the inbox additions to leave the previous release's async_delegations rows intact.
    with closing(sqlite3.connect(home / "state.db")) as conn, conn:
        conn.execute("DROP TRIGGER async_delegations_result_inbox_update")
        conn.execute("DROP TRIGGER async_delegations_result_inbox_insert")
        conn.execute("DROP TABLE delegation_result_inbox")
        conn.execute("DELETE FROM state_meta WHERE key = 'delegation_result_inbox_backfilled'")
    return scope


@pytest.mark.parametrize("raw_first", [False, True])
def test_upgrade_backfills_only_pending_and_does_not_repeat_after_ack(tmp_path, raw_first):
    home = tmp_path / "home"
    scope = _legacy_store(home)
    if raw_first:
        with closing(sqlite3.connect(home / "state.db")) as conn:
            reconcile_state_schema(conn, home)
            assert conn.execute("SELECT delegation_id FROM delegation_result_inbox").fetchall() == [("pending",)]
    with open_persistence(scope) as store:
        coord = store.coordination
        (receipt,) = coord.pending_delegation_results(parent_session_id=PARENT)
        assert (receipt.delegation_id, receipt.state, receipt.result) == ("pending", "interrupted", {"status": "interrupted"})
        assert coord.ack_delegation_result(parent_session_id=PARENT, receipt_id=receipt.receipt_id)
    with open_persistence(scope) as store:
        coord = store.coordination
        assert coord.pending_delegation_results(parent_session_id=PARENT) == []
        complete(coord, "inflight")
        (receipt,) = coord.pending_delegation_results(parent_session_id=PARENT)
        assert receipt.delegation_id == "inflight"
        assert coord.get_delegation(delegation_id="partial").state == "running"


def test_inbox_snapshot_rolls_back_with_delegation_completion(tmp_path):
    home = tmp_path / "home"
    home.mkdir()
    with open_persistence(profile_scope(home=home)) as store:
        coord = store.coordination
        did = dispatch(coord, "atomic")
        # An independent writer exercises the same trigger as both completion writers.
        with closing(sqlite3.connect(home / "state.db")) as conn:
            with pytest.raises(RuntimeError, match="abort"):
                with conn:
                    conn.execute("UPDATE async_delegations SET state='error', completed_at=10 WHERE delegation_id=?", (did,))
                    assert conn.execute("SELECT state FROM delegation_result_inbox").fetchall() == [("error",)]
                    raise RuntimeError("abort")
        assert coord.get_delegation(delegation_id=did).state == "running"
        assert coord.pending_delegation_results(parent_session_id=PARENT) == []


def test_schema_recovery_preserves_inbox_without_recreating_acked_results(tmp_path):
    home = tmp_path / "home"
    home.mkdir()
    with open_persistence(profile_scope(home=home)) as store:
        coord = store.coordination
        complete(coord, dispatch(coord, "acked"), at=100.0)
        (acked,) = coord.pending_delegation_results(parent_session_id=PARENT)
        assert coord.ack_delegation_result(parent_session_id=PARENT, receipt_id=acked.receipt_id)
        complete(coord, dispatch(coord, "still-owed"), at=200.0)
        assert coord.mark_delegation_delivered(delegation_id="still-owed")
        (owed,) = coord.pending_delegation_results(parent_session_id=PARENT)

    output_home = tmp_path / "recovered"
    output_home.mkdir()
    report = SQLiteStoreAdmin.recover_transcripts(home / "state.db", output_home / "state.db")
    assert report["verified"]
    with open_persistence(profile_scope(home=output_home)) as store:
        assert store.coordination.pending_delegation_results(parent_session_id=PARENT) == [owed]
