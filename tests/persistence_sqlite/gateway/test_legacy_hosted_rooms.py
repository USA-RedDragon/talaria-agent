import sqlite3
from contextlib import closing
from dataclasses import replace

import pytest

from persistence.core.errors import CorruptStoreError, StoreUnavailable
from persistence.gateway.hosted_rooms import AuthoritySupersededError, RemoteRunReceipt, RoomGrantClaims
from persistence_assembly import open_persistence, profile_scope


def _open(path):
    from persistence_assembly import open_legacy_hosted_rooms

    return open_legacy_hosted_rooms(path)


def test_legacy_authority_claim_replays_on_the_exact_file(tmp_path):
    profile = open_persistence(profile_scope(home=tmp_path))
    with profile:
        profile.hosted_rooms.create_room(
            placement="shared", room_id="room", name="Legacy", members=[], authority_gateway_id="first", now=1,
        )
        path = tmp_path / "historical-room-file.db"
        with closing(sqlite3.connect(tmp_path / "shared-state.db")) as source, closing(sqlite3.connect(path)) as target:
            source.backup(target)
        legacy = _open(path)
        initial = dict(room_id="room", expected_gateway_id="first", expected_epoch=1, new_gateway_id="second",
                       event_id="claim-2", now=2)
        result = legacy.claim_authority(**initial)
        assert result["authority_epoch"] == 2
        assert result["claim_event"]["seq"] == result["latest_seq"]
        assert result["idempotent"] is False
        assert legacy.claim_authority(**initial)["idempotent"] is True
        assert profile.hosted_rooms.room_state(placement="shared", room_id="room")["authority_epoch"] == 1
        legacy.claim_authority(room_id="room", expected_gateway_id="second", expected_epoch=2,
                               new_gateway_id="third", event_id="claim-3", now=3)
        with pytest.raises(AuthoritySupersededError):
            legacy.claim_authority(**initial)


def test_legacy_read_uses_the_exact_file_and_translates_storage_failure(tmp_path):
    path = tmp_path / "historical-room-file.db"
    legacy = _open(path)
    assert not path.exists()
    assert legacy.peer_room_is_reserved(room_id="room", target_profile="ops", now=1) is False
    assert legacy.list_remote_run_receipts(room_id="room", target_profile="ops", session_id="session") == []
    assert path.is_file()
    corrupt_path = tmp_path / "corrupt-room-file.db"
    corrupt_path.write_bytes(b"this is not a database" * 256)
    with pytest.raises(CorruptStoreError):
        _open(corrupt_path).list_remote_run_receipts()
    with pytest.raises(StoreUnavailable):
        _open(corrupt_path / "child.db").list_remote_run_receipts()


def test_legacy_peer_reads_filter_and_order_receipts_and_ignore_expired_reservations(tmp_path):
    with open_persistence(profile_scope(home=tmp_path)) as profile:
        peers = profile.hosted_room_peers
        claims = RoomGrantClaims("room", "home", "first", 1, "member", "target", "ops", 1)
        peers.reserve_peer_room(placement="shared", claims=claims, expires_at=10, now=1)
        later = RemoteRunReceipt("room", "home", "first", 1, "member", "target", "ops", "earlier-task-key", 1,
                                 "run-later", "session")
        earlier = replace(later, task_id="later-task-key", run_id="run-earlier")
        another_profile = replace(earlier, target_profile="other", run_id="run-other")
        another_session = replace(earlier, member_id="other-member", run_id="run-other-session", session_id="other")
        for receipt, now in ((later, 3), (earlier, 2), (another_profile, 1), (another_session, 1)):
            peers.upsert_remote_run_receipt(placement="shared", receipt=receipt, now=now)
    legacy = _open(tmp_path / "shared-state.db")
    assert legacy.peer_room_is_reserved(room_id="room", target_profile="ops", now=9) is True
    assert legacy.peer_room_is_reserved(room_id="room", target_profile="ops", now=10) is False
    assert legacy.peer_room_is_reserved(room_id="room", target_profile="other", now=9) is False
    rows = legacy.list_remote_run_receipts(room_id="room", target_profile="ops", session_id="session")
    assert [row["run_id"] for row in rows] == ["run-earlier", "run-later"]
