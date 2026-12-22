import sqlite3
from contextlib import closing

import pytest

import persistence_assembly
from persistence.core.errors import CorruptStoreError


def test_reads_group_activity_without_migrating_a_legacy_store(tmp_path):
    database = tmp_path / "shared-state.db"
    with closing(sqlite3.connect(database)) as conn:
        conn.executescript("""
            CREATE TABLE hosted_rooms (room_id TEXT PRIMARY KEY, authority_gateway_id TEXT NOT NULL,
                                       created_at REAL NOT NULL, disbanded_at REAL);
            CREATE TABLE hosted_room_events (room_id TEXT NOT NULL, kind TEXT NOT NULL, created_at REAL NOT NULL);
            CREATE TABLE hosted_room_links (room_id TEXT NOT NULL);
            INSERT INTO hosted_rooms VALUES ('at-cutoff', 'gw', 100, NULL), ('bot-reply', 'gw', 99, NULL),
                ('disbanded', 'gw', 80, 99), ('handed-off', 'root:gateway-store', 100, NULL);
            INSERT INTO hosted_room_events VALUES ('at-cutoff', 'message.user', 100),
                ('bot-reply', 'message.user', 99), ('bot-reply', 'message.member', 101);
            INSERT INTO hosted_room_links VALUES ('at-cutoff');
        """)
    original = database.read_bytes()
    files_before = set(tmp_path.iterdir())

    snapshot = persistence_assembly.open_group_activity_reader(database).read(since=100)

    assert set(snapshot.rooms) == {"at-cutoff", "bot-reply", "disbanded"}
    assert snapshot.rooms["at-cutoff"].active_since is True
    assert snapshot.rooms["at-cutoff"].created_since is True
    assert snapshot.rooms["at-cutoff"].has_peer is True
    assert snapshot.rooms["bot-reply"].active_since is False
    assert snapshot.rooms["bot-reply"].created_since is False
    assert snapshot.rooms["bot-reply"].has_peer is False
    assert snapshot.rooms["bot-reply"].disbanded is False
    assert snapshot.rooms["disbanded"].disbanded is True
    assert snapshot.retired_ids == frozenset()
    assert set(tmp_path.iterdir()) == files_before
    assert database.read_bytes() == original


def test_reports_a_corrupt_group_activity_store_as_a_persistence_error(tmp_path):
    database = tmp_path / "state.db"
    database.write_bytes(b"not a database" * 128)

    with pytest.raises(CorruptStoreError) as failure:
        persistence_assembly.open_group_activity_reader(database).read(since=100)

    assert isinstance(failure.value.__cause__, sqlite3.Error)
