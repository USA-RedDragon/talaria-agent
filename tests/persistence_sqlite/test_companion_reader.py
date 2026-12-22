from contextlib import closing
import sqlite3

import pytest

from persistence.core.errors import StoreUnavailable
import persistence_assembly


@pytest.fixture
def companion_db(tmp_path):
    path = tmp_path / "snapshot?legacy#1.db"
    with closing(sqlite3.connect(path)) as conn, conn:
        conn.executescript("""
            CREATE TABLE sessions (
                id TEXT PRIMARY KEY, title TEXT, source TEXT, archived INTEGER,
                hidden INTEGER, last_activity_at REAL
            );
            CREATE TABLE messages (
                id INTEGER PRIMARY KEY, session_id TEXT, role TEXT, content TEXT,
                timestamp REAL, display_kind TEXT, display_metadata TEXT
            );
            INSERT INTO sessions VALUES
                ('main', 'Main chat', 'local', 0, 0, 30),
                ('older', NULL, 'cli', 0, 0, 25),
                ('archive', NULL, 'cli', 1, 0, 25),
                ('hidden', NULL, 'cli', 0, 1, 30),
                ('cron', NULL, 'cron', 0, 0, 30);
            INSERT INTO messages VALUES
                (1, 'main', 'user', 'first', 20, NULL, NULL),
                (2, 'main', 'user', 'not ours', 23, NULL, '{"authorship":{"by":"hermes"}}'),
                (3, 'main', 'user', '[ours]', 21, 'steer', '{"authorship":{"by":"user"}}'),
                (4, 'main', 'assistant', 'last reply', 15, NULL, NULL),
                (5, 'main', 'assistant', '', 30, NULL, NULL),
                (6, 'older', 'user', 'other chat', 27, NULL, NULL),
                (7, 'archive', 'user', 'archived words', 26, NULL, NULL),
                (8, 'hidden', 'user', 'hidden words', 20, NULL, NULL),
                (9, 'cron', 'user', 'job input', 20, NULL, NULL),
                (10, 'main', 'user', 'in insertion order', 20, NULL, NULL);
        """)
    return path


def test_recent_chats_keep_session_order_and_advance_only_past_user_words(companion_db):
    reader = persistence_assembly.open_companion_reader(companion_db)
    chats = reader.recent_chats(20, after={"main": 1}, per_chat=1)
    assert [chat.session_id for chat in chats] == ["older", "main"]
    assert chats[0].title == "older"
    assert chats[1].title == "Main chat"
    assert [message.content for message in chats[1].messages] == ["in insertion order"]
    assert chats[1].cursor == 10
    assert chats[1].last_reply == "last reply"


def test_user_messages_since_excludes_the_boundary_and_non_user_authorship(companion_db):
    reader = persistence_assembly.open_companion_reader(companion_db)
    messages = reader.user_messages_since("main", 20)
    assert [(message.id, message.content, message.timestamp) for message in messages] == [(3, "[ours]", 21)]


def test_user_history_keeps_archived_chats_in_message_order(companion_db):
    reader = persistence_assembly.open_companion_reader(companion_db)
    history = reader.user_history(20)
    assert [(row.session_id, row.message.id, row.folder) for row in history] == [
        ("main", 1, ""), ("main", 3, ""), ("older", 6, ""),
        ("archive", 7, ""), ("main", 10, ""),
    ]


def test_skill_loads_accepts_schema_without_tool_calls_without_modifying_file(companion_db):
    before = companion_db.read_bytes()
    entries = set(companion_db.parent.iterdir())
    reader = persistence_assembly.open_companion_reader(companion_db)
    assert reader.skill_loads(0) == []
    assert companion_db.read_bytes() == before
    assert set(companion_db.parent.iterdir()) == entries


def test_last_user_at_is_from_the_newest_user_row_not_timestamp_order(companion_db):
    reader = persistence_assembly.open_companion_reader(companion_db)
    assert reader.last_user_at("main") == 20
    assert reader.last_user_at("missing") is None


def test_peers_read_visible_chats_even_without_legacy_optional_columns(companion_db):
    reader = persistence_assembly.open_companion_reader(companion_db)
    peers = {row.id: row for row in reader.peers()}
    assert set(peers) == {"main", "older", "archive", "cron"}
    assert peers["main"].title == "Main chat"
    assert peers["archive"].archived is True
    assert peers["cron"].source == "cron"
    assert peers["main"].folder is peers["main"].cwd is peers["main"].parent_session_id is None


def test_missing_target_is_not_created(companion_db):
    missing = companion_db.with_name("absent.db")
    reader = persistence_assembly.open_companion_reader(missing)
    with pytest.raises(StoreUnavailable, match="unable to open database file"):
        reader.peers()
    assert not missing.exists()
