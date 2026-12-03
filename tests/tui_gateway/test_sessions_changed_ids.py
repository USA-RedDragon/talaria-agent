"""``sessions.changed`` names what moved: ``session_ids`` (rows changed, added or removed since the last
broadcast, as the human picker lists them) and ``running`` (every session with a started or unknown
admission), so a client patches its list instead of re-reading ``session.list`` on every append.

Against a real store in a temp HERMES_HOME: the ids come from the store's projection revision, not a scan.
"""

import os
import sqlite3
import time

import pytest

from persistence_assembly import close_stores_under, open_persistence, profile_scope, store_location
from tests.fixtures.storage_seed import seed_admission, seed_messages, seed_session
from tui_gateway import server


@pytest.fixture()
def watcher_home(tmp_path, monkeypatch):
    (tmp_path / "config.yaml").write_text("display: {}\n")
    (tmp_path / "cron").mkdir()
    monkeypatch.setattr(server, "_hermes_home", str(tmp_path))
    monkeypatch.setattr(server, "_cfg_cache", None)
    monkeypatch.setattr(server, "_change_sigs", {})
    monkeypatch.setattr(server, "_change_checked_at", {})
    monkeypatch.setattr(server, "_change_broadcast_at", {})
    monkeypatch.setattr(server, "_sessions_db_sig_cache", {})
    monkeypatch.setattr(server, "_served_profile_homes", set())
    events = []
    monkeypatch.setattr(server, "_broadcast_global_event", lambda ev, payload=None: events.append((ev, payload)))
    store = open_persistence(profile_scope(home=tmp_path))
    yield tmp_path, store, events
    close_stores_under(tmp_path)


def _settle(home):
    """Age state.db and its WAL past the racy-mtime window so an unchanged file is a cache hit."""
    db = store_location(profile_scope(home=home))
    past = time.time_ns() - 10_000_000_000
    for path in (db, db.with_name(f"{db.name}-wal")):
        if path.exists():
            os.utime(path, ns=(past, past))
    return db


def _sessions_events(events):
    return [payload for event, payload in events if event == "sessions.changed"]


def _tick(now):
    time.sleep(0.01)
    server._broadcast_watched_changes(now=now)


def test_first_sighting_seeds_silently(watcher_home):
    _home, store, events = watcher_home
    seed_session(store, "s1", "cli")
    _tick(0.0)
    assert _sessions_events(events) == []


def test_appended_message_names_its_session(watcher_home):
    _home, store, events = watcher_home
    seed_session(store, "s1", "cli")
    seed_session(store, "s2", "cli")
    _tick(0.0)
    seed_messages(store, "s1", {"role": "user", "content": "hi"})
    _tick(10.0)
    assert _sessions_events(events) == [{"session_ids": ["s1"], "running": []}]


def test_new_and_deleted_rows_are_named(watcher_home):
    home, store, events = watcher_home
    seed_session(store, "old", "cli")
    _tick(0.0)
    seed_session(store, "new", "cli")
    _tick(10.0)
    store.sessions.delete("old", media_root=str(home / "media"))
    _tick(20.0)
    assert [payload["session_ids"] for payload in _sessions_events(events)] == [["new"], ["old"]]


def test_internal_and_subagent_rows_are_left_out(watcher_home):
    _home, store, events = watcher_home
    seed_session(store, "s1", "cli")
    _tick(0.0)
    for sid, source in (("tool", "tool"), ("kanban", "kanban"), ("api", "api_server"), ("child", "subagent"),
                        ("chat", "cli")):
        seed_session(store, sid, source)
    _tick(10.0)
    assert _sessions_events(events)[-1]["session_ids"] == ["chat"]


def test_subagent_rows_are_named_when_the_store_lists_them(watcher_home):
    home, store, events = watcher_home
    (home / "config.yaml").write_text("sessions:\n  show_subagents: true\n")
    seed_session(store, "s1", "cli")
    _tick(0.0)
    seed_session(store, "child", "subagent")
    _tick(10.0)
    assert _sessions_events(events)[-1]["session_ids"] == ["child"]


def test_admission_settling_with_no_row_change_broadcasts_the_running_set(watcher_home):
    home, store, events = watcher_home
    seed_session(store, "s1", "cli")
    seed_session(store, "s2", "cli")
    _tick(0.0)
    seed_admission(store, "s1", "turn-1", status="started")
    _tick(10.0)
    assert _sessions_events(events)[-1]["running"] == ["s1"]
    events.clear()
    # The settle lands with no sessions-row change at all: only the running set moved.
    db = store_location(profile_scope(home=home))
    conn = sqlite3.connect(db)
    conn.execute("UPDATE session_admissions SET status = 'terminal', outcome = 'completed' WHERE status = 'started'")
    conn.commit()
    conn.close()
    _tick(20.0)
    assert _sessions_events(events) == [{"session_ids": [], "running": []}]


def test_unknown_admission_counts_as_running(watcher_home):
    _home, store, events = watcher_home
    seed_session(store, "s1", "cli")
    _tick(0.0)
    seed_admission(store, "s1", "turn-1", status="unknown")
    _tick(10.0)
    assert _sessions_events(events)[-1]["running"] == ["s1"]


def test_unmoved_store_is_not_read(watcher_home, monkeypatch):
    home, store, events = watcher_home
    seed_session(store, "s1", "cli")
    _settle(home)
    _tick(0.0)
    _tick(10.0)  # a racy first read re-reads once; settled now
    opened = []
    import persistence_assembly
    real = persistence_assembly.open_persistence_reader
    monkeypatch.setattr(persistence_assembly, "open_persistence_reader",
                        lambda *a, **k: (opened.append(a), real(*a, **k))[1])
    _tick(20.0)
    _tick(30.0)
    assert opened == [] and _sessions_events(events) == []


def test_too_many_changed_ids_leave_the_key_out(watcher_home, monkeypatch):
    _home, store, events = watcher_home
    monkeypatch.setattr(server, "_SESSIONS_CHANGED_ID_CAP", 2)
    seed_session(store, "s1", "cli")
    _tick(0.0)
    for sid in ("a", "b", "c"):
        seed_session(store, sid, "cli")
    _tick(10.0)
    payload = _sessions_events(events)[-1]
    assert "session_ids" not in payload and payload["running"] == []


def test_too_many_running_leave_the_key_out(watcher_home, monkeypatch):
    _home, store, events = watcher_home
    monkeypatch.setattr(server, "_SESSIONS_CHANGED_ID_CAP", 1)
    seed_session(store, "s1", "cli")
    seed_session(store, "s2", "cli")
    _tick(0.0)
    seed_admission(store, "s1", "turn-1", status="started")
    seed_admission(store, "s2", "turn-2", status="started")
    _tick(10.0)
    assert "running" not in _sessions_events(events)[-1]


def test_store_without_a_projection_revision_leaves_the_ids_out(tmp_path, monkeypatch):
    """A foreign or legacy state.db (no revision triggers) still broadcasts, with ``running`` and no ids."""
    (tmp_path / "config.yaml").write_text("display: {}\n")
    for name, value in (("_hermes_home", str(tmp_path)), ("_cfg_cache", None), ("_change_sigs", {}),
                        ("_change_checked_at", {}), ("_change_broadcast_at", {}), ("_sessions_db_sig_cache", {}),
                        ("_served_profile_homes", set())):
        monkeypatch.setattr(server, name, value)
    events = []
    monkeypatch.setattr(server, "_broadcast_global_event", lambda ev, payload=None: events.append((ev, payload)))
    conn = sqlite3.connect(tmp_path / "state.db")
    conn.execute("CREATE TABLE sessions (id TEXT PRIMARY KEY, title TEXT, message_count INTEGER)")
    conn.execute("INSERT INTO sessions VALUES ('s1', 'a', 1)")
    conn.commit()
    _tick(0.0)
    conn.execute("UPDATE sessions SET title = 'b'")
    conn.commit()
    conn.close()
    _tick(10.0)
    assert _sessions_events(events) == [{"running": []}]


def test_floored_changes_are_unioned_into_the_trailing_broadcast(watcher_home):
    _home, store, events = watcher_home
    seed_session(store, "s1", "cli")
    seed_session(store, "s2", "cli")
    _tick(0.0)
    seed_messages(store, "s1", {"role": "user", "content": "one"})
    _tick(10.0)
    seed_messages(store, "s2", {"role": "user", "content": "two"})
    _tick(10.5)  # inside the 2 s floor: held
    seed_session(store, "s3", "cli")
    _tick(13.0)  # trailing edge: both moves since the last broadcast
    assert [payload["session_ids"] for payload in _sessions_events(events)] == [["s1"], ["s2", "s3"]]