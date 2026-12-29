"""``sessions.changed`` names what moved: ``session_ids`` (rows changed, added or removed since the last
broadcast, as the human picker lists them) and ``running`` (every session with a started or unknown
admission), so a client patches its list instead of re-reading ``session.list`` on every append.

Against a real store in a temp HERMES_HOME: the ids come from the store's projection revision, not a scan.
"""

import os
import sqlite3
import time
from contextlib import closing

import pytest

from persistence_assembly import close_stores_under, open_persistence, profile_scope, store_location
from tests.fixtures.storage_seed import seed_admission, seed_messages, seed_session
from tui_gateway import server, session_change_watch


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


@pytest.fixture()
def revision_home(watcher_home, monkeypatch):
    monkeypatch.setenv('TALARIA_REVISION_VIEWS', 'on')
    monkeypatch.setattr(server, '_revision_session_watch', None)
    yield watcher_home
    if server._revision_session_watch is not None:
        server._revision_session_watch.close()


def _warm(store):
    seed_session(store, 'one', 'cli')
    seed_messages(store, 'one', {'role': 'user', 'content': 'baseline'})
    server._groups_sig()


def test_local_commit_bypasses_legacy_session_scan(revision_home, monkeypatch):
    _, store, events = revision_home
    _warm(store)
    server._broadcast_watched_changes(now=0.0)
    legacy = server._session_db_content_sig
    scans = []

    def count_scan(path):
        scans.append(path)
        return legacy(path)

    monkeypatch.setattr(server, "_session_db_content_sig", count_scan)
    seed_messages(store, "one", {"role": "user", "content": "committed"})
    server._broadcast_watched_changes(now=2.0)
    assert scans == []
    assert _sessions_events(events) == [{"session_ids": ["one"], "running": []}]


def test_commit_hints_are_scoped_coalesced_and_post_commit(watcher_home):
    from persistence.commit_hints import CommitHints

    home, store, _ = watcher_home
    seed_session(store, "one", "cli", title="original")
    db_path = store_location(profile_scope(home=home))
    holder = store._bound_store().holder()
    with CommitHints([db_path]) as hints, CommitHints([home / "other.db"]) as other:
        def update(conn):
            conn.execute("UPDATE sessions SET title = 'committed' WHERE id = 'one'")
            assert hints.take() == set()

        def rollback(conn):
            conn.execute("UPDATE sessions SET title = 'rolled back' WHERE id = 'one'")
            raise ValueError("rollback")

        holder._execute_write(update)
        store.sessions.set_title("one", "second commit")
        assert hints.take() == {db_path}
        assert hints.take() == other.take() == set()
        with closing(sqlite3.connect(db_path)) as reader:
            assert reader.execute("SELECT title FROM sessions WHERE id = 'one'").fetchone() == ("second commit",)
        with pytest.raises(ValueError, match="rollback"):
            holder._execute_write(rollback)
        holder._execute_write(lambda conn: conn.execute("SELECT 1").fetchone())
        assert hints.take() == set()
    holder._execute_write(update)
    assert hints.take() == set()


def test_hint_reads_only_its_served_store(revision_home, monkeypatch):
    home, store, events = revision_home
    sibling_home = home / 'sibling'
    other_home = home / 'other'
    sibling_home.mkdir()
    other_home.mkdir()
    server._served_profile_homes.add(sibling_home)
    db_path = store_location(profile_scope(home=home))
    actual_read = session_change_watch.session_watch_snapshot
    reads = []

    def record(path, *args):
        reads.append(path)
        return actual_read(path, *args)

    monkeypatch.setattr(session_change_watch, 'session_watch_snapshot', record)
    with open_persistence(profile_scope(home=sibling_home)) as sibling, open_persistence(profile_scope(home=other_home)) as other:
        seed_session(sibling, 'sibling', 'cli')
        seed_session(other, 'not-served', 'cli')
        _warm(store)
        server._broadcast_watched_changes(now=0.0)
        assert set(reads) == {db_path, sibling_home / 'state.db'}
        reads.clear()
        seed_session(other, 'not-served-2', 'cli')
        server._broadcast_watched_changes(now=0.5)
        server._broadcast_watched_changes(now=1.0)
        assert reads == []
        store.sessions.set_title('one', 'renamed')
        server._broadcast_watched_changes(now=2.0)
        assert reads == [db_path]
        assert _sessions_events(events) == [{'session_ids': ['one'], 'running': []}]


def test_external_admission_commit_reconciles_without_a_hint(revision_home):
    home, store, events = revision_home
    _warm(store)
    seed_admission(store, 'one', 'turn', status='started')
    db_path = store_location(profile_scope(home=home))
    server._broadcast_watched_changes(now=0.0)
    with closing(sqlite3.connect(db_path)) as conn, conn:
        conn.execute("UPDATE session_admissions SET status = 'terminal', outcome = 'completed'")
    server._broadcast_watched_changes(now=2.0)
    assert _sessions_events(events) == []
    server._broadcast_watched_changes(now=5.0)
    assert _sessions_events(events) == [{'session_ids': [], 'running': []}]


def test_reconciliation_is_bounded_and_advances_to_each_store(revision_home, monkeypatch):
    home, store, events = revision_home
    _warm(store)
    for n in range(5):
        profile_home = home / f'profile-{n}'
        profile_home.mkdir()
        server._served_profile_homes.add(profile_home)
        with open_persistence(profile_scope(home=profile_home)) as sibling:
            seed_session(sibling, f's{n}', 'cli')
    actual_read = session_change_watch.session_watch_snapshot
    reads = []

    def record(path, *args):
        reads.append(path)
        return actual_read(path, *args)

    monkeypatch.setattr(session_change_watch, 'session_watch_snapshot', record)
    for now in (0.0, 0.5, 1.0):
        before = len(reads)
        server._broadcast_watched_changes(now=now)
        assert len(reads) - before <= 2
    assert len(set(reads)) == 6
    assert _sessions_events(events) == [{'running': []}]


def test_changed_id_overflow_is_an_invalidation(revision_home, monkeypatch):
    _, store, events = revision_home
    monkeypatch.setattr(server, '_SESSIONS_CHANGED_ID_CAP', 1)
    _warm(store)
    server._broadcast_watched_changes(now=0.0)
    seed_session(store, 'two', 'cli')
    seed_session(store, 'three', 'cli')
    server._broadcast_watched_changes(now=2.0)
    assert _sessions_events(events) == [{'running': []}]


def test_rate_limit_preserves_trailing_ids_and_visibility_filter(revision_home):
    _, store, events = revision_home
    _warm(store)
    server._broadcast_watched_changes(now=0.0)
    seed_session(store, 'two', 'cli')
    server._broadcast_watched_changes(now=2.0)
    seed_session(store, 'three', 'cli')
    seed_session(store, 'internal', 'tool')
    server._broadcast_watched_changes(now=2.5)
    seed_session(store, 'four', 'cli')
    assert _sessions_events(events) == [{'session_ids': ['two'], 'running': []}]
    server._broadcast_watched_changes(now=4.0)
    assert _sessions_events(events)[1:] == [{'session_ids': ['four', 'three'], 'running': []}]


def test_replaced_store_never_reuses_an_equal_revision(revision_home):
    home, store, events = revision_home
    _warm(store)
    db_path = store_location(profile_scope(home=home))
    server._broadcast_watched_changes(now=0.0)
    replaced = home / 'replacement.db'
    with closing(sqlite3.connect(db_path)) as source, closing(sqlite3.connect(replaced)) as target:
        source.backup(target)
    close_stores_under(home)
    os.replace(replaced, db_path)
    server._broadcast_watched_changes(now=5.0)
    assert _sessions_events(events) == [{'running': []}]


@pytest.mark.parametrize('mode', [None, 'off', 'shadow'])
def test_session_watcher_uses_hints_independent_of_picker(watcher_home, monkeypatch, mode):
    home, store, events = watcher_home
    if mode is None:
        monkeypatch.delenv('TALARIA_REVISION_VIEWS', raising=False)
    else:
        monkeypatch.setenv('TALARIA_REVISION_VIEWS', mode)
    _warm(store)
    reads = []
    legacy = server._session_db_content_sig

    def record(path):
        reads.append(path)
        return legacy(path)

    monkeypatch.setattr(server, '_session_db_content_sig', record)
    server._broadcast_watched_changes(now=0.0)
    store.sessions.set_title('one', 'local commit')
    server._broadcast_watched_changes(now=0.5)
    assert _sessions_events(events) == [{'session_ids': ['one'], 'running': []}]
    with closing(sqlite3.connect(store_location(profile_scope(home=home)))) as conn, conn:
        conn.execute("UPDATE sessions SET title = 'external' WHERE id = 'one'")
    server._broadcast_watched_changes(now=3.0)
    assert len(_sessions_events(events)) == 1
    server._broadcast_watched_changes(now=5.0)
    assert _sessions_events(events)[1:] == [{'session_ids': ['one'], 'running': []}]
    assert reads == []


def test_bounded_hint_drain_keeps_older_dirty_stores_first(tmp_path):
    from persistence.commit_hints import CommitHints, publish_commit

    first, second, third = (tmp_path / name for name in ('first', 'second', 'third'))
    with CommitHints([first, second, third]) as hints:
        for path in (first, second, third, first):
            publish_commit(path)
        assert hints.take(limit=1) == {first}
        publish_commit(first)
        assert hints.take(limit=1) == {second}
        hints.watch([first, second])
        assert hints.take() == {first}


@pytest.mark.parametrize('replace_scope', [False, True])
def test_retired_roster_drops_ids_held_by_the_broadcast_floor(revision_home, replace_scope):
    home, store, events = revision_home
    sibling_home = home / 'sibling'
    sibling_home.mkdir()
    server._served_profile_homes.add(sibling_home)
    with open_persistence(profile_scope(home=sibling_home)) as sibling:
        seed_session(sibling, 'formerly-served', 'cli')
        _warm(store)
        server._broadcast_watched_changes(now=0.0)
        store.sessions.set_title('one', 'prepare floor')
        server._broadcast_watched_changes(now=1.0)
        sibling.sessions.set_title('formerly-served', 'held')
        server._broadcast_watched_changes(now=1.5)
        server._served_profile_homes.clear()
        if replace_scope:
            server._served_profile_homes.add(home / 'replacement')
        server._broadcast_watched_changes(now=3.0)
        payloads = _sessions_events(events)
        assert payloads[0] == {'session_ids': ['one'], 'running': []}
        assert len(payloads) == 2 and 'session_ids' not in payloads[1]


@pytest.mark.parametrize('mode', [None, 'shadow', 'on'])
def test_flag_mode_does_not_add_an_admissions_index(watcher_home, monkeypatch, mode):
    home, store, _ = watcher_home
    if mode is None:
        monkeypatch.delenv('TALARIA_REVISION_VIEWS', raising=False)
    else:
        monkeypatch.setenv('TALARIA_REVISION_VIEWS', mode)
    seed_session(store, 'one', 'cli')
    db_path = store_location(profile_scope(home=home))
    with closing(sqlite3.connect(db_path)) as conn:
        assert conn.execute("SELECT name FROM sqlite_master WHERE name = 'idx_session_admissions_running'").fetchone() is None


def test_failed_hint_publication_cannot_fail_a_committed_write(watcher_home, monkeypatch):
    from persistence.commit_hints import CommitHints
    from persistence.sqlite import _holder

    home, store, _ = watcher_home
    seed_session(store, 'one', 'cli')
    db_path = store_location(profile_scope(home=home))
    attempts = []

    def fail(path):
        attempts.append(path)
        raise RuntimeError('test publication failure')

    monkeypatch.setattr(_holder, 'publish_commit', fail)
    with CommitHints([db_path]):
        store.sessions.set_title('one', 'durable')
    assert attempts == [db_path]
    with closing(sqlite3.connect(db_path)) as conn:
        assert conn.execute("SELECT title FROM sessions WHERE id = 'one'").fetchone() == ('durable',)


def test_busy_external_writer_keeps_exact_reconciliation_baseline(revision_home, monkeypatch):
    home, store, events = revision_home
    _warm(store)
    db_path = store_location(profile_scope(home=home))
    close_stores_under(home)
    only_sessions = {'sessions.changed': server._CHANGE_WATCHES['sessions.changed']}
    monkeypatch.setattr(server, '_CHANGE_WATCHES', only_sessions)
    with closing(sqlite3.connect(db_path, isolation_level=None)) as conn:
        assert conn.execute('PRAGMA journal_mode=DELETE').fetchone() == ('delete',)
        server._broadcast_watched_changes(now=0.0)
        conn.execute('BEGIN EXCLUSIVE')
        conn.execute("UPDATE sessions SET title = 'external' WHERE id = 'one'")
        server._broadcast_watched_changes(now=5.0)
        assert _sessions_events(events) == []
        conn.commit()
        server._broadcast_watched_changes(now=10.0)
        assert _sessions_events(events) == [{'session_ids': ['one'], 'running': []}]


@pytest.mark.parametrize('mode', ['off', 'shadow', 'on'])
def test_long_admissions_history_reuses_running_until_picker_change(revision_home, monkeypatch, mode):
    from persistence.sqlite.housekeeping._session_watch import read_session_watch

    monkeypatch.setenv('TALARIA_REVISION_VIEWS', mode)
    home, store, events = revision_home
    _warm(store)
    db_path = store_location(profile_scope(home=home))
    with closing(sqlite3.connect(db_path)) as conn, conn:
        conn.execute('''
            WITH RECURSIVE nums(n) AS (VALUES (1) UNION ALL SELECT n + 1 FROM nums WHERE n < 2048)
            INSERT INTO session_admissions (admission_id, request_id, principal_id, target_session_id, lineage_json,
                payload_json, payload_digest, intent, status, outcome, owner_epoch, generation)
            SELECT 'admission-' || n, 'request-' || n, 'fixture', 'one', '[]', '{}', 'fixture', 'queue',
                CASE WHEN n = 1 THEN 'started' ELSE 'terminal' END, NULL, 1, 1 FROM nums
        ''')
    server._broadcast_watched_changes(now=0.0)
    with closing(sqlite3.connect(db_path)) as conn:
        baseline = read_session_watch(conn, None, 500, complete_running=mode != 'on')
        assert baseline is not None
        if mode == 'on':
            store.sessions.set_title('one', 'renamed')
        else:
            seed_messages(store, 'one', {'role': 'assistant', 'content': 'new'})
        steps = 0

        def count_step():
            nonlocal steps
            steps += 1
            return 0

        conn.set_progress_handler(count_step, 1)
        changed = read_session_watch(conn, baseline.revision, 500, complete_running=mode != 'on')
        conn.set_progress_handler(None, 0)
    assert changed is not None and changed.rows == (('one', 'cli'),)
    assert 0 < steps < 256
    server._broadcast_watched_changes(now=2.0)
    expected = {} if mode == 'on' else {'running': ['one']}
    assert _sessions_events(events) == [{'session_ids': ['one'], **expected}]
    with closing(sqlite3.connect(db_path)) as conn, conn:
        conn.execute("UPDATE session_admissions SET status = 'terminal' WHERE admission_id = 'admission-1'")
    server._broadcast_watched_changes(now=5.0)
    expected = {} if mode == 'on' else {'running': []}
    assert _sessions_events(events)[1:] == [{'session_ids': [], **expected}]


def test_late_initial_reconciliation_invalidates_unproven_external_snapshot(revision_home):
    home, store, events = revision_home
    _warm(store)
    siblings = []
    for n in range(2):
        profile_home = home / f'sibling-{n}'
        profile_home.mkdir()
        server._served_profile_homes.add(profile_home)
        siblings.append(profile_home / 'state.db')
        with open_persistence(profile_scope(home=profile_home)) as sibling:
            seed_session(sibling, 'unseen', 'cli')
    server._broadcast_watched_changes(now=0.0)
    assert _sessions_events(events) == []
    missed = next(path for path in siblings if server._revision_session_watch.scopes[path].revision is None)
    with closing(sqlite3.connect(missed)) as conn, conn:
        conn.execute("UPDATE sessions SET title = 'external before baseline' WHERE id = 'unseen'")
    server._broadcast_watched_changes(now=0.5)
    assert _sessions_events(events) == [{'running': []}]


def test_hint_landing_after_initial_snapshot_is_not_lost(revision_home, monkeypatch):
    _, store, events = revision_home
    _warm(store)
    actual_read = session_change_watch.session_watch_snapshot

    def commit_after_read(path, *args):
        snapshot = actual_read(path, *args)
        monkeypatch.setattr(session_change_watch, 'session_watch_snapshot', actual_read)
        store.sessions.set_title('one', 'committed after baseline')
        return snapshot

    monkeypatch.setattr(session_change_watch, 'session_watch_snapshot', commit_after_read)
    server._broadcast_watched_changes(now=0.0)
    assert _sessions_events(events) == []
    server._broadcast_watched_changes(now=0.5)
    assert _sessions_events(events) == [{'session_ids': ['one'], 'running': []}]