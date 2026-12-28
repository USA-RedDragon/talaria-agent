import os
import random
import shutil
import sqlite3
import subprocess
import sys
from collections import Counter
from concurrent.futures import ThreadPoolExecutor
from contextlib import closing, contextmanager
from statistics import median
from threading import Barrier, Lock
from time import thread_time_ns

import pytest

from persistence import DeclarativeDrift, SessionId
from persistence.sqlite._holder import StoreHolder
from persistence_assembly import open_persistence, open_persistence_reader, open_store_admin, profile_scope
from tests.fixtures.storage_holder import drift_probe_seam, raw_holder


@pytest.fixture
def populated_store(tmp_path):
    path = tmp_path / "state.db"
    (tmp_path / "config.yaml").write_text("database:\n  cache_size: -2048\n", encoding="utf-8")
    with open_persistence(profile_scope(home=tmp_path), eager=True):
        pass
    with closing(sqlite3.connect(path)) as conn, conn:
        conn.executemany(
            "INSERT INTO sessions (id, source, started_at, ended_at, title) VALUES (?, 'cli', ?, ?, ?)",
            ((f"session-{i}", i, i + 1 if i >= 60 else None, f"Synthetic session {i}") for i in range(1800)),
        )
        conn.executemany(
            """INSERT INTO session_admissions
               (admission_id, request_id, principal_id, target_session_id, lineage_json, payload_json,
                payload_digest, intent, status)
               VALUES (?, ?, 'synthetic', ?, '[]', '{}', 'synthetic', 'queue', ?)""",
            ((f"admission-{i}", f"request-{i}", f"session-{i % 1800}", "queued" if i < 60 else "terminal")
             for i in range(20000)),
        )
    return path


@pytest.fixture
def sql_trace(monkeypatch):
    trace = Counter()
    lock = Lock()
    real_open, real_read_ctx = StoreHolder._connect_read_only, StoreHolder._read_ctx

    def record(site, sql):
        with lock:
            trace[site, sql] += 1

    def connect(self, timeout):
        conn = real_open(self, timeout)
        conn.set_trace_callback(lambda sql: record("open", sql))
        return conn

    @contextmanager
    def read_ctx(self, **kwargs):
        with real_read_ctx(self, **kwargs) as conn:
            if conn is not None:
                conn.set_trace_callback(lambda sql: record("read", sql))
            try:
                yield conn
            finally:
                if conn is not None:
                    conn.set_trace_callback(lambda sql: record("open", sql))

    monkeypatch.setattr(StoreHolder, "_connect_read_only", connect)
    monkeypatch.setattr(StoreHolder, "_read_ctx", read_ctx)
    return trace


def _declaration_queries(trace):
    return sum(count for (site, sql), count in trace.items()
               if site == "open" and sql.startswith('SELECT "') and sql.endswith("LIMIT 0"))


def _read_row(path, *, check_drift=True):
    with open_persistence_reader(path, check_drift=check_drift) as store:
        store.ready()
        return store.sessions.get(SessionId("session-0"), compact=True)


@pytest.mark.platforms('posix')
@pytest.mark.parametrize('check_drift', [True, False])
def test_reader_reuses_fts_probes_until_schema_changes(populated_store, sql_trace, check_drift):
    def flags():
        with open_persistence_reader(populated_store, check_drift=check_drift) as db:
            db.ready()
            holder = raw_holder(db)
            return holder._fts_enabled, holder._trigram_available

    assert flags() == (True, True)
    sql_trace.clear()
    with closing(sqlite3.connect(populated_store)) as writer:
        for _ in range(4):
            assert flags() == (True, True)
        probes = sum(n for (site, sql), n in sql_trace.items() if sql.startswith('SELECT * FROM messages_fts'))
        assert probes == 0
        writer.execute('DROP TABLE messages_fts_trigram')
        assert flags() == (True, False)


def _write_elsewhere(path, sql):
    subprocess.run(
        [sys.executable, "-c", "import sqlite3, sys; from contextlib import closing\n"
         "with closing(sqlite3.connect(sys.argv[1])) as conn:\n"
         "    conn.execute('PRAGMA wal_autocheckpoint=0')\n"
         "    conn.executescript(sys.argv[2])\n", str(path), sql],
        check=True, timeout=10,
    )


def _assert_drift(path):
    reason = open_store_admin(path).schema_drift_reason()
    assert reason == "no such column: gateway_hygiene_state.failure_streak"
    with pytest.raises(DeclarativeDrift) as caught:
        _read_row(path)
    assert str(caught.value) == reason


_DROP_DECLARED_COLUMN = "ALTER TABLE gateway_hygiene_state RENAME COLUMN failure_streak TO legacy_streak"
_RESTORE_DECLARED_COLUMN = "ALTER TABLE gateway_hygiene_state RENAME COLUMN legacy_streak TO failure_streak"


@pytest.mark.platforms("posix")
def test_one_shot_readers_skip_repeated_schema_probes(populated_store, sql_trace):
    path = populated_store
    first = _read_row(path)
    cold_probes = _declaration_queries(sql_trace)
    assert cold_probes > 10
    sql_trace.clear()

    with closing(sqlite3.connect(path)) as writer:
        assert writer.execute("PRAGMA journal_mode").fetchone()[0] == "wal"
        for _ in range(32):
            assert _read_row(path) == first
        writer.execute("UPDATE sessions SET title = 'Updated title' WHERE id = 'session-0'")
        writer.commit()
        for _ in range(32):
            assert _read_row(path).title == "Updated title"

    reads = sum(count for (site, sql), count in sql_trace.items()
                if site == "read" and sql.startswith("SELECT") and "FROM sessions" in sql)
    warm_probes = _declaration_queries(sql_trace)
    assert reads == 64
    assert warm_probes == 0, (cold_probes, warm_probes)


@pytest.mark.platforms("posix")
@pytest.mark.parametrize("mode", ["delete", "wal"])
def test_concurrent_readers_reuse_schema_after_main_file_commits(populated_store, sql_trace, mode):
    path = populated_store
    start = Barrier(4, timeout=10)

    def read(_):
        start.wait()
        return _read_row(path)

    with closing(sqlite3.connect(path)) as writer, ThreadPoolExecutor(max_workers=start.parties) as pool:
        pragma = "PRAGMA journal_mode=DELETE" if mode == "delete" else "PRAGMA journal_mode=WAL"
        assert writer.execute(pragma).fetchone()[0] == mode
        first = _read_row(path)
        assert _declaration_queries(sql_trace) > 10
        sql_trace.clear()
        for i in range(4):
            writer.execute("UPDATE sessions SET title=? WHERE id='session-1'", (f"Unrelated {i}",))
            writer.commit()
            if mode == "wal":
                assert writer.execute("PRAGMA wal_checkpoint(TRUNCATE)").fetchone()[0] == 0
            assert list(pool.map(read, range(start.parties))) == [first] * start.parties

    assert sql_trace["open", "PRAGMA main.schema_version"] == 16
    assert _declaration_queries(sql_trace) == 0


@pytest.mark.platforms("posix")
def test_randomized_checked_reads_match_uncached_schema_and_rows(populated_store, sql_trace):
    path = populated_store
    actions = ["other", "title", "checkpoint", "rename", "rename", "rollback"] * 6
    random.Random(292).shuffle(actions)
    with closing(sqlite3.connect(path)) as writer:
        assert writer.execute("PRAGMA journal_mode").fetchone()[0] == "wal"
        _read_row(path)
        missing = False
        for i, action in enumerate(actions):
            rename = _RESTORE_DECLARED_COLUMN if missing else _DROP_DECLARED_COLUMN
            if action == "rename":
                writer.execute(rename)
                missing = not missing
            elif action == "rollback":
                writer.execute("BEGIN")
                writer.execute(rename)
                writer.rollback()
            else:
                target = "session-0" if action == "title" else "session-1"
                writer.execute("UPDATE sessions SET title=? WHERE id=?", (f"Update {i}", target))
                writer.commit()
                if action == "checkpoint":
                    assert writer.execute("PRAGMA wal_checkpoint(TRUNCATE)").fetchone()[0] == 0
            reason = open_store_admin(path).schema_drift_reason()
            assert bool(reason) == missing
            if reason:
                with pytest.raises(DeclarativeDrift) as caught:
                    _read_row(path)
                assert str(caught.value) == reason
            else:
                expected = _read_row(path, check_drift=False)
                sql_trace.clear()
                assert _read_row(path) == expected
                assert (_declaration_queries(sql_trace) > 0) == (action == "rename"), (i, action)


@pytest.mark.platforms("posix")
def test_cross_process_wal_ddl_invalidates_schema_verdict(populated_store, sql_trace):
    path = populated_store
    first = _read_row(path)
    with closing(sqlite3.connect(path)) as writer:
        assert writer.execute("PRAGMA journal_mode").fetchone()[0] == "wal"
        cookie = writer.execute("PRAGMA schema_version").fetchone()[0]
        declared_version = writer.execute("SELECT version FROM schema_version").fetchone()[0]
        main_stat = path.stat()
        _write_elsewhere(path, _DROP_DECLARED_COLUMN)
        assert path.stat().st_mtime_ns == main_stat.st_mtime_ns
        assert path.stat().st_ctime_ns == main_stat.st_ctime_ns
        assert writer.execute("PRAGMA schema_version").fetchone()[0] != cookie
        assert writer.execute("SELECT version FROM schema_version").fetchone()[0] == declared_version
        _assert_drift(path)
        assert _read_row(path, check_drift=False) == first
        _write_elsewhere(path, _RESTORE_DECLARED_COLUMN)
        sql_trace.clear()
        assert _read_row(path) == first
        assert _declaration_queries(sql_trace) > 10
        sql_trace.clear()
        assert _read_row(path) == first
        assert _declaration_queries(sql_trace) == 0


@pytest.mark.platforms("posix")
def test_open_checks_one_schema_snapshot_during_cross_process_ddl(populated_store, monkeypatch):
    path = populated_store
    probe_module, probe_name = drift_probe_seam()
    probe = getattr(probe_module, probe_name)

    def drift_after_cookie(conn, home):
        monkeypatch.setattr(probe_module, probe_name, probe)
        _write_elsewhere(path, _DROP_DECLARED_COLUMN)
        return probe(conn, home)

    with closing(sqlite3.connect(path)) as writer:
        assert writer.execute("PRAGMA journal_mode").fetchone()[0] == "wal"
        monkeypatch.setattr(probe_module, probe_name, drift_after_cookie)
        assert _read_row(path).title == "Synthetic session 0"
        _assert_drift(path)


@pytest.fixture
def same_cookie_replacement(populated_store):
    path = populated_store
    replacement = path.with_name("replacement.db")
    with closing(sqlite3.connect(path)) as original:
        assert original.execute("PRAGMA journal_mode=DELETE").fetchone()[0] == "delete"
        cookie = original.execute("PRAGMA schema_version").fetchone()[0]
    shutil.copyfile(path, replacement)
    with closing(sqlite3.connect(replacement)) as changed, changed:
        changed.execute("PRAGMA writable_schema=ON")
        changed.execute("UPDATE sqlite_schema SET sql=replace(sql, 'failure_streak', 'renamed_streak') "
                        "WHERE name='gateway_hygiene_state'")
        assert changed.execute("PRAGMA schema_version").fetchone()[0] == cookie
    return path, replacement


@pytest.mark.parametrize("in_place", [False, True], ids=["rename", "copy-over"])
def test_db_replacement_invalidates_equal_schema_cookie(same_cookie_replacement, in_place):
    path, replacement = same_cookie_replacement
    assert _read_row(path).title == "Synthetic session 0"
    original = path.stat()

    if in_place:
        shutil.copyfile(replacement, path)
        os.utime(path, ns=(original.st_atime_ns, original.st_mtime_ns))
        restored = path.stat()
        assert (restored.st_ino, restored.st_mtime_ns, restored.st_size) == (
            original.st_ino, original.st_mtime_ns, original.st_size,
        )
    else:
        os.replace(replacement, path)

    _assert_drift(path)


def test_db_replacement_between_fingerprint_and_connect_is_not_a_cache_hit(same_cookie_replacement, monkeypatch):
    path, replacement = same_cookie_replacement
    assert _read_row(path).title == "Synthetic session 0"
    connect = StoreHolder._connect_read_only

    def replace_then_connect(holder, timeout):
        monkeypatch.setattr(StoreHolder, "_connect_read_only", connect)
        os.replace(replacement, path)
        return connect(holder, timeout)

    monkeypatch.setattr(StoreHolder, "_connect_read_only", replace_then_connect)
    with pytest.raises(DeclarativeDrift, match=r"gateway_hygiene_state\.failure_streak"):
        _read_row(path)


@pytest.mark.platforms("posix")
def test_transient_symlink_retarget_cannot_borrow_another_files_verdict(same_cookie_replacement, monkeypatch):
    path, replacement = same_cookie_replacement
    alias = path.with_name("alias.db")
    alias.symlink_to(path)
    with StoreHolder(alias, read_only=True, check_drift=True):
        pass
    connect = StoreHolder._connect_read_only

    def redirect_for_connect(holder, timeout):
        alias.unlink()
        alias.symlink_to(replacement)
        try:
            return connect(holder, timeout)
        finally:
            alias.unlink()
            alias.symlink_to(path)

    monkeypatch.setattr(StoreHolder, "_connect_read_only", redirect_for_connect)
    with pytest.raises(DeclarativeDrift, match=r"gateway_hygiene_state\.failure_streak"):
        with StoreHolder(alias, read_only=True, check_drift=True):
            pass


@pytest.mark.platforms("posix")
def test_cache_hit_preserves_connection_settings(populated_store, sql_trace, monkeypatch):
    monkeypatch.setattr('hermes_cli.config._LOAD_CONFIG_SIG_MEMO', {})
    monkeypatch.setattr('hermes_cli.config.LOAD_CONFIG_SIG_TTL_S', 0)
    path = populated_store
    assert _read_row(path).title == "Synthetic session 0"
    sql_trace.clear()
    (path.parent / "config.yaml").write_text("database:\n  cache_size: -3999\n", encoding="utf-8")
    with open_persistence_reader(path, check_drift=True, patience_s=0.125) as store, raw_holder(store)._read_ctx() as conn:
        assert conn.execute("PRAGMA cache_size").fetchone()[0] == -3999
        assert conn.execute("PRAGMA busy_timeout").fetchone()[0] == 125
        assert not conn.in_transaction
        with pytest.raises(sqlite3.OperationalError, match="readonly"):
            conn.execute("DELETE FROM sessions")
    assert _declaration_queries(sql_trace) == 0


@pytest.mark.platforms("posix")
def test_one_shot_reader_schema_cpu_budget(populated_store):
    path = populated_store
    expected = _read_row(path, check_drift=False)

    def cpu_per_open(check_drift):
        durations = []
        for _ in range(64):
            with open_persistence_reader(path, check_drift=check_drift) as store:
                start = thread_time_ns()
                store.ready()
                durations.append(thread_time_ns() - start)
                assert store.sessions.get(SessionId("session-0"), compact=True) == expected
        return median(durations)

    _read_row(path)
    unchecked_a, checked_b, checked_c, unchecked_d = [cpu_per_open(check) for check in (False, True, True, False)]
    checked = median((checked_b, checked_c))
    unchecked = median((unchecked_a, unchecked_d))
    print(f"one-shot reader open CPU: unchecked={unchecked / 1000:.1f} us checked={checked / 1000:.1f} us")
    assert checked < unchecked * 1.5, (unchecked, checked)
