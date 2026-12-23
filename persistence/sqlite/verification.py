"""SQLite ledger for verification evidence."""

from __future__ import annotations

import json
import sqlite3
import threading
from collections.abc import Iterator, Sequence
from contextlib import contextmanager
from dataclasses import fields
from datetime import UTC, datetime, timedelta
from pathlib import Path
from typing import Optional

from hermes_cli.sqlite_util import open_db, transaction
from persistence.verification import (
    VerificationEvent,
    VerificationEvidence,
    VerificationStatus,
)

from ._backend import translated


_DB_LOCK = threading.Lock()
_EVIDENCE_FIELDS = tuple(field.name for field in fields(VerificationEvidence))
_MAX_EVIDENCE_AGE_DAYS = 30
_MAX_EVENTS_PER_SESSION_ROOT = 100
_MAX_TOTAL_UNREFERENCED_EVENTS = 10_000
_VERIFY_SCHEMA_VERSION = 1

_SCHEMA_DDL = (
    """
        CREATE TABLE IF NOT EXISTS meta (
            key TEXT PRIMARY KEY,
            value TEXT NOT NULL
        )
        """,
    """
        CREATE TABLE IF NOT EXISTS verification_events (
            id INTEGER PRIMARY KEY AUTOINCREMENT,
            created_at TEXT NOT NULL,
            session_id TEXT NOT NULL,
            cwd TEXT NOT NULL,
            root TEXT NOT NULL,
            command TEXT NOT NULL,
            canonical_command TEXT NOT NULL,
            kind TEXT NOT NULL,
            scope TEXT NOT NULL,
            status TEXT NOT NULL,
            exit_code INTEGER NOT NULL,
            output_summary TEXT NOT NULL
        )
        """,
    """
        CREATE TABLE IF NOT EXISTS verification_state (
            session_id TEXT NOT NULL,
            root TEXT NOT NULL,
            last_event_id INTEGER,
            last_edit_at TEXT,
            changed_paths_json TEXT NOT NULL DEFAULT '[]',
            PRIMARY KEY (session_id, root)
        )
        """,
    """
        CREATE INDEX IF NOT EXISTS idx_verification_events_session_root
        ON verification_events(session_id, root, id DESC)
        """,
)


def _connect(path: Path) -> sqlite3.Connection:
    return open_db(path, db_label="verification_evidence.db", initialize=_ensure_schema)


def _ensure_schema(conn: sqlite3.Connection) -> None:
    for ddl in _SCHEMA_DDL:
        conn.execute(ddl)
    conn.execute(
        "INSERT OR REPLACE INTO meta(key, value) VALUES ('schema_version', ?)",
        (str(_VERIFY_SCHEMA_VERSION),),
    )
    conn.commit()


def _prune_old_events(conn: sqlite3.Connection, *, session_id: str, root: str) -> None:
    """Bound ledger growth without deleting the current state pointer.

    Order matters: per-(session, root) cap, expire stale state rows, then expire
    old events and cap the total — never dropping an event still referenced
    by a ``verification_state.last_event_id``.
    """
    cutoff = (datetime.now(UTC) - timedelta(days=_MAX_EVIDENCE_AGE_DAYS)).isoformat()
    conn.execute(
        "DELETE FROM verification_events WHERE session_id = ? AND root = ? AND id NOT IN ("
        " SELECT id FROM verification_events WHERE session_id = ? AND root = ?"
        " ORDER BY id DESC LIMIT ?)",
        (session_id, root, session_id, root, _MAX_EVENTS_PER_SESSION_ROOT),
    )
    conn.execute(
        "DELETE FROM verification_state"
        " WHERE (last_edit_at IS NOT NULL AND last_edit_at < ?)"
        " OR (last_edit_at IS NULL AND last_event_id IN ("
        " SELECT id FROM verification_events WHERE created_at < ?))",
        (cutoff, cutoff),
    )
    conn.execute(
        "DELETE FROM verification_events WHERE created_at < ? AND id NOT IN ("
        " SELECT last_event_id FROM verification_state WHERE last_event_id IS NOT NULL)",
        (cutoff,),
    )
    conn.execute(
        "DELETE FROM verification_events WHERE id NOT IN ("
        " SELECT id FROM verification_events ORDER BY id DESC LIMIT ?)"
        " AND id NOT IN ("
        " SELECT last_event_id FROM verification_state WHERE last_event_id IS NOT NULL)",
        (_MAX_TOTAL_UNREFERENCED_EVENTS,),
    )


def _load_changed_paths(raw: str | None) -> list[str]:
    try:
        return json.loads(raw or "[]")
    except (TypeError, ValueError):
        return []


def _newest_workspace_verify(
    conn: sqlite3.Connection, *, root: str, since: str | None
) -> Optional[sqlite3.Row]:
    """Latest full passing ``hermes verify`` for ``root``, optionally not older than ``since``."""
    if since:
        return conn.execute(
            "SELECT * FROM verification_events"
            " WHERE root = ? AND kind = 'verify' AND status = 'passed' AND scope = 'full'"
            " AND created_at >= ?"
            " ORDER BY id DESC LIMIT 1",
            (root, since),
        ).fetchone()
    return conn.execute(
        "SELECT * FROM verification_events"
        " WHERE root = ? AND kind = 'verify' AND status = 'passed' AND scope = 'full'"
        " ORDER BY id DESC LIMIT 1",
        (root,),
    ).fetchone()


class SQLiteVerificationEvidenceRepository:
    def __init__(self, home: Path) -> None:
        self._path = home / "verification_evidence.db"

    @contextmanager
    def _transaction(self) -> Iterator[sqlite3.Connection]:
        with _DB_LOCK, translated(), transaction(_connect(self._path)) as connection:
            yield connection

    def record(self, evidence: VerificationEvidence, *, created_at: str) -> int:
        e = evidence
        with self._transaction() as conn:
            cur = conn.execute(
                "INSERT INTO verification_events("
                " created_at, session_id, cwd, root, command, canonical_command,"
                " kind, scope, status, exit_code, output_summary"
                ") VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?)",
                (created_at, e.session_id, e.cwd, e.root, e.command, e.canonical_command, e.kind, e.scope,
                 e.status, e.exit_code, e.output_summary),
            )
            if cur.lastrowid is None:
                raise RuntimeError("verification event insert did not return an id")
            event_id = int(cur.lastrowid)
            conn.execute(
                "INSERT INTO verification_state("
                " session_id, root, last_event_id, last_edit_at, changed_paths_json"
                ") VALUES (?, ?, ?, NULL, '[]')"
                " ON CONFLICT(session_id, root) DO UPDATE SET"
                " last_event_id = excluded.last_event_id,"
                " last_edit_at = NULL,"
                " changed_paths_json = '[]'",
                (e.session_id, e.root, event_id),
            )
            # A full passing ``hermes verify`` proves the workspace. Partial or
            # failed runs must not wipe another session's edit record (#103650).
            if e.kind == "verify" and e.status == "passed" and e.scope == "full":
                conn.execute(
                    "UPDATE verification_state"
                    " SET last_event_id = ?, last_edit_at = NULL, changed_paths_json = '[]'"
                    " WHERE root = ? AND session_id != ?",
                    (event_id, e.root, e.session_id),
                )
            _prune_old_events(conn, session_id=e.session_id, root=e.root)
            conn.commit()

        return event_id

    def mark_edited(self, *, session_id: str, root: str, edited_at: str, changed_paths: Sequence[str]) -> None:
        with self._transaction() as conn:
            row = conn.execute(
                "SELECT changed_paths_json FROM verification_state WHERE session_id = ? AND root = ?",
                (session_id, root),
            ).fetchone()
            # Merge with what was already recorded, bounded to the last 200 paths.
            existing = _load_changed_paths(row["changed_paths_json"]) if row is not None else []
            merged = sorted(set(existing) | set(changed_paths))[-200:]
            conn.execute(
                "INSERT INTO verification_state("
                " session_id, root, last_event_id, last_edit_at, changed_paths_json"
                ") VALUES (?, ?, NULL, ?, ?)"
                " ON CONFLICT(session_id, root) DO UPDATE SET"
                " last_edit_at = excluded.last_edit_at,"
                " changed_paths_json = excluded.changed_paths_json",
                (session_id, root, edited_at, json.dumps(merged)),
            )
            conn.commit()

    def status(self, *, session_id: str, root: str) -> VerificationStatus:
        with self._transaction() as conn:
            state = conn.execute(
                "SELECT last_event_id, last_edit_at, changed_paths_json"
                " FROM verification_state WHERE session_id = ? AND root = ?",
                (session_id, root),
            ).fetchone()
            if state is None:
                return VerificationStatus("unverified")
            event = None
            if state["last_event_id"] is not None:
                event = conn.execute("SELECT * FROM verification_events WHERE id = ?", (state["last_event_id"],)).fetchone()
            last_edit_at = state["last_edit_at"]
            stale = bool(event is not None and last_edit_at and last_edit_at > event["created_at"])
            if event is None or stale:
                shared = _newest_workspace_verify(conn, root=root, since=last_edit_at)
                if shared is not None:
                    event = shared
                    stale = False

            changed_paths = _load_changed_paths(state["changed_paths_json"])
            if event is None:
                return VerificationStatus("unverified", changed_paths=changed_paths)

            evidence = VerificationEvidence(**{name: event[name] for name in _EVIDENCE_FIELDS})
            return VerificationStatus(
                "stale" if stale else evidence.status,
                VerificationEvent(int(event["id"]), event["created_at"], evidence),
                changed_paths,
            )
