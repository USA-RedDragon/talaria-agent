"""SQLite implementation of the Discord reconnect ledger."""

from __future__ import annotations

import datetime as dt
import json
import os
import sqlite3
import threading
import time
from contextlib import closing, contextmanager, suppress
from pathlib import Path
from typing import AbstractSet, Iterator

from hermes_constants import mkdir_under_hermes_home
from persistence import CorruptStoreError, StoreUnavailable
from sqlite_support import apply_wal_with_fallback

from .._backend import translated

_RETENTION_SECONDS = 30 * 86400


def _iso(at: float) -> str:
    return dt.datetime.fromtimestamp(at, dt.UTC).isoformat()


class SQLiteDiscordRecoveryLedger:
    def __init__(self, home: Path) -> None:
        self._directory = home / "gateway"
        self._lock = threading.Lock()
        self._initialized = False

    @contextmanager
    def _connection(self) -> Iterator[sqlite3.Connection]:
        with self._lock, translated():
            try:
                path = mkdir_under_hermes_home(self._directory) / "discord_message_recovery.db"
            except OSError as exc:
                raise StoreUnavailable(str(exc)) from exc
            with closing(sqlite3.connect(path, timeout=0.1)) as conn, conn:
                if not self._initialized:
                    self._initialize(conn)
                    with suppress(OSError):
                        os.chmod(path, 0o600)
                yield conn
            self._initialized = True

    def _initialize(self, conn: sqlite3.Connection) -> None:
        apply_wal_with_fallback(conn, db_label="discord_recovery.db")
        conn.executescript("""
            CREATE TABLE IF NOT EXISTS discord_messages (
                message_id TEXT PRIMARY KEY, channel_id TEXT, thread_id TEXT, parent_channel_id TEXT,
                author_id TEXT, created_at TEXT, status TEXT NOT NULL,
                replied INTEGER NOT NULL DEFAULT 0, emoji_ack INTEGER NOT NULL DEFAULT 0,
                outage_response INTEGER NOT NULL DEFAULT 0, response_message_id TEXT,
                attempts INTEGER NOT NULL DEFAULT 0, last_attempt_at TEXT, last_error TEXT,
                updated_at TEXT NOT NULL
            );
            CREATE TABLE IF NOT EXISTS discord_recovery_scans (
                scan_id TEXT PRIMARY KEY, started_at TEXT NOT NULL, completed_at TEXT, status TEXT NOT NULL,
                channels TEXT NOT NULL, window_seconds REAL NOT NULL, limit_count INTEGER NOT NULL,
                scanned INTEGER NOT NULL DEFAULT 0, missed INTEGER NOT NULL DEFAULT 0,
                dispatched INTEGER NOT NULL DEFAULT 0, error TEXT
            );
            CREATE TABLE IF NOT EXISTS discord_recovery_cursors (
                channel_id TEXT PRIMARY KEY, last_message_id TEXT NOT NULL, updated_at TEXT NOT NULL
            );
        """)
        cutoff = _iso(time.time() - _RETENTION_SECONDS)
        conn.execute("DELETE FROM discord_messages WHERE updated_at < ?", (cutoff,))
        conn.execute("DELETE FROM discord_recovery_scans WHERE COALESCE(completed_at, started_at) < ?", (cutoff,))
        conn.execute("DELETE FROM discord_recovery_cursors WHERE updated_at < ?", (cutoff,))

    def check_available(self) -> None:
        with self._connection() as conn:
            conn.execute("SELECT 1").fetchone()

    def get_channel_cursor(self, channel_id: str) -> str | None:
        with self._connection() as conn:
            row = conn.execute(
                "SELECT last_message_id FROM discord_recovery_cursors WHERE channel_id=?", (channel_id,),
            ).fetchone()
            return str(row[0]) if row else None

    def advance_channel_cursor(self, channel_id: str, message_id: str, *, at: float) -> None:
        with self._connection() as conn:
            conn.execute(
                """INSERT INTO discord_recovery_cursors (channel_id, last_message_id, updated_at)
                   VALUES (?, ?, ?)
                   ON CONFLICT(channel_id) DO UPDATE SET
                       last_message_id=excluded.last_message_id, updated_at=excluded.updated_at""",
                (channel_id, message_id, _iso(at)),
            )

    def record_message_seen(
        self, message_id: str, *, channel_id: str, thread_id: str | None,
        parent_channel_id: str | None, author_id: str, created_at: float | None, status: str, at: float,
    ) -> None:
        with self._connection() as conn:
            conn.execute(
                """INSERT INTO discord_messages (
                       message_id, channel_id, thread_id, parent_channel_id, author_id, created_at, status, updated_at
                   ) VALUES (?, ?, ?, ?, ?, ?, ?, ?)
                   ON CONFLICT(message_id) DO UPDATE SET
                       channel_id=excluded.channel_id,
                       thread_id=excluded.thread_id,
                       parent_channel_id=excluded.parent_channel_id,
                       author_id=excluded.author_id,
                       created_at=COALESCE(discord_messages.created_at, excluded.created_at),
                       status=CASE WHEN discord_messages.status='responded' OR excluded.status='discovered'
                                   THEN discord_messages.status ELSE excluded.status END,
                       updated_at=CASE WHEN discord_messages.status='responded' OR excluded.status='discovered'
                                       THEN COALESCE(NULLIF(discord_messages.updated_at, ''), excluded.updated_at)
                                       ELSE excluded.updated_at END""",
                (message_id, channel_id, thread_id, parent_channel_id, author_id,
                 None if created_at is None else _iso(created_at), status, _iso(at)),
            )

    def record_attempt(self, message_id: str, *, status: str, error: str | None, at: float) -> None:
        now = _iso(at)
        with self._connection() as conn:
            conn.execute(
                """UPDATE discord_messages
                      SET status=?, attempts=attempts+?, last_attempt_at=?, last_error=?, updated_at=?
                    WHERE message_id=?""",
                (status, int(status == "queued"), now, error, now, message_id),
            )

    def start_processing(self, message_id: str, *, emoji_ack: bool, at: float) -> None:
        with self._connection() as conn:
            conn.execute(
                "UPDATE discord_messages SET status='processing', emoji_ack=?, updated_at=? WHERE message_id=?",
                (int(emoji_ack), _iso(at), message_id),
            )

    def finish_processing(self, message_id: str, *, status: str, at: float) -> None:
        with self._connection() as conn:
            conn.execute(
                """UPDATE discord_messages
                      SET status=CASE WHEN status='responded' THEN status ELSE ? END,
                          replied=CASE WHEN ?='responded' THEN 1 ELSE replied END, updated_at=?
                    WHERE message_id=?""",
                (status, status, _iso(at), message_id),
            )

    def record_response(
        self, message_id: str, *, completed: bool, response_message_id: str | None, at: float,
    ) -> None:
        with self._connection() as conn:
            conn.execute(
                """INSERT INTO discord_messages (
                       message_id, status, replied, outage_response, response_message_id, updated_at
                   ) VALUES (?, ?, ?, 0, ?, ?)
                   ON CONFLICT(message_id) DO UPDATE SET
                       status=CASE WHEN excluded.replied THEN excluded.status ELSE discord_messages.status END,
                       replied=CASE WHEN excluded.replied THEN 1 ELSE discord_messages.replied END,
                       outage_response=CASE WHEN excluded.replied THEN 0 ELSE discord_messages.outage_response END,
                       response_message_id=COALESCE(excluded.response_message_id, discord_messages.response_message_id),
                       updated_at=excluded.updated_at""",
                (message_id, "responded" if completed else "failed", int(completed), response_message_id, _iso(at)),
            )

    def get_message_channel(self, message_id: str) -> str | None:
        with self._connection() as conn:
            row = conn.execute(
                "SELECT COALESCE(thread_id, channel_id) FROM discord_messages WHERE message_id=?", (message_id,),
            ).fetchone()
            return str(row[0]) if row and row[0] else None

    def is_complete(self, message_id: str) -> bool:
        with self._connection() as conn:
            row = conn.execute(
                "SELECT status, replied, outage_response FROM discord_messages WHERE message_id=?", (message_id,),
            ).fetchone()
            return bool(row and row[0] == "responded" and row[1] and not row[2])

    def has_active_claim(self, message_id: str, *, since: float) -> bool:
        with self._connection() as conn:
            row = conn.execute(
                "SELECT status, updated_at FROM discord_messages WHERE message_id=?", (message_id,),
            ).fetchone()
            return bool(row and row[0] in {"queued", "processing"} and row[1] >= _iso(since))

    def attempts_exhausted(self, message_id: str, *, limit: int) -> bool:
        with self._connection() as conn:
            row = conn.execute("SELECT attempts FROM discord_messages WHERE message_id=?", (message_id,)).fetchone()
            try:
                return bool(row and int(row[0] or 0) >= limit)
            except (TypeError, ValueError, OverflowError) as exc:
                raise CorruptStoreError(f"invalid Discord recovery attempt count for {message_id}") from exc

    def start_scan(
        self, scan_id: str, *, channels: AbstractSet[str], window_seconds: float, limit: int, at: float,
    ) -> None:
        with self._connection() as conn:
            conn.execute(
                """INSERT OR REPLACE INTO discord_recovery_scans
                      (scan_id, started_at, status, channels, window_seconds, limit_count)
                   VALUES (?, ?, 'running', ?, ?, ?)""",
                (scan_id, _iso(at), json.dumps(sorted(channels)), window_seconds, limit),
            )

    def finish_scan(
        self, scan_id: str, *, status: str, scanned: int, missed: int, dispatched: int, error: str | None, at: float,
    ) -> None:
        with self._connection() as conn:
            conn.execute(
                """UPDATE discord_recovery_scans
                      SET completed_at=?, status=?, scanned=?, missed=?, dispatched=?, error=? WHERE scan_id=?""",
                (_iso(at), status, scanned, missed, dispatched, error, scan_id),
            )
