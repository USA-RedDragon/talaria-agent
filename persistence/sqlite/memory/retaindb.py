"""SQLite backend for the app-owned RetainDB ingest outbox."""

from __future__ import annotations

import json
import sqlite3
from contextlib import closing, contextmanager
from datetime import UTC, datetime
from pathlib import Path
from typing import Any, Iterator

from hermes_constants import assert_named_profile_home_live, mkdir_under_hermes_home
from persistence import CorruptStoreError, StoreUnavailable
from persistence.memory.retaindb import PendingRetainDBWrite

from .._backend import translated


class SQLiteRetainDBWriteQueue:
    def __init__(self, home: Path) -> None:
        self._home = home.absolute()
        self._url = (self._home / "retaindb_queue.db").as_uri()
        self._initialized = False

    @contextmanager
    def _connection(self) -> Iterator[sqlite3.Connection]:
        initializing = not self._initialized
        try:
            if initializing:
                mkdir_under_hermes_home(self._home)
            else:
                assert_named_profile_home_live(self._home)
        except OSError as exc:
            raise StoreUnavailable(str(exc)) from exc
        url = self._url + ("?mode=rwc" if initializing else "?mode=rw")
        with translated(), closing(sqlite3.connect(url, timeout=30, uri=True)) as conn, conn:
            if initializing:
                conn.execute("""CREATE TABLE IF NOT EXISTS pending (
                    id INTEGER PRIMARY KEY AUTOINCREMENT, user_id TEXT, session_id TEXT,
                    messages_json TEXT, created_at TEXT, last_error TEXT
                )""")
            yield conn
        self._initialized = True

    def list_pending(self, *, limit: int) -> list[PendingRetainDBWrite]:
        with self._connection() as conn:
            rows = conn.execute(
                "SELECT id, user_id, session_id, messages_json FROM pending ORDER BY id ASC LIMIT ?", (limit,),
            ).fetchall()
        pending = []
        for write_id, user_id, session_id, payload in rows:
            try:
                messages = json.loads(payload)
            except (ValueError, TypeError) as exc:
                raise CorruptStoreError(f"invalid RetainDB pending write {write_id}") from exc
            if not isinstance(messages, list):
                raise CorruptStoreError(f"invalid RetainDB pending write {write_id}")
            pending.append(PendingRetainDBWrite(write_id, user_id, session_id, messages))
        return pending

    def append(self, user_id: str, session_id: str, messages: list[dict[str, Any]], *, at: float) -> int:
        payload = json.dumps(messages, ensure_ascii=False)
        with self._connection() as conn:
            row = conn.execute(
                "INSERT INTO pending (user_id, session_id, messages_json, created_at) VALUES (?, ?, ?, ?)",
                (user_id, session_id, payload, datetime.fromtimestamp(at, UTC).isoformat()),
            )
            assert row.lastrowid is not None
            return row.lastrowid

    def acknowledge(self, write_id: int) -> None:
        with self._connection() as conn:
            conn.execute("DELETE FROM pending WHERE id = ?", (write_id,))

    def record_failure(self, write_id: int, error: str) -> None:
        with self._connection() as conn:
            conn.execute("UPDATE pending SET last_error = ? WHERE id = ?", (error, write_id))
