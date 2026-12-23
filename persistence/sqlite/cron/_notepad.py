"""SQLite persistence for bounded, per-job notes."""

import sqlite3
import threading
from typing import Any, Optional

from ._storage import CronSQLiteTable, ensure_cron_dir, storage_errors


def _initialize_schema(conn: sqlite3.Connection) -> None:
    conn.execute(
        """CREATE TABLE IF NOT EXISTS cron_notepad (
             job_id TEXT NOT NULL,
             key TEXT NOT NULL,
             value TEXT NOT NULL,
             updated_at TEXT NOT NULL,
             PRIMARY KEY (job_id, key)
           )"""
    )


class SQLiteCronNotepad(CronSQLiteTable):
    _lock = threading.RLock()

    def _connect(self) -> sqlite3.Connection:
        from hermes_cli.sqlite_util import open_db

        ensure_cron_dir(self.path.parent)
        return open_db(self.path, db_label="cron/notepad.db", initialize=_initialize_schema)

    def set(self, job_id: str, key: str, value: str, now: str, max_total_bytes: int) -> dict[str, Any]:
        with self._transaction() as conn:
            row = conn.execute(
                """SELECT COALESCE(SUM(LENGTH(CAST(key AS BLOB))
                     + LENGTH(CAST(value AS BLOB))), 0)
                   FROM cron_notepad WHERE job_id=? AND key<>?""",
                (job_id, key),
            ).fetchone()
            other_bytes = int(row[0])
            entry_bytes = len(key.encode("utf-8")) + len(value.encode("utf-8"))
            if other_bytes + entry_bytes > max_total_bytes:
                raise ValueError(
                    f"notepad full: job '{job_id}' would exceed "
                    f"{max_total_bytes} bytes total; delete unused keys first"
                )
            conn.execute(
                """INSERT INTO cron_notepad (job_id, key, value, updated_at)
                   VALUES (?, ?, ?, ?)
                   ON CONFLICT(job_id, key)
                   DO UPDATE SET value=excluded.value, updated_at=excluded.updated_at""",
                (job_id, key, value, now),
            )
        return {"job_id": job_id, "key": key, "value": value, "updated_at": now}

    def get(self, job_id: str, key: str) -> Optional[str]:
        with self._transaction() as conn:
            row = conn.execute(
                "SELECT value FROM cron_notepad WHERE job_id=? AND key=?",
                (str(job_id), str(key)),
            ).fetchone()
        return None if row is None else row["value"]

    def delete(self, job_id: str, key: str) -> bool:
        with self._transaction() as conn:
            cur = conn.execute(
                "DELETE FROM cron_notepad WHERE job_id=? AND key=?",
                (str(job_id), str(key)),
            )
        return cur.rowcount > 0

    def list(self, job_id: str) -> list[dict[str, Any]]:
        """All entries for one job, sorted by key."""
        with self._transaction() as conn:
            rows = conn.execute(
                "SELECT job_id, key, value, updated_at FROM cron_notepad "
                "WHERE job_id=? ORDER BY key",
                (str(job_id),),
            ).fetchall()
        return [dict(row) for row in rows]

    def clear(self, job_id: str) -> int:
        """Delete every key for one job (called from ``cron.jobs.remove_job``). Returns row count;
        no-ops without creating the DB when no notepad file exists yet."""
        with storage_errors():
            if not self.path.exists():
                return 0
        with self._transaction() as conn:
            cur = conn.execute(
                "DELETE FROM cron_notepad WHERE job_id=?", (str(job_id),)
            )
        return cur.rowcount
