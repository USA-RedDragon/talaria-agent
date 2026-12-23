"""SQLite persistence for cron failure incidents."""

import sqlite3
import threading
from typing import Any, Optional

from ._storage import CronSQLiteTable, ensure_cron_dir


def _initialize_schema(conn: sqlite3.Connection) -> None:
    from hermes_cli.sqlite_util import add_column_if_missing

    conn.execute(
        """CREATE TABLE IF NOT EXISTS cron_incidents (
             id            TEXT PRIMARY KEY,
             job_id        TEXT NOT NULL,
             error_sig     TEXT NOT NULL,
             state         TEXT NOT NULL,
             failure_type  TEXT NOT NULL DEFAULT 'unknown',
             first_seen_at TEXT NOT NULL,
             last_seen_at  TEXT NOT NULL,
             acked_at      TEXT,
             alerted_at    TEXT,
             closed_at     TEXT,
             error         TEXT NOT NULL,
             output_file   TEXT
           )"""
    )
    # Ledgers created before the alert-once gate lack ``alerted_at``; add it in place.
    add_column_if_missing(conn, "cron_incidents", "alerted_at", "alerted_at TEXT")
    conn.execute(
        "CREATE INDEX IF NOT EXISTS idx_cron_incidents_job "
        "ON cron_incidents(job_id)"
    )
    conn.execute(
        "CREATE INDEX IF NOT EXISTS idx_cron_incidents_state "
        "ON cron_incidents(state)"
    )


def _state_filter(state: Optional[str]) -> tuple[str, tuple]:
    return ("", ()) if state is None else (" WHERE state=?", (state,))


class SQLiteCronIncidents(CronSQLiteTable):
    _lock = threading.RLock()

    def _connect(self) -> sqlite3.Connection:
        from hermes_cli.sqlite_util import open_db

        ensure_cron_dir(self.path.parent)
        return open_db(self.path, db_label="cron/executions.db", synchronous_full=True, initialize=_initialize_schema)

    def upsert(self, incident_id: str, job_id: str, signature: str, now: str, error: str,
               failure_type: str, output_file: str | None) -> tuple[str, bool]:
        with self._transaction() as conn:
            row = conn.execute(
                "SELECT id, state FROM cron_incidents WHERE id=?", (incident_id,)
            ).fetchone()
            if row is not None:
                reopen = row["state"] == "resolved"
                conn.execute(
                    """UPDATE cron_incidents
                       SET last_seen_at=?, error=?, output_file=?,
                           state=CASE WHEN state='resolved' THEN 'detected' ELSE state END,
                           alerted_at=CASE WHEN state='resolved' THEN NULL ELSE alerted_at END,
                           closed_at=CASE WHEN state='resolved' THEN NULL ELSE closed_at END
                       WHERE id=?""",
                    (now, error, output_file, incident_id),
                )
                return incident_id, reopen
            conn.execute(
                """INSERT INTO cron_incidents
                   (id, job_id, error_sig, state, failure_type,
                    first_seen_at, last_seen_at, error, output_file)
                   VALUES (?, ?, ?, 'detected', ?, ?, ?, ?, ?)""",
                (incident_id, job_id, signature, failure_type, now, now,
                 error, output_file),
            )
            return incident_id, True

    def set_state(self, incident_id: str, state: str, now: str) -> bool:
        with self._transaction() as conn:
            row = conn.execute(
                "SELECT state FROM cron_incidents WHERE id=?", (incident_id,)
            ).fetchone()
            if row is None or row["state"] == "closed":
                return False
            if state == "alerted":
                conn.execute(
                    "UPDATE cron_incidents SET state='alerted', alerted_at=? WHERE id=?",
                    (now, incident_id),
                )
                return True
            if row["state"] == state:
                return False
            if state == "closed":
                conn.execute(
                    """UPDATE cron_incidents
                       SET state='closed', closed_at=?, acked_at=?
                       WHERE id=? AND state != 'closed'""",
                    (now, now, incident_id),
                )
            else:
                conn.execute(
                    "UPDATE cron_incidents SET state=? WHERE id=?",
                    (state, incident_id),
                )
            return True

    def resolve_for_job(self, job_id: str, now: str) -> int:
        with self._transaction() as conn:
            cursor = conn.execute(
                """UPDATE cron_incidents SET state='resolved', closed_at=?
                   WHERE job_id=? AND state IN ('detected', 'alerted')""",
                (now, job_id),
            )
            return int(cursor.rowcount or 0)

    def list(self, state: Optional[str]) -> list[dict[str, Any]]:
        where, params = _state_filter(state)
        with self._transaction() as conn:
            # last_seen_at carries a DST-varying offset: order by instant, not text.
            rows = conn.execute(
                "SELECT * FROM cron_incidents" + where
                + " ORDER BY julianday(last_seen_at) DESC, last_seen_at DESC, id DESC",
                params,
            ).fetchall()
        return [dict(row) for row in rows]

    def get(self, incident_id: str) -> Optional[dict[str, Any]]:
        with self._transaction() as conn:
            row = conn.execute(
                "SELECT * FROM cron_incidents WHERE id=?", (incident_id,)
            ).fetchone()
        return dict(row) if row is not None else None

    def count(self, state: Optional[str]) -> int:
        where, params = _state_filter(state)
        with self._transaction() as conn:
            row = conn.execute("SELECT COUNT(*) AS n FROM cron_incidents" + where, params).fetchone()
        return int(row["n"]) if row is not None else 0
