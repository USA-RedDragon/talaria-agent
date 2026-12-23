"""SQLite cron delivery outbox, retention, and wakeup stamp."""

import json
import sqlite3
import threading
from collections.abc import Callable
from typing import Optional

from persistence.cron import ProcessOwner, Record

from ._storage import CronSQLiteTable, storage_errors


def _prune_terminal_unlocked(conn: sqlite3.Connection, keep: int) -> None:
    """Redact terminal payloads and retain only bounded outcome metadata."""
    conn.execute(
        """UPDATE deliveries SET job_json='{}', content=''
           WHERE status IN ('delivered','failed','unknown','suppressed')
             AND (job_json != '{}' OR content != '')"""
    )
    terminal_count = int(
        conn.execute(
            "SELECT COUNT(*) FROM deliveries "
            "WHERE status IN ('delivered','failed','unknown','suppressed')"
        ).fetchone()[0]
    )
    excess = terminal_count - max(0, int(keep))
    if excess > 0:
        conn.execute(
            """INSERT OR IGNORE INTO delivery_tombstones
               (execution_id, terminal_status, finished_at)
               SELECT execution_id, status, finished_at FROM deliveries
               WHERE status IN ('delivered','failed','unknown','suppressed')
               ORDER BY julianday(finished_at), finished_at,
                        julianday(created_at), created_at, execution_id
               LIMIT ?""",
            (excess,),
        )
        conn.execute(
            """DELETE FROM deliveries WHERE execution_id IN (
                 SELECT execution_id FROM deliveries
                 WHERE status IN ('delivered','failed','unknown','suppressed')
                 ORDER BY julianday(finished_at), finished_at,
                          julianday(created_at), created_at, execution_id
                 LIMIT ?
               )""",
            (excess,),
        )


def _initialize_schema(conn: sqlite3.Connection) -> None:
    from hermes_cli.sqlite_util import add_column_if_missing

    # SQLite cannot widen a CHECK in place. Preserve all old rows atomically,
    # including claimed sends, while admitting a distinct never-sent disposition.
    for table in ("deliveries", "delivery_tombstones"):
        row = conn.execute("SELECT sql FROM sqlite_master WHERE type='table' AND name=?", (table,)).fetchone()
        if row and "'suppressed'" not in row[0]:
            conn.execute("SAVEPOINT notification_disposition")
            try:
                conn.execute(f"ALTER TABLE {table} RENAME TO {table}_old")
                conn.execute(row[0].replace("'unknown'", "'unknown','suppressed'"))
                conn.execute(f"INSERT INTO {table} SELECT * FROM {table}_old")
                conn.execute(f"DROP TABLE {table}_old")
                conn.execute("RELEASE notification_disposition")
            except BaseException:
                conn.execute("ROLLBACK TO notification_disposition")
                conn.execute("RELEASE notification_disposition")
                raise

    conn.execute(
        """CREATE TABLE IF NOT EXISTS deliveries (
             execution_id TEXT PRIMARY KEY,
             job_json TEXT NOT NULL,
             content TEXT NOT NULL,
             for_failure INTEGER NOT NULL DEFAULT 0,
             status TEXT NOT NULL CHECK(status IN
               ('pending','delivering','delivered','failed','unknown','suppressed')),
             owner_process_id TEXT,
             owner_pid INTEGER,
             owner_started_at INTEGER,
             created_at TEXT NOT NULL,
             finished_at TEXT,
             error TEXT
           )"""
    )
    conn.execute(
        """CREATE TABLE IF NOT EXISTS delivery_tombstones (
             execution_id TEXT PRIMARY KEY,
             terminal_status TEXT NOT NULL CHECK(terminal_status IN
               ('delivered','failed','unknown','suppressed')),
             finished_at TEXT
           )"""
    )
    add_column_if_missing(
        conn, "deliveries", "for_failure",
        "for_failure INTEGER NOT NULL DEFAULT 0",
    )


class SQLiteCronDelivery(CronSQLiteTable):
    _lock = threading.RLock()

    def _connect(self) -> sqlite3.Connection:
        from hermes_cli.sqlite_util import open_db

        conn = open_db(self.path, db_label="cron/deliveries.db", synchronous_full=True, initialize=_initialize_schema)
        try:
            self.path.chmod(0o600)
        except OSError:
            pass
        return conn

    def exists(self) -> bool:
        with storage_errors():
            return self.path.exists()

    def change_stamp(self) -> tuple[tuple[str, int, int], ...] | None:
        stamps = []
        for candidate in (self.path, self.path.with_name(self.path.name + "-wal")):
            try:
                info = candidate.stat()
            except OSError:
                continue
            stamps.append((str(candidate), info.st_mtime_ns, info.st_size))
        return tuple(stamps) if stamps else None

    def enqueue(self, execution_id: str, job: Record, content: str, for_failure: bool,
                now: Callable[[], str]) -> Record:
        with self._transaction() as conn:
            # Serialize the tombstone check and insert with retention in other
            # processes, which can move a terminal delivery into the tombstone table.
            conn.execute("BEGIN IMMEDIATE")
            tombstone = conn.execute(
                "SELECT terminal_status, finished_at FROM delivery_tombstones "
                "WHERE execution_id=?",
                (str(execution_id),),
            ).fetchone()
            if tombstone is not None:
                return {
                    "execution_id": str(execution_id),
                    "status": tombstone["terminal_status"],
                    "finished_at": tombstone["finished_at"],
                }
            conn.execute(
                """INSERT OR IGNORE INTO deliveries
                   (execution_id, job_json, content, for_failure, status, created_at)
                   VALUES (?, ?, ?, ?, 'pending', ?)""",
                (
                    str(execution_id),
                    json.dumps(job, ensure_ascii=False, sort_keys=True),
                    str(content),
                    int(bool(for_failure)),
                    now(),
                ),
            )
            row = conn.execute(
                "SELECT * FROM deliveries WHERE execution_id=?", (str(execution_id),)
            ).fetchone()
        return dict(row)

    def get_status(self, execution_id: str) -> Optional[Record]:
        with self._transaction() as conn:
            row = conn.execute(
                "SELECT * FROM deliveries WHERE execution_id=?", (str(execution_id),)
            ).fetchone()
            if row is not None:
                return dict(row)
            tombstone = conn.execute(
                "SELECT execution_id, terminal_status, finished_at "
                "FROM delivery_tombstones WHERE execution_id=?",
                (str(execution_id),),
            ).fetchone()
        if tombstone is None:
            return None
        return {
            "execution_id": tombstone["execution_id"],
            "status": tombstone["terminal_status"],
            "finished_at": tombstone["finished_at"],
            "error": None,
        }

    def claim_next(self, owner: ProcessOwner) -> Optional[Record]:
        with self._transaction() as conn:
            # created_at carries a DST-varying offset: order by instant, not text.
            row = conn.execute(
                "SELECT execution_id FROM deliveries WHERE status='pending' "
                "ORDER BY julianday(created_at), created_at, execution_id LIMIT 1"
            ).fetchone()
            if row is None:
                return None
            cur = conn.execute(
                """UPDATE deliveries SET status='delivering', owner_process_id=?,
                   owner_pid=?, owner_started_at=?
                   WHERE execution_id=? AND status='pending'""",
                (*owner, row["execution_id"]),
            )
            if cur.rowcount != 1:
                return None
            claimed = conn.execute(
                "SELECT * FROM deliveries WHERE execution_id=?", (row["execution_id"],)
            ).fetchone()
        result = dict(claimed)
        result["job"] = json.loads(result.pop("job_json"))
        return result

    def finish(self, execution_id: str, status: str, now: Callable[[], str], error: str | None,
               owner: ProcessOwner, keep: int) -> bool:
        with self._transaction() as conn:
            cur = conn.execute(
                """UPDATE deliveries SET status=?, finished_at=?, error=?
                   WHERE execution_id=? AND status='delivering'
                     AND owner_process_id=? AND owner_pid=?""",
                (
                    status,
                    now(),
                    error,
                    execution_id,
                    owner.process_id,
                    owner.pid,
                ),
            )
            _prune_terminal_unlocked(conn, keep)
        return cur.rowcount == 1

    def recover_abandoned(self, recovery_reason: Callable[[Record], str | None],
                          now: Callable[[], str], keep: int) -> list[tuple[str | None, str]]:
        fenced: list[tuple[str | None, str]] = []
        with self._transaction() as conn:
            rows = conn.execute(
                "SELECT execution_id, job_json, owner_process_id, owner_pid, owner_started_at "
                "FROM deliveries WHERE status='delivering'"
            ).fetchall()
            for row in rows:
                error = recovery_reason(dict(row))
                if error is None:
                    continue
                cur = conn.execute(
                    """UPDATE deliveries SET status='unknown', finished_at=?, error=?
                       WHERE execution_id=? AND status='delivering'""",
                    (
                        now(),
                        error,
                        row["execution_id"],
                    ),
                )
                if cur.rowcount:
                    # Read the job id now: pruning below redacts a terminal row's job_json.
                    fenced.append((json.loads(row["job_json"] or "{}").get("id"), row["execution_id"]))
            _prune_terminal_unlocked(conn, keep)
        return fenced

    def fence_wait_timeout(self, execution_id: str, now: str, error: str, keep: int) -> Optional[Record]:
        with self._transaction() as conn:
            row = conn.execute(
                "SELECT status FROM deliveries WHERE execution_id=?",
                (str(execution_id),),
            ).fetchone()
            if row is not None and row["status"] == "pending":
                return dict(row)
            conn.execute(
                """UPDATE deliveries SET status='unknown', finished_at=?, error=?
                   WHERE execution_id=? AND status='delivering'""",
                (now, error, str(execution_id)),
            )
            row = conn.execute(
                "SELECT status, error FROM deliveries WHERE execution_id=?",
                (str(execution_id),),
            ).fetchone()
            _prune_terminal_unlocked(conn, keep)
        return dict(row) if row is not None else None
