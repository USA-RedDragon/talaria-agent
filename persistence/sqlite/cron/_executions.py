"""SQLite cron execution ledger and owner-fenced state transitions."""

from __future__ import annotations

import sqlite3
import threading
from collections.abc import Callable
from contextlib import closing
from typing import Any, Optional

from persistence.cron import ProcessOwner, Record

from ._storage import CronSQLiteTable, ensure_cron_dir, storage_errors

_STATUS_CHECK = "('claimed','running','completed','failed','unknown','cancelled','missed')"

_MIGRATED_COLUMNS = {"handoff_pending", "handoff_started_at", "delivery_outcome", "scheduled_instant", "progress_at"}
_EXECUTION_INDEXES = {"idx_executions_job_claimed", "idx_executions_status_claimed", "idx_executions_occurrence"}


def _ensure_schema(conn: sqlite3.Connection) -> None:
    schema = dict(conn.execute("SELECT name, sql FROM sqlite_master WHERE tbl_name='executions'"))
    if ("'missed'" in (schema.get("executions") or "") and _EXECUTION_INDEXES <= schema.keys()
            and _MIGRATED_COLUMNS <= {row[1] for row in conn.execute("PRAGMA table_info(executions)")}):
        return
    _initialize_schema(conn)


def _initialize_schema(conn: sqlite3.Connection) -> None:
    from hermes_cli.sqlite_util import add_column_if_missing

    conn.execute(
        f"""CREATE TABLE IF NOT EXISTS executions (
             id TEXT PRIMARY KEY,
             job_id TEXT NOT NULL,
             source TEXT NOT NULL,
             process_id TEXT NOT NULL,
             pid INTEGER NOT NULL,
             process_started_at INTEGER,
             status TEXT NOT NULL CHECK(status IN
               {_STATUS_CHECK}),
             handoff_pending INTEGER NOT NULL DEFAULT 0,
             handoff_started_at REAL,
             claimed_at TEXT NOT NULL,
             started_at TEXT,
             finished_at TEXT,
             error TEXT
           )"""
    )
    _widen_status_check(conn)
    add_column_if_missing(
        conn, "executions", "handoff_pending",
        "handoff_pending INTEGER NOT NULL DEFAULT 0",
    )
    add_column_if_missing(
        conn, "executions", "handoff_started_at", "handoff_started_at REAL"
    )
    conn.execute(
        "CREATE INDEX IF NOT EXISTS idx_executions_job_claimed "
        "ON executions(job_id, claimed_at DESC, id DESC)"
    )
    conn.execute(
        "CREATE INDEX IF NOT EXISTS idx_executions_status_claimed "
        "ON executions(status, claimed_at DESC, id DESC)"
    )
    add_column_if_missing(conn, "executions", "delivery_outcome", "delivery_outcome TEXT")
    add_column_if_missing(conn, "executions", "scheduled_instant", "scheduled_instant TEXT")
    add_column_if_missing(conn, "executions", "progress_at", "progress_at TEXT")
    conn.execute(
        "CREATE INDEX IF NOT EXISTS idx_executions_occurrence "
        "ON executions(job_id, scheduled_instant) WHERE status='completed'"
    )


def _widen_status_check(conn: sqlite3.Connection) -> None:
    """Rebuild a ledger created before ``cancelled``/``missed`` existed: SQLite cannot alter a
    CHECK constraint in place. Copies every column the old table has; runs once per file, and
    re-reads the schema under the write lock so two processes opening it together rebuild once."""
    def current_sql() -> Optional[str]:
        row = conn.execute(
            "SELECT sql FROM sqlite_master WHERE type='table' AND name='executions'").fetchone()
        return row[0] if row is not None else None

    if "'missed'" in (current_sql() or "'missed'"):
        return
    conn.commit()
    conn.execute("BEGIN IMMEDIATE")
    try:
        old_sql = current_sql() or "'missed'"
        if "'missed'" not in old_sql:
            columns = ", ".join(r[1] for r in conn.execute("PRAGMA table_info(executions)"))
            conn.execute("ALTER TABLE executions RENAME TO executions_pre_widen")
            conn.execute(old_sql.replace("'unknown')", "'unknown','cancelled','missed')", 1))
            conn.execute(
                f"INSERT INTO executions ({columns}) SELECT {columns} FROM executions_pre_widen")
            conn.execute("DROP TABLE executions_pre_widen")
        conn.commit()
    except BaseException:
        conn.rollback()
        raise


def _fetch(conn: sqlite3.Connection, execution_id: str) -> Optional[dict[str, Any]]:
    row = conn.execute("SELECT * FROM executions WHERE id=?", (execution_id,)).fetchone()
    return dict(row) if row is not None else None


def _prune_unlocked(conn: sqlite3.Connection, keep: int) -> None:
    conn.execute(
        """DELETE FROM executions WHERE id IN (
             SELECT id FROM executions
             WHERE status IN ('completed','failed','unknown','cancelled','missed')
             ORDER BY julianday(finished_at) DESC, finished_at DESC,
                      julianday(claimed_at) DESC, claimed_at DESC, id DESC LIMIT -1 OFFSET ?
           )""",
        (max(0, int(keep)),),
    )


def _recoverable_row(conn: sqlite3.Connection, execution_id: str, job_id: str) -> sqlite3.Row | None:
    return conn.execute(
        """SELECT status, process_id, pid, process_started_at FROM executions
           WHERE id=? AND job_id=? AND status IN ('claimed','running','unknown')""",
        (str(execution_id), str(job_id))).fetchone()


class SQLiteCronExecutions(CronSQLiteTable):
    _lock = threading.RLock()

    def _connect(self) -> sqlite3.Connection:
        from hermes_cli.sqlite_util import open_db

        ensure_cron_dir(self.path.parent)
        return open_db(self.path, db_label="cron/executions.db", synchronous_full=True, initialize=_ensure_schema)

    def inspect_active_owners(self) -> list[Record]:
        with storage_errors():
            try:
                self.path.stat()
            except FileNotFoundError:
                return []
            uri = self.path.resolve().as_uri() + "?mode=ro"
            with closing(sqlite3.connect(uri, uri=True, timeout=0.25)) as conn:
                conn.row_factory = sqlite3.Row
                rows = conn.execute("SELECT * FROM executions WHERE status IN ('claimed','running')").fetchall()
                return [dict(row) for row in rows]

    def completed_occurrences(self, job_id: str, instant: str) -> list[Record]:
        with self._transaction() as conn:
            rows = conn.execute(
                "SELECT id, finished_at, claimed_at FROM executions "
                "WHERE job_id=? AND scheduled_instant=? AND status='completed'", (job_id, instant),
            ).fetchall()
        return [dict(row) for row in rows]

    def touch_progress(self, execution_id: str, now: str, owner: ProcessOwner) -> bool:
        with self._transaction() as conn:
            cur = conn.execute(
                """UPDATE executions SET progress_at=?
                   WHERE id=? AND status IN ('claimed','running') AND process_id=? AND pid=?""",
                (now, execution_id, owner.process_id, owner.pid),
            )
            return cur.rowcount == 1

    def create(self, execution_id: str, job_id: str, source: str, now: str,
               owner: ProcessOwner, instant: str | None) -> Record:
        with self._transaction() as conn:
            conn.execute(
                """INSERT INTO executions
                   (id, job_id, source, process_id, pid, process_started_at,
                    status, claimed_at, scheduled_instant)
                   VALUES (?, ?, ?, ?, ?, ?, 'claimed', ?, ?)""",
                (execution_id, job_id, source, *owner, now, instant),
            )
            return _fetch(conn, execution_id)  # type: ignore[return-value]

    def bind_occurrence(self, execution_id: str, instant: str | None, owner: ProcessOwner) -> bool:
        with self._transaction() as conn:
            cur = conn.execute(
                "UPDATE executions SET scheduled_instant=? WHERE id=? AND status='claimed' "
                "AND handoff_pending=0 AND process_id=? AND pid=?",
                (instant, execution_id, owner.process_id, owner.pid),
            )
            return cur.rowcount == 1

    def mark_handoff_pending(self, execution_id: str, now: Callable[[], float], owner: ProcessOwner) -> Record | None:
        with self._transaction() as conn:
            cur = conn.execute(
                """UPDATE executions
                   SET handoff_pending=1, handoff_started_at=?
                   WHERE id=? AND status='claimed'
                     AND process_id=? AND pid=?""",
                (now(), execution_id, owner.process_id, owner.pid),
            )
            if cur.rowcount != 1:
                return None
            return _fetch(conn, execution_id)

    def adopt(self, execution_id: str, now: str, owner: ProcessOwner) -> Record | None:
        with self._transaction() as conn:
            cur = conn.execute(
                """UPDATE executions
                   SET process_id=?, pid=?, process_started_at=?,
                       status='running', started_at=?, handoff_pending=0,
                       handoff_started_at=NULL
                   WHERE id=? AND status='claimed' AND handoff_pending=1""",
                (*owner, now, execution_id),
            )
            if cur.rowcount != 1:
                return None
            return _fetch(conn, execution_id)

    def mark_running(self, execution_id: str, now: str, owner: ProcessOwner) -> Record | None:
        with self._transaction() as conn:
            cur = conn.execute(
                """UPDATE executions
                   SET status='running', started_at=?, handoff_pending=0,
                       handoff_started_at=NULL
                   WHERE id=? AND status='claimed' AND handoff_pending=0
                     AND process_id=? AND pid=?""",
                (now, execution_id, owner.process_id, owner.pid),
            )
            if cur.rowcount != 1:
                return None
            return _fetch(conn, execution_id)

    def finish(self, execution_id: str, *, status: str, now: str, detail: str | None,
               delivery_outcome: str | None, owner: ProcessOwner, keep: int) -> Record | None:
        with self._transaction() as conn:
            cur = conn.execute(
                """UPDATE executions
                   SET status=?, finished_at=?, error=?, handoff_pending=0,
                       handoff_started_at=NULL, delivery_outcome=?
                   WHERE id=? AND status IN ('claimed','running')
                     AND process_id=? AND pid=?""",
                (status, now, detail, delivery_outcome, execution_id, owner.process_id, owner.pid),
            )
            if cur.rowcount != 1:
                return None
            _prune_unlocked(conn, keep)
            return _fetch(conn, execution_id)

    def record_missed(self, execution_id: str, job_id: str, now: str, owner: ProcessOwner,
                      detail: str, instant: str | None, keep: int) -> Record | None:
        with self._transaction() as conn:
            conn.execute(
                """INSERT INTO executions
                   (id, job_id, source, process_id, pid, process_started_at,
                    status, claimed_at, finished_at, error, scheduled_instant)
                   VALUES (?, ?, 'scheduler', ?, ?, ?, 'missed', ?, ?, ?, ?)""",
                (execution_id, job_id, *owner, now, now, detail, instant),
            )
            _prune_unlocked(conn, keep)
            return _fetch(conn, execution_id)

    def recover_receipt(self, execution_id: str, job_id: str, *, status: str, now: str, detail: str | None,
                        delivery_outcome: str | None, owner_live: Callable[[Record], bool],
                        keep: int) -> Record | None:
        with self._transaction() as conn:
            row = _recoverable_row(conn, execution_id, job_id)
            if row is None or owner_live(dict(row)):
                return None
            conn.execute(
                """UPDATE executions SET status=?, finished_at=?, error=?, handoff_pending=0,
                   handoff_started_at=NULL, delivery_outcome=? WHERE id=?""",
                (status, now, detail, delivery_outcome, execution_id))
            _prune_unlocked(conn, keep)
            return _fetch(conn, execution_id)

    def recoverable_owner(self, execution_id: str, job_id: str) -> Record | None:
        with self._transaction() as conn:
            row = _recoverable_row(conn, execution_id, job_id)
        return dict(row) if row is not None else None

    def settle_delivery(self, execution_id: str, outcome: str) -> bool:
        with self._transaction() as conn:
            cur = conn.execute(
                """UPDATE executions SET delivery_outcome=?
                   WHERE id=? AND delivery_outcome='queued'
                     AND status IN ('completed','failed','unknown')""",
                (outcome, execution_id),
            )
        return cur.rowcount == 1

    def recover_interrupted(self, now: str, recovery_reason: Callable[[Record], str | None],
                            keep: int) -> list[Record]:
        recovered: list[Record] = []
        with self._transaction() as conn:
            rows = conn.execute(
                """SELECT id, status, process_id, pid, process_started_at,
                          handoff_pending, handoff_started_at, claimed_at, progress_at
                   FROM executions
                   WHERE status IN ('claimed','running')"""
            ).fetchall()
            for row in rows:
                reason = recovery_reason(dict(row))
                if reason is None:
                    continue
                # The SELECT ran outside a write transaction and the liveness probe takes time: the
                # owner may have stamped progress since, so act only on the snapshot that was judged.
                cur = conn.execute(
                    """UPDATE executions
                       SET status='unknown', finished_at=?, error=?,
                           handoff_pending=0, handoff_started_at=NULL
                       WHERE id=? AND status=? AND process_id=? AND pid=?
                         AND handoff_pending=?
                         AND handoff_started_at IS ?
                         AND claimed_at=? AND progress_at IS ?""",
                    (now, reason, row["id"], row["status"], row["process_id"], row["pid"],
                     row["handoff_pending"], row["handoff_started_at"],
                     row["claimed_at"], row["progress_at"]),
                )
                if cur.rowcount:
                    record = _fetch(conn, row["id"])
                    if record is not None:
                        recovered.append(record)
            if recovered:
                _prune_unlocked(conn, keep)
        return recovered

    def terminalize_dead_owner(self, execution_id: str, now: str, reason: str,
                               can_terminalize: Callable[[Record], bool], keep: int) -> Record | None:
        with self._transaction() as conn:
            row = conn.execute(
                """SELECT id, status, process_id, pid, process_started_at,
                          handoff_pending, handoff_started_at
                   FROM executions WHERE id=? AND status IN ('claimed','running')""",
                (execution_id,),
            ).fetchone()
            if row is None or not can_terminalize(dict(row)):
                return None
            cur = conn.execute(
                """UPDATE executions
                   SET status='unknown', finished_at=?, error=?,
                       handoff_pending=0, handoff_started_at=NULL
                   WHERE id=? AND status=? AND process_id=? AND pid=?""",
                (now, reason, row["id"], row["status"], row["process_id"], row["pid"]),
            )
            if cur.rowcount != 1:
                return None
            record = _fetch(conn, execution_id)
            _prune_unlocked(conn, keep)
        return record

    def give_up(self, execution_id: str, now: str, reason: str, owner: ProcessOwner, keep: int) -> Record | None:
        with self._transaction() as conn:
            cur = conn.execute(
                """UPDATE executions SET status='unknown', finished_at=?, error=?,
                       handoff_pending=0, handoff_started_at=NULL
                   WHERE id=? AND status IN ('claimed','running') AND process_id=? AND pid=?""",
                (now, reason, str(execution_id), owner.process_id, owner.pid))
            if cur.rowcount != 1:
                return None
            record = _fetch(conn, str(execution_id))
            _prune_unlocked(conn, keep)
        return record

    def list(self, *, job_id: str | None = None, limit: int = 50,
             before_claimed_at: str | None = None) -> list[Record]:
        clauses: list[str] = []
        params: list[Any] = []
        if job_id is not None:
            clauses.append("job_id=?")
            params.append(str(job_id))
        if before_claimed_at is not None:
            # Same (instant, text) key as the ORDER BY, so a page never skips or repeats a row.
            clauses.append("(julianday(claimed_at), claimed_at) < (julianday(?), ?)")
            params.extend([str(before_claimed_at)] * 2)
        where = " WHERE " + " AND ".join(clauses) if clauses else ""
        params.append(max(1, min(int(limit), 500)))
        # Stamps carry the local offset, which changes at DST and on a timezone change, so text order
        # is not time order. julianday() compares instants (ms); the text breaks same-ms ties.
        with self._transaction() as conn:
            rows = conn.execute(
                "SELECT * FROM executions" + where
                + " ORDER BY julianday(claimed_at) DESC, claimed_at DESC, id DESC LIMIT ?",
                params,
            ).fetchall()
        return [dict(row) for row in rows]

    def get(self, execution_id: str) -> Record | None:
        with self._transaction() as conn:
            row = conn.execute(
                "SELECT * FROM executions WHERE id=?",
                (str(execution_id),),
            ).fetchone()
        return dict(row) if row is not None else None

    def latest_attempt(self, job_id: str) -> Record | None:
        # A ``missed`` row is the due scan's note about skipped slots, not an attempt: one booked while
        # a long run is still live (machine slept through its next slots) must not hide that run.
        with self._transaction() as conn:
            row = conn.execute(
                """SELECT * FROM executions WHERE job_id=? AND status != 'missed'
                   ORDER BY julianday(claimed_at) DESC, claimed_at DESC, id DESC LIMIT 1""",
                (job_id,),
            ).fetchone()
        return dict(row) if row is not None else None

    def active(self, job_ids: list[str]) -> list[Record]:
        clean = [str(job_id) for job_id in dict.fromkeys(job_ids) if job_id]
        if not clean:
            return []
        placeholders = ",".join("?" for _ in clean)
        with self._transaction() as conn:
            rows = conn.execute(
                f"""SELECT * FROM executions WHERE job_id IN ({placeholders}) AND status IN ('claimed', 'running')
                   ORDER BY julianday(claimed_at) DESC, claimed_at DESC, id DESC""",
                clean,
            ).fetchall()
        return [dict(row) for row in rows]

    def latest(self, job_ids: list[str]) -> dict[str, Record]:
        clean = [str(job_id) for job_id in dict.fromkeys(job_ids) if job_id]
        if not clean:
            return {}
        placeholders = ",".join("?" for _ in clean)
        # One windowed sort: a per-row correlated ORDER BY julianday() cannot use the index and
        # grows quadratically with history (~90 ms at 1000 rows).
        with self._transaction() as conn:
            rows = conn.execute(
                f"""SELECT e.* FROM executions e WHERE e.id IN (
                      SELECT id FROM (
                        SELECT id, ROW_NUMBER() OVER (
                                 PARTITION BY job_id
                                 ORDER BY julianday(claimed_at) DESC, claimed_at DESC, id DESC
                               ) AS rn
                        FROM executions WHERE job_id IN ({placeholders}))
                      WHERE rn=1)""",
                clean,
            ).fetchall()
        return {row["job_id"]: dict(row) for row in rows}
