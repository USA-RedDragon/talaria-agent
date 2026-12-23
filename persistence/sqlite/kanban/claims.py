"""Durable dispatch claims, managed worker identity and run-scoped results."""

from __future__ import annotations

import json
import sqlite3
from typing import Any

from persistence.kanban.types import Task

from . import kanban_db as kb


def _attempt_event(conn: sqlite3.Connection, task_id: str, run_id: int, kind: str):
    return conn.execute(
        "SELECT payload, created_at FROM task_events WHERE task_id=? AND run_id=? AND kind=? ORDER BY id DESC LIMIT 1",
        (task_id, run_id, kind),
    ).fetchone()


def claimed_task(conn: sqlite3.Connection, task_id: str, run_id: int, claim_lock: str) -> Task | None:
    task = kb.get_task(conn, task_id)
    run = conn.execute("SELECT status, task_id, claim_lock FROM task_runs WHERE id=?", (run_id,)).fetchone()
    if (
        task is None
        or run is None
        or task.status != "running"
        or run["status"] != "running"
        or task.current_run_id != run_id
        or run["task_id"] != task.id
        or task.claim_lock != claim_lock
        or run["claim_lock"] != task.claim_lock
    ):
        return None
    return task


def owner_admission(conn: sqlite3.Connection, task_id: str, run_id: int) -> dict[str, Any] | None:
    row = _attempt_event(conn, task_id, run_id, "owner_admitted")
    return json.loads(row["payload"]) if row else None


def review_attempt(conn: sqlite3.Connection, task_id: str, run_id: int) -> bool:
    return kb._retry_status_for_run(conn, task_id, run_id) == "review"


def _current_claim(conn: sqlite3.Connection, task_id: str, run_id: int, claim_lock: str) -> bool:
    task = kb.get_task(conn, task_id)
    return bool(
        task and task.status == "running" and task.current_run_id == run_id and task.claim_lock == claim_lock
    )


def admit_claim(
    conn: sqlite3.Connection,
    task_id: str,
    run_id: int,
    claim_lock: str,
    *,
    owner_db: str,
    session_id: str,
    request_id: str,
    pid: int,
) -> bool:
    with kb.write_txn(conn):
        marker = owner_admission(conn, task_id, run_id)
        if marker is not None:
            return marker["session_id"] == session_id
        if not _current_claim(conn, task_id, run_id, claim_lock):
            return False
        import psutil
        from hermes_cli.process_identity import worker_birth

        kb._append_event(
            conn,
            task_id,
            "owner_admitted",
            {
                "db": owner_db,
                "session_id": session_id,
                "request_id": request_id,
                "pid": pid,
                "birth": worker_birth(psutil.Process(pid)),
            },
            run_id=run_id,
        )
        return True


def bind_worker(
    conn: sqlite3.Connection, task_id: str, run_id: int, claim_lock: str, *, pid: int, fingerprint: str | int
) -> tuple[bool, int | None]:
    with kb.write_txn(conn):
        if not _current_claim(conn, task_id, run_id, claim_lock):
            return False, None
        kb._append_event(
            conn,
            task_id,
            "worker_bound",
            {"pid": pid, "claim_lock": claim_lock, "started_at": fingerprint},
            run_id=run_id,
        )
        claimed = _attempt_event(conn, task_id, run_id, "claimed")
    expires = json.loads(claimed["payload"]).get("expires") if claimed else None
    ttl = (
        max(1, expires - int(claimed["created_at"])) if isinstance(expires, int) and claimed["created_at"] else None
    )
    return True, ttl


def submitter_identity(conn: sqlite3.Connection, run_id: int) -> tuple[int | None, str | int | None] | None:
    row = conn.execute("SELECT worker_pid, worker_started_at FROM task_runs WHERE id=?", (run_id,)).fetchone()
    return (row[0], row[1]) if row else None


def worker_matches(conn: sqlite3.Connection, task_id: str, run_id: int, claim_lock: str, pid: int) -> bool:
    row = _attempt_event(conn, task_id, run_id, "worker_bound")
    bound = json.loads(row["payload"]) if row else {}
    return (bound.get("pid"), bound.get("claim_lock")) == (pid, claim_lock)


def record_worker_result(
    conn: sqlite3.Connection,
    task_id: str,
    run_id: int,
    claim_lock: str,
    *,
    pid: int,
    exit_code: int,
    last_output: str,
) -> None:
    with kb.write_txn(conn):
        if worker_matches(conn, task_id, run_id, claim_lock, pid):
            kb._append_event(
                conn,
                task_id,
                "worker_result",
                {"pid": pid, "claim_lock": claim_lock, "exit_code": exit_code, "last_output": last_output},
                run_id=run_id,
            )


def record_worker_loss(
    conn: sqlite3.Connection,
    task_id: str,
    run_id: int,
    claim_lock: str,
    *,
    reason: str,
    pid: int | None,
    bound: bool,
) -> None:
    with kb.write_txn(conn):
        row = conn.execute("SELECT status, current_run_id FROM tasks WHERE id=?", (task_id,)).fetchone()
        if row is not None and row[0] == "running" and row[1] == run_id:
            kb._append_event(
                conn,
                task_id,
                "worker_lost",
                {"reason": reason[:200], "claim_lock": claim_lock, "run_id": run_id, "pid": pid, "bound": bound},
                run_id=run_id,
            )


def worker_result(conn: sqlite3.Connection, task_id: str, run_id: int, claim_lock: str) -> dict[str, Any]:
    row = _attempt_event(conn, task_id, run_id, "worker_result")
    result = json.loads(row["payload"]) if row else {}
    return result if result.get("claim_lock") == claim_lock else {}


def claim_is_live(
    conn: sqlite3.Connection, task_id: str, run_id: str, claim_lock: str, *, now: int, expected_pid: int | None
) -> bool:
    task = conn.execute(
        "SELECT status, worker_pid, current_run_id, claim_lock, claim_expires FROM tasks WHERE id=?", (task_id,)
    ).fetchone()
    if (
        task is None
        or task["status"] != "running"
        or task["current_run_id"] is None
        or str(task["current_run_id"]) != run_id
        or task["claim_lock"] != claim_lock
    ):
        return False
    if expected_pid is not None and task["worker_pid"] is not None and int(task["worker_pid"]) != expected_pid:
        return False
    if task["claim_expires"] is None or int(task["claim_expires"]) < now:
        return False
    run = conn.execute(
        "SELECT ended_at, worker_pid, claim_expires FROM task_runs WHERE id=?", (int(task["current_run_id"]),)
    ).fetchone()
    if run is None or run["ended_at"] is not None:
        return False
    if expected_pid is not None and run["worker_pid"] is not None and int(run["worker_pid"]) != expected_pid:
        return False
    return run["claim_expires"] is not None and int(run["claim_expires"]) >= now
