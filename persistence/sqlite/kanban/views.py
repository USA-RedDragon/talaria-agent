"""Board projections for operators and event consumers."""

from __future__ import annotations

import json
import sqlite3
from typing import Any

from . import kanban_db as kb


def _marks(ids) -> str:
    return ",".join("?" for _ in ids)


def diagnostic_inputs(
    conn: sqlite3.Connection, task_ids: list[str] | None = None
) -> list[tuple[dict, list[dict], list[dict], dict | None]]:
    if task_ids is not None and not task_ids:
        return []
    if task_ids is None:
        tasks = conn.execute("SELECT * FROM tasks WHERE status != 'archived'").fetchall()
    else:
        tasks = conn.execute(f"SELECT * FROM tasks WHERE id IN ({_marks(task_ids)})", task_ids).fetchall()
    if not tasks:
        return []
    ids = [task["id"] for task in tasks]

    def grouped(table: str) -> dict[str, list[dict]]:
        groups: dict[str, list[dict]] = {}
        for row in conn.execute(f"SELECT * FROM {table} WHERE task_id IN ({_marks(ids)}) ORDER BY id", ids):
            groups.setdefault(row["task_id"], []).append(dict(row))
        return groups

    events = grouped("task_events")
    runs = grouped("task_runs")
    graph = kb.task_graph_contexts(conn, ids)
    return [
        (dict(task), events.get(task["id"], []), runs.get(task["id"], []), graph.get(task["id"])) for task in tasks
    ]


def task_labels(conn: sqlite3.Connection, task_ids: list[str]) -> dict[str, dict]:
    if not task_ids:
        return {}
    return {
        row["id"]: {k: row[k] for k in ("title", "status", "assignee")}
        for row in conn.execute(
            f"SELECT id, title, status, assignee FROM tasks WHERE id IN ({_marks(task_ids)})", task_ids
        )
    }


def board_rollups(
    conn: sqlite3.Connection,
) -> tuple[dict[str, dict[str, int]], dict[str, int], dict[str, dict[str, int]]]:
    links: dict[str, dict[str, int]] = {}
    for parent_id, child_id in conn.execute("SELECT parent_id, child_id FROM task_links"):
        links.setdefault(parent_id, {"parents": 0, "children": 0})["children"] += 1
        links.setdefault(child_id, {"parents": 0, "children": 0})["parents"] += 1
    comments = dict(conn.execute("SELECT task_id, COUNT(*) FROM task_comments GROUP BY task_id").fetchall())
    progress: dict[str, dict[str, int]] = {}
    for parent_id, status in conn.execute(
        "SELECT l.parent_id, t.status FROM task_links l JOIN tasks t ON t.id=l.child_id"
    ):
        parent = progress.setdefault(parent_id, {"done": 0, "total": 0})
        parent["total"] += 1
        parent["done"] += status == "done"
    return links, comments, progress


def tenants(conn: sqlite3.Connection) -> list[str]:
    return [
        r[0] for r in conn.execute("SELECT DISTINCT tenant FROM tasks WHERE tenant IS NOT NULL ORDER BY tenant")
    ]


def parents_blocking_ready(conn: sqlite3.Connection, task_id: str) -> list[dict]:
    return [
        dict(row)
        for row in conn.execute(
            "SELECT t.id, t.title, t.status FROM tasks t JOIN task_links l ON l.parent_id=t.id "
            "WHERE l.child_id=? AND t.status!='done'",
            (task_id,),
        )
    ]


def active_workers(conn: sqlite3.Connection) -> list[dict]:
    return [
        dict(row)
        for row in conn.execute(
            "SELECT r.id AS run_id, r.task_id, t.title AS task_title, t.status AS task_status, "
            "t.assignee AS task_assignee, r.profile, r.worker_pid, r.started_at, r.claim_lock, "
            "r.claim_expires, r.last_heartbeat_at, r.max_runtime_seconds "
            "FROM task_runs r JOIN tasks t ON t.id=r.task_id "
            "WHERE r.ended_at IS NULL AND r.worker_pid IS NOT NULL AND t.status='running' ORDER BY r.started_at ASC"
        )
    ]


def status_counts(conn: sqlite3.Connection) -> dict[str, int]:
    return {
        status: int(count) for status, count in conn.execute("SELECT status, COUNT(*) FROM tasks GROUP BY status")
    }


def event_cursor(conn: sqlite3.Connection) -> int:
    return int(conn.execute("SELECT COALESCE(MAX(id), 0) FROM task_events").fetchone()[0])


def _decode_event(row: sqlite3.Row) -> dict[str, Any]:
    event = dict(row)
    try:
        event["payload"] = json.loads(event["payload"]) if event["payload"] else None
    except (TypeError, ValueError):
        event["payload"] = None
    return event


def events_after(conn: sqlite3.Connection, cursor: int) -> tuple[int, list[dict]]:
    rows = conn.execute(
        "SELECT id, task_id, run_id, kind, payload, created_at "
        "FROM task_events WHERE id>? ORDER BY id ASC LIMIT 200",
        (cursor,),
    ).fetchall()
    return (rows[-1]["id"] if rows else cursor), [_decode_event(row) for row in rows]


def watch_events_after(conn: sqlite3.Connection, cursor: int) -> list[dict]:
    return [
        _decode_event(row)
        for row in conn.execute(
            "SELECT e.id, e.task_id, e.kind, e.payload, e.created_at, t.assignee, t.tenant "
            "FROM task_events e LEFT JOIN tasks t ON t.id=e.task_id WHERE e.id>? ORDER BY e.id ASC LIMIT 200",
            (cursor,),
        )
    ]


def archived_workspaces(conn: sqlite3.Connection) -> list[dict]:
    return [
        dict(row)
        for row in conn.execute(
            "SELECT id, workspace_kind, workspace_path, branch_name FROM tasks WHERE status='archived'"
        )
    ]
