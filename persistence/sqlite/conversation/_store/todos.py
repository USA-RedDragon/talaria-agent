"""The durable todo list (``tools/todo_durable.py``): one ``session_todos`` row per session segment that wrote the list.

Created on the first write, so a database that never stored a list has no table. Deleting or pruning a session drops
its rows (the writer runs with ``foreign_keys=ON``). A read walks the compression lineage back from the segment asked
for and returns the newest stored list, so the list follows a chat across every compaction.
"""
import json
import sqlite3
import time
from typing import Any, Callable, Optional

from persistence.sqlite._holder import StoreHolder

_TODO_LIST_DDL = (
    "CREATE TABLE IF NOT EXISTS session_todos (session_id TEXT PRIMARY KEY REFERENCES sessions(id) "
    "ON DELETE CASCADE, todos_json TEXT NOT NULL, revision INTEGER NOT NULL, updated_at REAL NOT NULL)"
)
# Compactions a lineage walk follows back; relift-sized chats compact a few hundred times.
_TODO_LINEAGE_LIMIT = 5000


def _lineage_back(holder: StoreHolder, session_id: str) -> list:
    """*session_id*, then each segment it continues by compression, newest first."""
    from persistence.sqlite.conversation._store.compression import _is_compression_child_row
    from persistence.sqlite.conversation._store.sessions import get_session
    ids, seen = [session_id], {session_id}
    row = get_session(holder, session_id, compact=True)
    while row and len(ids) < _TODO_LINEAGE_LIMIT and _is_compression_child_row(holder, row):
        parent = row["parent_session_id"]
        if parent in seen:
            break
        seen.add(parent)
        ids.append(parent)
        row = get_session(holder, parent, compact=True)
    return ids


def _row_dict(row) -> Optional[dict[str, Any]]:
    if row is None:
        return None
    try:
        todos = json.loads(row["todos_json"])
    except (TypeError, ValueError):
        return None
    if not isinstance(todos, list):
        return None
    return {"todos": todos, "revision": int(row["revision"] or 0), "session_id": row["session_id"],
            "updated_at": row["updated_at"]}


def _pick_raw(conn, ids: list):
    """The stored row of the first of *ids* that has one."""
    order = {sid: i for i, sid in enumerate(ids)}
    best = None
    for start in range(0, len(ids), 500):
        chunk = ids[start:start + 500]
        for row in conn.execute(
                "SELECT session_id, todos_json, revision, updated_at FROM session_todos "
                f"WHERE session_id IN ({','.join('?' * len(chunk))})", tuple(chunk)):
            if best is None or order[row["session_id"]] < order[best["session_id"]]:
                best = row
        if best is not None:
            break
    return best


def _pick(conn, ids: list):
    return _row_dict(_pick_raw(conn, ids))


def get_session_todos(holder: StoreHolder, session_id: str) -> Optional[dict[str, Any]]:
    """``{todos, revision, session_id, updated_at}`` of the newest stored list in *session_id*'s compression lineage
    (``session_id`` is the segment that stored it), or None."""
    if not session_id:
        return None
    try:
        with holder._read_ctx() as conn:
            found = _pick(conn, [session_id])
    except sqlite3.OperationalError:  # no list was ever stored here: no table
        return None
    if found is not None:
        return found
    ids = _lineage_back(holder, session_id)
    if len(ids) == 1:
        return None
    try:
        with holder._read_ctx() as conn:
            return _pick(conn, ids[1:])
    except sqlite3.OperationalError:
        return None


def update_session_todos(holder: StoreHolder, session_id: str, fn: Callable[[Optional[dict]], Any]) -> Any:
    """Read-modify-write the list of *session_id* in one write transaction. ``fn(row)`` gets the stored list
    (``get_session_todos`` shape, or None) and returns ``(result, snapshot)``; a snapshot ``{todos, revision}`` is
    stored under *session_id*, None stores nothing. Returns ``result``. An exception from ``fn`` rolls back."""
    if not session_id:
        raise ValueError("session_id is required")
    def read(ids):
        with holder._read_ctx() as conn:
            try:
                return _pick_raw(conn, ids)
            except sqlite3.OperationalError as exc:
                if 'no such table: session_todos' not in str(exc):
                    raise
                return None

    def prepare(raw):
        result, snapshot = fn(_row_dict(raw))
        if snapshot is None:
            return result, None
        return result, (json.dumps(snapshot['todos'], ensure_ascii=False), int(snapshot['revision']))

    ids = [session_id]
    original = read(ids)
    if original is None:
        ids = _lineage_back(holder, session_id)
        if len(ids) > 1:
            original = read(ids)
    prepared = prepare(original) if getattr(fn, 'retryable_todo_change', False) is True else None
    if prepared is not None and prepared[1] is None:
        return prepared[0]

    def commit(conn):
        if original is None:
            conn.execute(_TODO_LIST_DDL)
        current = _pick_raw(conn, ids)
        result, values = prepared if prepared is not None and current == original else prepare(current)
        if values is not None:
            conn.execute(
                "INSERT INTO session_todos (session_id, todos_json, revision, updated_at) VALUES (?, ?, ?, ?) "
                "ON CONFLICT(session_id) DO UPDATE SET todos_json = excluded.todos_json, "
                "revision = excluded.revision, updated_at = excluded.updated_at",
                (session_id, *values, time.time()))
        return result

    return holder._execute_write(commit)
