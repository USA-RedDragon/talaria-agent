from __future__ import annotations

import sqlite3
from typing import TYPE_CHECKING

from persistence.housekeeping.maintenance import SessionWatchRead, SessionWatchRevision
from persistence.sqlite._schema_ddl import (
    PICKER_REVISION_TRIGGERS,
    SESSION_PROJECTION_REVISION_KEY,
    SESSION_PROJECTION_REVISION_TRIGGERS,
)

if TYPE_CHECKING:
    from persistence.sqlite._holder import StoreHolder


_TRIGGERS = (*SESSION_PROJECTION_REVISION_TRIGGERS, *PICKER_REVISION_TRIGGERS)
_RUNNING_SEQ_WINDOW = 512
_PROOF_SQL = (
    'SELECT count(*) FROM sqlite_master WHERE '
    f"(type = 'trigger' AND name IN ({', '.join('?' for _ in _TRIGGERS)})) OR "
    "(type = 'index' AND name = 'idx_session_projection_revisions_revision') OR "
    "(type = 'table' AND name IN ('session_picker_revisions', 'session_admissions'))"
)


def read_holder_watch(holder: StoreHolder, previous: SessionWatchRevision | None,
                      limit: int, *, complete_running: bool) -> tuple[bool, SessionWatchRead | None]:
    with holder._read_ctx(pooled_only=not holder.read_only, reopen=False) as conn:
        if conn is None or conn.in_transaction:
            return False, None
        previous_timeout = conn.execute('PRAGMA busy_timeout').fetchone()[0]
        conn.execute('PRAGMA busy_timeout = 50')
        try:
            return True, read_session_watch(conn, previous, limit, complete_running=complete_running)
        finally:
            conn.execute(f'PRAGMA busy_timeout = {int(previous_timeout)}')


def read_session_watch(conn: sqlite3.Connection, previous: SessionWatchRevision | None, limit: int, *,
                       complete_running: bool = False) -> SessionWatchRead | None:
    conn.execute('BEGIN')
    try:
        schema = conn.execute('PRAGMA main.schema_version').fetchone()[0]
        if previous is None or schema != previous.schema:
            if conn.execute(_PROOF_SQL, _TRIGGERS).fetchone()[0] != len(_TRIGGERS) + 3:
                return None
        instance, projection, admissions = conn.execute('''
            SELECT (SELECT value FROM state_meta WHERE key = 'store_instance_id'),
                   COALESCE((SELECT value FROM state_meta WHERE key = ?), 0),
                   COALESCE((SELECT revision FROM session_picker_revisions WHERE session_scope = 0 AND session_id = ''), 0)
        ''', (SESSION_PROJECTION_REVISION_KEY,)).fetchone()
        if not instance:
            return None
        projection, admissions = int(projection), int(admissions)
        same_epoch = (previous is not None and previous.instance == instance and previous.schema == schema
                      and previous.projection <= projection and previous.admissions <= admissions)
        if same_epoch and previous.admissions == admissions:
            running = previous.running
        else:
            running = _running_ids(conn, limit, complete_running=complete_running)
        rows = None
        if same_epoch:
            rows = () if previous.projection == projection else _changed_rows(conn, previous.projection, limit)
        return SessionWatchRead(SessionWatchRevision(instance, schema, projection, admissions, running), rows)
    finally:
        if conn.in_transaction:
            conn.execute('ROLLBACK')


def _running_ids(conn: sqlite3.Connection, limit: int, *, complete_running: bool) -> frozenset[str] | None:
    if complete_running:
        active = frozenset(row[0] for row in conn.execute("""
            SELECT DISTINCT target_session_id FROM session_admissions
            WHERE status IN ('started', 'unknown') LIMIT ?
        """, (limit + 1,)))
        return active if len(active) <= limit else None
    first, last = conn.execute('''
        SELECT (SELECT min(seq) FROM session_admissions), (SELECT max(seq) FROM session_admissions)
    ''').fetchone()
    if first is None:
        return frozenset()
    if last - first >= _RUNNING_SEQ_WINDOW:
        return None
    active = frozenset(row[0] for row in conn.execute('''
        SELECT DISTINCT target_session_id FROM session_admissions
        WHERE seq BETWEEN ? AND ? AND status IN ('started', 'unknown') LIMIT ?
    ''', (first, last, limit + 1)))
    return active if len(active) <= limit else None


def _changed_rows(conn: sqlite3.Connection, after: int, limit: int) -> tuple[tuple[str, str | None], ...] | None:
    changed = tuple(tuple(row) for row in conn.execute('''
        SELECT r.session_id, s.source FROM session_projection_revisions r
        INDEXED BY idx_session_projection_revisions_revision LEFT JOIN sessions s ON s.id = r.session_id
        WHERE r.revision > ? ORDER BY r.revision LIMIT ?
    ''', (after, limit + 1)))
    return changed if len(changed) <= limit else None
