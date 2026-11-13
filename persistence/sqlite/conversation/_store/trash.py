"""Session trash: a delete hides a chat and keeps its rows until ``sessions.trash_days`` pass.

A trashed session keeps every row (messages, FTS entries, usage, system prompts, pins). One
``state_meta`` marker per session (``TRASH_PREFIX + id``) says it is trashed; every list, search,
resolve and resume read skips a marked id (``not_trashed_sql``). ``restore_session`` removes the
markers of the deleted chat and its children. A purge is the upstream hard delete, and the only path
that tells plugins (``on_session_delete``) and removes transcript files.
"""
import json
import time
from typing import Optional

from persistence.sqlite._holder import StoreHolder
from persistence.sqlite._state.keys import prefix_range
from persistence.sqlite._state.trash import TRASH_PREFIX, configured_trash_days


def trash_in_transaction(conn, roots: dict, *, reason: str = "delete") -> list:
    """Mark each id of *roots* (id -> the chat the user deleted) as trashed, inside the caller's
    write transaction, and fence its routes so no turn is admitted against it while it is hidden.
    Rows, messages, FTS entries, prompts and pins stay. Returns the ids marked."""
    from persistence.sqlite.conversation._store.retirement import retire_routes
    now = time.time()
    ids = list(roots)
    for sid in ids:
        conn.execute(
            "INSERT OR REPLACE INTO state_meta(key,value) VALUES(?,?)",
            (TRASH_PREFIX + sid, json.dumps({"deleted_at": now, "reason": reason, "root": roots[sid]})))
    retire_routes(conn, ids)
    return ids


def forget_trash_marks(conn, ids) -> None:
    for sid in ids:
        conn.execute("DELETE FROM state_meta WHERE key = ?", (TRASH_PREFIX + sid,))


def trash_entries(conn) -> list:
    lo, hi = prefix_range(TRASH_PREFIX)
    out = []
    for key, raw in conn.execute("SELECT key,value FROM state_meta WHERE key>=? AND key<?", (lo, hi)).fetchall():
        try:
            data = json.loads(raw)
        except (TypeError, ValueError):
            continue
        if isinstance(data, dict):
            out.append({"id": key[len(TRASH_PREFIX):], "deleted_at": float(data.get("deleted_at") or 0),
                        "reason": data.get("reason") or "delete", "root": data.get("root") or key[len(TRASH_PREFIX):]})
    return out


def list_trash(holder: StoreHolder) -> list:
    """One row per trashed chat (the one the user deleted): id, title, deleted_at, expires_at,
    message_count (its own and its children's), children, reason. Newest deletion first."""
    days = configured_trash_days()
    with holder._read_ctx() as conn:
        groups: dict = {}
        for e in trash_entries(conn):
            groups.setdefault(e["root"], []).append(e)
        rows = []
        for root, members in groups.items():
            ids = [m["id"] for m in members]
            head = conn.execute("SELECT id, title, source, pinned FROM sessions WHERE id = ?", (root,)).fetchone()
            if head is None:
                continue
            marks = ",".join("?" for _ in ids)
            count = conn.execute(
                f"SELECT COALESCE(SUM(message_count), 0) FROM sessions WHERE id IN ({marks})", ids).fetchone()[0]
            at = max(m["deleted_at"] for m in members)
            rows.append({"id": root, "title": head["title"], "source": head["source"], "pinned": bool(head["pinned"]),
                         "deleted_at": at, "expires_at": at + days * 86400 if days else None,
                         "message_count": int(count or 0), "children": len(ids) - 1,
                         "reason": members[0]["reason"]})
    rows.sort(key=lambda r: r["deleted_at"], reverse=True)
    return rows


def resolve_trashed_id(holder: StoreHolder, id_or_prefix: str) -> Optional[str]:
    """Exact id, else the single unambiguous prefix, among trashed chats (the ones a user deleted)."""
    roots = [r["id"] for r in list_trash(holder)]
    if id_or_prefix in roots:
        return id_or_prefix
    matches = [r for r in roots if r.startswith(id_or_prefix)]
    return matches[0] if len(matches) == 1 else None


def is_trashed(holder: StoreHolder, session_id: str) -> bool:
    return holder._read_one("SELECT 1 FROM state_meta WHERE key = ?", (TRASH_PREFIX + session_id,)) is not None


def restore_session(holder: StoreHolder, id_or_prefix: str) -> list:
    """Bring a trashed chat back with its children (delegates, compression segments). Returns the
    ids restored; empty when nothing matches. Its deletion fence is lifted, its pin and rows were kept."""
    from persistence.sqlite.conversation._store.retirement import RETIRED_PREFIX
    root = resolve_trashed_id(holder, id_or_prefix)
    if root is None:
        return []

    def _do(conn):
        ids = [e["id"] for e in trash_entries(conn) if e["root"] == root]
        for sid in ids:
            conn.execute("DELETE FROM state_meta WHERE key IN (?,?)", (TRASH_PREFIX + sid, RETIRED_PREFIX + sid))
        return ids
    return holder._execute_write(_do) or []


def expired_trash_roots(holder: StoreHolder, days: Optional[float] = None) -> list:
    """The chats trashed more than *days* (default ``sessions.trash_days``) ago. With ``trash_days``
    0 nothing is ever held, so a leftover trash is expired whole."""
    days = configured_trash_days() if days is None else float(days)
    cutoff = time.time() - days * 86400
    with holder._read_ctx() as conn:
        entries = trash_entries(conn)
    return sorted({e["root"] for e in entries if e["deleted_at"] <= cutoff})
