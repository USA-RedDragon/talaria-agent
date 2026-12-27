"""Session-list page projection: compression roots surface their live tips."""


from __future__ import annotations
import json
import sqlite3
from typing import Any
from persistence.sqlite.conversation._store.compression import get_compression_chain
from persistence.sqlite.conversation._store.portability import _get_session_rich_rows_batch
from persistence.sqlite.conversation._store.session_rows import PickerRows
from persistence.sqlite.conversation._store.sql_common import _id_chunks, _in_one_read, _placeholders, _sql_session_last_active


# Keep the full route and origin for legacy checks, including on a projected compression root.
PICKER_COLUMNS = ("id", "source", "user_id", "session_key", "chat_id", "origin_json", "profile_name",
                  "title", "model", "started_at", "end_reason", "message_count", "git_branch", "pinned")


def picker_rows(conn, query, params, columns):
    """Read an ordered picker batch with one SQLite result row. Even fetchall releases the GIL at each
    sqlite3_step: a competing Python thread can turn 1,500 steps into seconds. Only pack the picker projection,
    not model configs or prompts. Column names and the inner SELECT are store constants, never request values.
    """
    return [dict(zip(columns, row, strict=True)) for row in _picker_arrays(conn, query, params, columns)]


def _picker_arrays(conn, query, params, columns):
    # Older SQLite JSON renders REALs with only 15 significant digits, losing microseconds at epoch scale.
    values = ", ".join(
        f"CASE WHEN typeof({name}) = 'real' THEN json(printf('%!0.26g', {name})) ELSE {name} END"
        if name in ("started_at", "last_active") else name for name in columns)
    try:
        packed = conn.execute(f"SELECT json_group_array(json_array({values})) FROM ({query})", params).fetchone()[0]
        return json.loads(packed)
    except sqlite3.OperationalError as exc:
        if "JSON cannot hold BLOB values" not in str(exc):
            raise
        # Legacy BLOB cells cannot be JSON encoded. Preserve the driver's original types on these pages.
        return [tuple(row[name] for name in columns) for row in conn.execute(query, params)]


def picker_page(holder, prefix, source, suffix, params):
    """Read membership, order and message-derived activity fresh; hydrate only changed session rows."""
    columns = ', '.join(f's.{name}' for name in PICKER_COLUMNS)
    activity = f"{_sql_session_last_active('s')} AS last_active"
    full_query = f'{prefix} SELECT {columns}, {activity} {source} {suffix}'
    cache = PickerRows.for_holder(holder)

    def full_page(conn):
        return picker_rows(conn, full_query, params, (*PICKER_COLUMNS, 'last_active'))

    if cache is None:
        return holder._read_retrying_ioerr(full_page)

    def read(conn):
        page = _picker_arrays(conn,
            f'{prefix} SELECT s.id, COALESCE(r.compact_revision, 0) AS revision, {activity} {source} '
            f'LEFT JOIN session_row_revisions r ON r.session_id = s.id {suffix}',
            params, ('id', 'revision', 'last_active'))
        if any(not isinstance(sid, str) for sid, _, _ in page):
            return full_page(conn)
        rows = cache.hits(page)
        misses = {sid: revision for sid, revision, _ in page if sid not in rows}
        for chunk in _id_chunks(misses):
            sql = f'SELECT {columns} FROM sessions s WHERE s.id IN ({_placeholders(chunk)})'
            for row in picker_rows(conn, sql, chunk, PICKER_COLUMNS):
                sid = row['id']
                cache.put(sid, misses[sid], row)
                rows[sid] = row
        return [rows[sid] | {'last_active': last_active} for sid, _, last_active in page]

    return _in_one_read(holder, read)


def _picker_tips(db, ids):
    tips = {}
    for chunk in _id_chunks(ids):
        sql = (f"SELECT {', '.join(PICKER_COLUMNS)}, {_sql_session_last_active('s')} AS last_active "
               f"FROM sessions s WHERE s.id IN ({_placeholders(chunk)})")
        tips.update((row["id"], dict(row)) for row in db._read_all(sql, chunk))
    return tips


def project_compression_tips(db, sessions: list[dict[str, Any]], compact_rows: bool, *, picker=False) -> list[dict[str, Any]]:
    """Replace each compression root's surfaced fields with its live tip's (root ``started_at`` kept
    for stable ordering), one batched query. ``_lineage_ids`` carries every chain id (a tile may
    hold a MIDDLE segment's id)."""
    chain_by_root: dict[str, list[str]] = {}  # only roots whose tip differs from themselves
    for s in sessions:
        if s.get("end_reason") == "compression":
            chain = get_compression_chain(db, s["id"])
            if chain and chain[-1] != s["id"]:
                chain_by_root[s["id"]] = chain
    if not chain_by_root:
        return sessions
    ids = {chain[-1] for chain in chain_by_root.values()}
    tip_rows = _picker_tips(db, ids) if picker else _get_session_rich_rows_batch(db, ids, compact_rows=compact_rows)
    # An untitled tip inherits the nearest titled segment's name, not only the root's: a lineage
    # titled after its first rotation keeps that title on a MIDDLE segment, so the tip read '—'.
    untitled = sorted({i for c in chain_by_root.values() if not (tip_rows.get(c[-1]) or {}).get("title") for i in c[:-1]})
    titles = {}
    for chunk in _id_chunks(untitled):  # long chains x many rows must stay under SQLite's variable limit
        titles.update(db._read_all(
            f"SELECT id, title FROM sessions WHERE title IS NOT NULL AND id IN ({_placeholders(chunk)})", chunk))
    projected = []
    for s in sessions:
        chain = chain_by_root.get(s["id"])
        tip_row = tip_rows.get(chain[-1]) if chain else None
        if not chain or not tip_row:
            projected.append(s)
            continue
        merged = dict(s)
        for key in (
            "id", "ended_at", "end_reason", "message_count", "tool_call_count", "title", "last_active",
            "preview", "model", "system_prompt", "cwd", "git_branch", "git_repo_root",
        ):
            if key in tip_row:
                merged[key] = tip_row[key]
        if merged.get("title") is None:
            # The title is carried root->tip AFTER the publish transaction; a rotation cut off in
            # between leaves it on the ended root, and exact-title lookups (`hermes peer dm` ->
            # canonical "Bot Chat") must still see the lineage under its name (#106165).
            merged["title"] = next((titles[i] for i in reversed(chain[:-1]) if titles.get(i)), s.get("title"))
        merged["_lineage_root_id"] = s["id"]
        merged["_lineage_ids"] = chain
        # #121148: the projected row IS an automatic continuation, not a fresh conversation and
        # not a user branch. The server already classifies the edge (_COMPRESSION_CHILD_SQL) but
        # only ever used it to hide rows — surface the kind so clients can label the provenance
        # instead of rendering a sealed-and-rotated chat as a brand-new session.
        merged["continuation_kind"] = "compression"
        projected.append(merged)
    return projected
