"""Session-list page projection: compression roots surface their live tips."""


from __future__ import annotations
from collections import OrderedDict
import hashlib
import json
import sqlite3
import threading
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


_ROW_REVISION_TRIGGERS = ('session_row_revision_insert', 'session_row_revision_update')
_MESSAGE_ROW_TRIGGERS = ('messages_transcript_revision_update', 'messages_display_revision_update',
                         'messages_resume_revision_update', 'messages_resume_order_update')


def _revision(conn, query, params, triggers):
    count = f"SELECT count(*) FROM sqlite_master WHERE type = 'trigger' AND name IN ({_placeholders(triggers)})"
    try:
        version = conn.execute(f'SELECT ({count}), schema_version, ({query}) FROM pragma_schema_version',
                               (*triggers, *params)).fetchone()
    except sqlite3.OperationalError as exc:
        if any(f'no such table: {table}' == str(exc) for table in
               ('session_row_revisions', 'session_listing_revisions', 'session_listing_meta_revisions')) or 'JSON cannot hold BLOB values' in str(exc):
            return None
        raise
    if version[0] == len(triggers) and version[2] is not None:
        return version[1], hashlib.sha256(version[2].encode()).digest()
    return None


class _PickerEpoch:
    def __init__(self):
        self.lock = threading.Lock()
        self.schema = None
        self.scopes = OrderedDict()

    def get(self, conn, schema, key):
        from ..._schema_ddl import PICKER_REVISION_TRIGGERS

        with self.lock:
            if self.schema is None or self.schema[0] != schema:
                names = _placeholders(PICKER_REVISION_TRIGGERS)
                count = conn.execute(f"SELECT count(*) FROM sqlite_master WHERE type = 'trigger' AND name IN ({names})",
                                     PICKER_REVISION_TRIGGERS).fetchone()[0]
                self.schema = schema, count == len(PICKER_REVISION_TRIGGERS)
            if not self.schema[1]:
                return False, None
            found = self.scopes.get(key)
            if found is not None and found[0] == schema:
                self.scopes.move_to_end(key)
                return True, found[1:]
            return True, None

    def put(self, key, schema, revision, token, masked):
        with self.lock:
            self.scopes[key] = schema, revision, token, masked
            self.scopes.move_to_end(key)
            if len(self.scopes) > 128:
                self.scopes.popitem(last=False)


_SIMPLE_MASK = "s.parent_session_id IS NULL AND s.chat_id = s.id AND s.end_reason IS NOT 'compression'"


def _masked_picker_rows(conn, omitted, boundary):
    if not omitted:
        return frozenset()
    sql = f'SELECT s.id FROM json_each(?) j CROSS JOIN sessions s ON s.id = j.value WHERE {_SIMPLE_MASK}'
    params = (json.dumps(list(omitted)),)
    if boundary is not None:
        sql += f" AND {_sql_session_last_active('s')} > ?"
        params += (boundary,)
    return frozenset(row[0] for row in conn.execute(sql, params))


_PICKER_EPOCH_SQL = """
    SELECT schema_version,
           COALESCE((SELECT MAX(revision) FROM session_picker_revisions INDEXED BY idx_session_picker_revision), 0),
           (SELECT value FROM state_meta WHERE key = 'store_instance_id')
    FROM pragma_schema_version
"""


def _picker_changes_are_masked(conn, saved, masked, boundary):
    if not masked:
        return False
    changed = {row[0] for row in conn.execute(
        'SELECT CASE WHEN session_scope THEN session_id END FROM session_picker_revisions '
        'INDEXED BY idx_session_picker_revision WHERE revision > ? ORDER BY revision DESC LIMIT ?',
        (saved, len(masked) + 1))}
    return bool(changed and changed <= masked and (boundary is None or _masked_picker_rows(conn, changed, boundary) == changed))


def stored_picker_revision(holder, query, *, omitted=(), boundary=None):
    """Read a transactional epoch before revalidating the exact picker scope."""
    omitted = tuple(omitted)
    key = query, omitted, boundary

    def read(conn):
        def exact(*, record_mask=False):
            return _scanned_picker_revision(holder, conn, query, omitted=omitted, boundary=boundary, record_mask=record_mask)

        if len(key[1]) > 128 or (conn is holder._conn and not holder.read_only):
            return exact()[0]
        try:
            schema_version, revision, identity = conn.execute(_PICKER_EPOCH_SQL).fetchone()
        except sqlite3.OperationalError as exc:
            if str(exc) not in ('no such table: session_picker_revisions', 'no such index: idx_session_picker_revision'):
                raise
            return exact()[0]
        cache = holder.__dict__.get('_stored_picker_epochs')
        if cache is None:
            cache = holder.__dict__.setdefault('_stored_picker_epochs', _PickerEpoch())
        schema = holder._conn, identity, schema_version
        supported, memo = cache.get(conn, schema, key)
        if not supported:
            return exact()[0]
        if memo is not None:
            saved, token, masked = memo
            if saved == revision:
                return token
            if saved < revision and _picker_changes_are_masked(conn, saved, masked, boundary):
                cache.put(key, schema, revision, token, masked)
                return token
        token, masked = exact(record_mask=bool(omitted))
        if token is not None:
            cache.put(key, schema, revision, token, masked)
        return token

    return _in_one_read(holder, read)


def _scanned_picker_revision(holder, conn, query, *, omitted, boundary, record_mask):
    """Revision of all possible ranked rows, continuation inputs, reset membership and batch marks."""
    from .local import POLICY_PREFIX, _LISTING_TRIGGERS, _cached_local_lineage_index
    from .local_migration import LEGACY_PREFIX
    from .sessions import _chain_search_where, _session_filter_where, _where_sql
    from .stored_reads import _LISTING_REVISION_TRIGGERS
    from ..._schema_ddl import LISTING_META_KEY_REVISION_TRIGGERS, _RESET_CHILD_SQL, _sql_json_extract
    from ..._state.trash import TRASH_PREFIX
    from ...authority._binding_history import BINDING_PREFIX

    where, params = _session_filter_where(exclude_children=True, exclude_sources=list(query.exclude_sources),
        exclude_ownerless_sources=list(query.exclude_ownerless_sources), workspace_key=query.workspace_key)
    if not query.include_hidden:
        where.append('s.hidden = 0')
    search = (query.search_text or '').strip().lower()
    selected, search_params = _chain_search_where('', '', search)
    seed = 'roots' if search else "roots WHERE end_reason = 'compression'"
    initial = 'SELECT s.id AS root_id FROM roots s ' + selected
    mask, mask_params = '0', ()
    if omitted:
        mask = f"""CASE WHEN s.id IN (SELECT value FROM json_each(?))
                     AND {_SIMPLE_MASK} AND l.value IS NULL
                     AND (? IS NULL OR {_sql_session_last_active('s')} > ?) THEN 1 ELSE 0 END"""
        mask_params = json.dumps(list(omitted)), boundary, boundary
    sql = f"""
        WITH RECURSIVE roots AS MATERIALIZED (
            SELECT s.id, s.end_reason FROM sessions s {_where_sql(where)}
        ), chain(root_id, cur_id) AS (
            SELECT id, id FROM {seed}
            UNION
            SELECT chain.root_id, child.id FROM chain
            JOIN sessions parent ON parent.id = chain.cur_id AND parent.end_reason = 'compression'
            JOIN sessions child ON child.parent_session_id = chain.cur_id
            WHERE {_sql_json_extract('child.model_config', '$._branched_from')} IS NULL
                AND {_sql_json_extract('child.model_config', '$._delegate_from')} IS NULL
                AND NOT ({_RESET_CHILD_SQL.format(a='child')}) AND COALESCE(child.source, '') != 'tool'
        ), matching AS MATERIALIZED (
            {initial}
        ), related AS MATERIALIZED (
            SELECT root_id AS id FROM matching
            UNION
            SELECT cur_id FROM chain JOIN matching USING (root_id)
        ), layout AS MATERIALIZED (
            SELECT key AS id, value FROM json_each(?)
        )
        SELECT json_group_array(CASE WHEN masked THEN json_array(id, source, policy, legacy, trash)
            ELSE json_array(id, row_revision, message_revision, binding, pending, layout, policy, legacy, trash) END) FROM (
                SELECT s.id, s.source, {mask} AS masked, r.compact_revision AS row_revision, m.revision AS message_revision,
                    CASE WHEN COALESCE(s.chat_id, '') = '' THEN
                        (SELECT value FROM state_meta WHERE key = ? || s.id) END AS binding,
                    EXISTS (SELECT 1 FROM session_admissions a WHERE a.target_session_id = s.chat_id
                            AND a.status IN ('queued', 'started', 'unknown')) AS pending,
                    l.value AS layout, p.revision AS policy, g.revision AS legacy, t.revision AS trash
                FROM related CROSS JOIN sessions s ON s.id = related.id
                LEFT JOIN layout l ON l.id = s.id
                LEFT JOIN session_row_revisions r ON r.session_id = s.id
                LEFT JOIN session_listing_revisions m ON m.session_id = s.id
                LEFT JOIN session_listing_meta_revisions p ON p.key = ? || s.chat_id
                LEFT JOIN session_listing_meta_revisions g ON g.key = ? || s.chat_id
                LEFT JOIN session_listing_meta_revisions t ON t.key = ? || s.id ORDER BY s.id)
    """
    superseded, heads = _cached_local_lineage_index(holder, conn)
    layout = json.dumps(dict.fromkeys(superseded, False) | heads)
    masked = _masked_picker_rows(conn, set(omitted) - superseded - heads.keys(), boundary) if record_mask else frozenset()
    return _revision(conn, sql, (*params, *search_params, layout, *mask_params, BINDING_PREFIX, POLICY_PREFIX,
                                 LEGACY_PREFIX, TRASH_PREFIX),
                     (*_ROW_REVISION_TRIGGERS, *_LISTING_REVISION_TRIGGERS, *_MESSAGE_ROW_TRIGGERS,
                      *_LISTING_TRIGGERS, *LISTING_META_KEY_REVISION_TRIGGERS)), masked


def picker_facts_revision(holder, session_ids, *, resolve=False):
    from .local import POLICY_PREFIX
    from .stored_reads import _LISTING_REVISION_TRIGGERS

    ids = json.dumps(sorted(set(session_ids)))
    facts = """
        SELECT json_group_array(json_array(id, row_revision, message_revision)) FROM (
            SELECT s.id, r.compact_revision AS row_revision, m.revision AS message_revision FROM {ids}
            CROSS JOIN sessions s ON s.id = {id} LEFT JOIN session_row_revisions r ON r.session_id = s.id
            LEFT JOIN session_listing_revisions m ON m.session_id = s.id ORDER BY s.id)
    """
    if resolve:
        sql = """
            WITH roots AS MATERIALIZED (
                SELECT s.id, s.end_reason, (SELECT json_extract(m.value, '$.entry.session_id') FROM state_meta m
                    WHERE m.key = ? || s.id AND json_valid(m.value)) AS entry
                FROM json_each(?) j JOIN sessions s ON s.id = j.value
            ), ids AS (
                SELECT id FROM roots UNION SELECT entry FROM roots WHERE COALESCE(entry, '') != ''
            )
            SELECT CASE WHEN EXISTS (SELECT 1 FROM roots WHERE (end_reason = 'compression' AND COALESCE(entry, '') = '')
                                     OR (entry IS NOT NULL AND typeof(entry) != 'text')) THEN NULL
                ELSE json_array((SELECT json_group_array(json_array(id, entry)) FROM (SELECT id, entry FROM roots ORDER BY id)),
                    ({facts})) END
        """.format(facts=facts.format(ids='ids', id='ids.id'))
        params = POLICY_PREFIX, ids
    else:
        sql = facts.format(ids='json_each(?) j', id='j.value')
        params = (ids,)
    with holder._read_ctx() as conn:
        return _revision(conn, sql, params, (*_ROW_REVISION_TRIGGERS, *_LISTING_REVISION_TRIGGERS, *_MESSAGE_ROW_TRIGGERS))


def live_listing_revision(holder, session_ids):
    from .local import POLICY_PREFIX
    from ..._state.trash import not_trashed_sql

    sql = f"""
        WITH ids AS (SELECT value AS id FROM json_each(?))
        SELECT json_array(
            (SELECT json_group_array(json_array(id, revision, target, target_revision)) FROM (
                SELECT s.id, r.compact_revision AS revision, t.id AS target, tr.compact_revision AS target_revision
                FROM ids JOIN sessions s USING (id)
                LEFT JOIN session_row_revisions r ON r.session_id = s.id
                LEFT JOIN state_meta m ON m.key = ? || s.id
                LEFT JOIN sessions t ON t.id = CASE WHEN json_valid(m.value) THEN json_extract(m.value, '$.entry.session_id') END
                LEFT JOIN session_row_revisions tr ON tr.session_id = t.id
                WHERE {not_trashed_sql('s')} ORDER BY s.id)),
            (SELECT json_group_array(json_array(target_session_id, admission_id, seq, status)) FROM (
                SELECT target_session_id, admission_id, seq, status FROM session_admissions
                WHERE target_session_id IN (SELECT id FROM ids)
                    AND status IN ('queued', 'started', 'unknown') ORDER BY seq)))
    """
    with holder._read_ctx() as conn:
        return _revision(conn, sql, (json.dumps(list(session_ids)), POLICY_PREFIX), _ROW_REVISION_TRIGGERS)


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
