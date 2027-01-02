"""The store reads behind ``session.transcript``, the ``session.list`` picker fields and a delegated child's
lookup by ``subagent_id``: the lineage display set with its durable keys, one keyset page of a segment, the
compaction handoffs a page shows as rows (and those a display row before the page already holds), the state
check a poller's cursor holds (it tells an append from every other change), the session facts a picker shows
and the segments a picker reads."""

from __future__ import annotations

import hashlib
import json
import sqlite3
import threading
from collections import OrderedDict
from typing import Any, Iterable, Optional

from session_rules.transcript_metrics import measure
from session_rules.turns import flatten_message_text, project_compaction_message_for_display

from persistence.sqlite._holder import StoreHolder
from persistence.sqlite._schema_ddl import _sql_json_extract
from persistence.sqlite._state.common import _shape_preview
from persistence.sqlite._transcript_counts import TRIGGER_SQL as _COUNT_TRIGGERS
from persistence.sqlite.conversation._store.compaction_display import not_a_later_tool_copy_sql
from persistence.sqlite.conversation._store.compression import _compression_tip_on
from persistence.sqlite.conversation._store.local import POLICY_PREFIX
from persistence.sqlite.conversation._store.messages import (
    _decode_content, _dedupe_display_generations, _display_rows_from_conn, _encode_content, _fetch_conversation_rows,
    _message_column_names, _resume_lineage_ids, _row_to_message_dict, _rows_to_conversation,
)
from persistence.sqlite.conversation._store.messages_sql import _DISPLAY_INDEX_MISSING_SQL, DISPLAY_VISIBLE_SQL
from persistence.sqlite.conversation._store.sessions import _workspace_key_clause, get_session
from persistence.sqlite.conversation._store.sql_common import (
    _in_one_read, _placeholders, _sql_preview_raw, _sql_session_last_active,
)

# The rows that can hold a compaction handoff (``ContextCompressor.classify_summary_content``'s prefixes,
# the merged delimiter, or the stored flag) for each shown row: the row itself, or an earlier copy of its
# message (same ``message_uid``: a later compaction carried, re-wrapped or unwrapped the carrier, so the
# display dedupe shows one copy and the older handoff would be lost). The caller confirms each.
# Read in a fixed number of indexed lookups per call, never one per shown row: the shown rows by primary
# key, then the copies of their uids (including archived, removed and legacy NULL-active rows) on
# idx_messages_uid_copies when present, otherwise one scan of the selected segments. Each copy
# is paired with the shown rows after it in Python.
_HANDOFF_ROLE = "g.role IN ('user', 'assistant')"
_HANDOFF_BODY = ("(g._compressed_summary = 1"
                 " OR instr(g.content, '[CONTEXT COMPACTION') > 0 OR instr(g.content, '[CONTEXT SUMMARY]') > 0)")
_HANDOFF_ROW_SQL = f" {_HANDOFF_ROLE} AND {_HANDOFF_BODY}"
_SHOWN_ROWS_SQL = (
    "SELECT json_group_array(json_array(g.id, g.message_uid, CASE WHEN g.session_id IN (SELECT value FROM json_each(:segments))"
    f" AND {_HANDOFF_ROLE} THEN {_HANDOFF_BODY} ELSE 0 END)) FROM messages g WHERE g.id IN (SELECT value FROM json_each(:shown))")
# The full rows of the shown rows that can hold a handoff themselves; every other shown row is read for its
# id, uid and flag only, so an ordinary page never loads its bodies (images, tool results) a second time.
_HOLDER_ROWS_SQL = "SELECT g.* FROM messages g WHERE g.id IN (SELECT value FROM json_each(:ids))"
_HANDOFF_COPIES_SQL = (
    "SELECT g.* FROM messages g WHERE g.session_id IN (SELECT value FROM json_each(:segments))"
    " AND g.message_uid IN (SELECT value FROM json_each(:uids)) AND g.id < :below"
    " AND g.id NOT IN (SELECT value FROM json_each(:shown)) AND" + _HANDOFF_ROW_SQL)

# The handoff rows (as ``transcript_handoff_rows`` finds them) that a shown row of :sid before slot :before holds:
# a copy qualifies up to the last shown id of its uid. Partition only the matching rows, isolating each
# legacy row without a uid. On a populated upgrade before `sessions optimize`, the optional uid index
# may be absent: a correlated EXISTS over the copies then rescanned the segment per removed handoff.
_HANDOFF_SHOWN_BEFORE_SQL = (
    "WITH copies AS (SELECT g.id, MAX(g.id) FILTER (WHERE g.display_order < :before"
    " AND g.id = (SELECT candidate.id FROM messages AS candidate"
    " WHERE candidate.session_id = :sid AND candidate.display_order = g.display_order"
    " AND (candidate.active = 1 OR candidate.compacted = 1){visible}{later}"
    " ORDER BY candidate.active DESC, candidate.id DESC LIMIT 1))"
    " OVER (PARTITION BY g.message_uid, CASE WHEN g.message_uid IS NULL OR g.message_uid = '' THEN g.id END)"
    " AS last_shown FROM messages g WHERE g.session_id = :sid AND ({match}))"
    " SELECT g.* FROM messages g WHERE g.id IN (SELECT id FROM copies WHERE id <= last_shown)"
    " AND" + _HANDOFF_ROW_SQL + " ORDER BY g.id")

# The current display slot of the message whose first durable row is :durable: the newest shown copy of
# its identity (the live one first; a carried tail's copy when the original is removed), else the shown
# summary carrier that wraps it (same ``message_uid``; a carrier's content, so its identity, is new), else
# that row itself while it is shown. Each read uses its own index: the row by primary key, its identity's
# shown copies on idx_messages_display_identity, its live carrier on idx_messages_session_uid.
_CURSOR_ROW_SQL = ("SELECT display_identity, display_order, active, compacted, message_uid FROM messages"
                   " WHERE id = :durable AND session_id = :sid")
_CURSOR_COPY_SQL = (
    "SELECT display_order FROM messages INDEXED BY idx_messages_display_identity WHERE session_id = :sid"
    " AND display_identity = :identity AND (active = 1 OR compacted = 1) AND display_order IS NOT NULL"
    " ORDER BY active DESC, id DESC LIMIT 1")
_CURSOR_CARRIER_SQL = (
    "SELECT display_order FROM messages INDEXED BY idx_messages_session_uid WHERE session_id = :sid"
    " AND message_uid = :uid AND active = 1 AND _compressed_summary = 1 AND display_order IS NOT NULL"
    " ORDER BY id DESC LIMIT 1")

# The segment's newest replies, newest first, on the (session_id, id) index: an assistant row with text,
# live or archived by an in-place compaction, never a failed turn's notice or hidden scaffolding.
_LAST_REPLIES_SQL = (
    "SELECT wanted.key, m.content, m._compressed_summary FROM json_each(?) AS wanted "
    "CROSS JOIN json_each((SELECT json_group_array(id) FROM ("
    "SELECT id FROM messages INDEXED BY idx_messages_session_id WHERE session_id = wanted.value AND role = 'assistant'"
    " AND (active = 1 OR compacted = 1) AND content IS NOT NULL AND content <> ''"
    " AND COALESCE(display_kind, '') NOT IN ('hidden', 'failed_turn'){visible} ORDER BY id DESC LIMIT 8))) AS replies "
    "CROSS JOIN messages AS m ON m.id = replies.value")


def _ids(values: Iterable[str]) -> str:
    return json.dumps(sorted(set(values)))


# -- session.transcript ------------------------------------------------------------------------------

def display_generations(holder: StoreHolder, session_id: str, lineage_ids: list[str]) -> list[tuple[dict[str, Any], int]]:
    """``[(replay dict with its row id, first durable id), ...]`` of the lineage's display set: the one display
    dedupe over every segment, keyed by each message's first durable row, a removed original's included."""
    first_ids: dict[int, int] = {}
    rows = _dedupe_display_generations(holder, _fetch_conversation_rows(
        holder, lineage_ids, "", with_session_id=False, with_compacted=True), drop_removed=True, first_ids=first_ids)
    messages = _rows_to_conversation(holder, rows, session_id=session_id, include_ancestors=True,
                                     repair_alternation=False, include_row_ids=True)
    return [(message, first_ids.get(message["_row_id"], message["_row_id"])) for message in messages]


def transcript_lineage_ids(holder: StoreHolder, session_id: str) -> list[str]:
    """The compression lineage a delegated child's transcript displays: ``_resume_lineage_ids``, or the
    session alone while its row carries no ``_delegate_from``. A queued child's row is reserved with no
    ``model_config``; its delegation marker stays in memory until its first turn writes it, and a delegator
    that rotated through compression meanwhile would read as the child's own earlier segment. Every
    continuation of a child copies the marker."""
    row = get_session(holder, session_id)
    cfg = row.get("model_config") if row else None
    if isinstance(cfg, str):
        try:
            cfg = json.loads(cfg)
        except ValueError:
            cfg = None
    if not isinstance(cfg, dict) or not cfg.get("_delegate_from"):
        return [session_id]
    return _resume_lineage_ids(holder, session_id)


@measure('sql')
def transcript_cursor_state(holder: StoreHolder, session_id: str, through_id: int, lineage_ids: list[str]) -> tuple[int, int, int]:
    """``(live rows, inactive rows, transcript_revision)`` over *lineage_ids*: the session's own live rows with
    id <= *through_id* (only it is appended to) and every live row of its other segments; every inactive row;
    the summed revision."""
    args = {'ids': _ids(lineage_ids or [session_id]), 'target': session_id, 'through': int(through_id),
            'triggers': json.dumps(_COUNT_TRIGGERS), 'expected': len(_COUNT_TRIGGERS)}
    query = """WITH segments AS (SELECT value AS sid FROM json_each(:ids))
        SELECT (SELECT COUNT(*) FROM messages WHERE session_id IN segments AND active = 1
                AND (session_id <> :target OR id <= :through)),
               (SELECT SUM({inactive}) FROM segments),
               (SELECT COALESCE(SUM(transcript_revision), 0) FROM sessions WHERE id IN segments)"""
    scan = '(SELECT COUNT(*) FROM messages WHERE session_id = sid AND active = 0)'
    counted = f"""COALESCE(CASE WHEN (SELECT COUNT(*) FROM sqlite_master WHERE type = 'trigger'
        AND name GLOB 'transcript_counts_*' AND sql IN (SELECT value FROM json_each(:triggers))) = :expected
        THEN (SELECT inactive FROM transcript_counts WHERE session_id = sid) END, {scan})"""

    def read(conn):
        try:
            return conn.execute(query.format(inactive=counted), args).fetchone()
        except sqlite3.OperationalError as exc:
            if str(exc) != 'no such table: transcript_counts':
                raise
            return conn.execute(query.format(inactive=scan), args).fetchone()

    row = holder._read_retrying_ioerr(read)
    return int(row[0]), int(row[1]), int(row[2])


_TRANSCRIPT_TOKEN_TRIGGERS = (
    'messages_listing_revision_insert', 'messages_listing_revision_delete', 'messages_listing_revision_update',
    'messages_listing_revision_replace_insert', 'messages_listing_revision_replace_update',
    'messages_transcript_revision_update', 'messages_display_revision_update', 'messages_resume_revision_update',
    'messages_resume_order_update', 'state_meta_listing_version_insert', 'state_meta_listing_version_update',
    'state_meta_listing_version_delete')


@measure('sql')
def transcript_token(holder: StoreHolder, lineage_ids: list[str]) -> Optional[str]:
    """An opaque token of what a transcript read of *lineage_ids* depends on, from one statement: each segment's
    message revisions and session row, the sessions continuing any of them, and the local receipt version. Any
    message write, rewrite, compaction or deletion there, a rotation, a deletion of a segment, or a receipt move
    changes it; writes to other sessions do not. None when a trigger it relies on is missing."""
    ids = json.dumps(sorted(set(lineage_ids)))
    found = holder._read_one(
        f"SELECT (SELECT count(*) FROM sqlite_master WHERE type = 'trigger' AND name IN"
        f" ({_placeholders(_TRANSCRIPT_TOKEN_TRIGGERS)})),"
        " (SELECT json_group_array(json_array(j.value, COALESCE(r.revision, 0), s.transcript_revision,"
        " s.parent_session_id, s.end_reason, s.ended_at, s.source, s.model_config, predecessor.end_reason)) FROM json_each(?) j"
        " LEFT JOIN session_listing_revisions r ON r.session_id = j.value LEFT JOIN sessions s ON s.id = j.value"
        " LEFT JOIN sessions predecessor ON predecessor.id = s.parent_session_id),"
        " (SELECT json_group_array(json_array(s.id, s.parent_session_id, s.source,"
        f" s.end_reason, s.ended_at, s.started_at, {_sql_session_last_active('s')},"
        f" {_sql_json_extract('s.model_config', '$._branched_from')},"
        f" {_sql_json_extract('s.model_config', '$._delegate_from')},"
        f" {_sql_json_extract('s.model_config', '$._reset_from')}))"
        " FROM (SELECT c.id, c.parent_session_id, c.source, c.end_reason, c.ended_at, c.started_at,"
        " c.last_activity_at, c.model_config FROM json_each(?) j"
        " JOIN sessions p ON p.id = j.value AND p.end_reason = 'compression'"
        " JOIN sessions c ON c.parent_session_id = p.id ORDER BY c.rowid) s),"
        " (SELECT value FROM state_meta WHERE key = 'gateway.listing_meta_version.v1')",
        (*_TRANSCRIPT_TOKEN_TRIGGERS, ids, ids))
    if found is None or found[0] != len(_TRANSCRIPT_TOKEN_TRIGGERS):
        return None
    return json.dumps(list(found[1:]))


@measure('sql')
def transcript_append_fence(holder, segment, previous, after):
    """Within a pinned transcript snapshot, prove that every listing tick is a new trailing slot.

    A move, replacement, delete or visibility change would spend a tick without adding a new id.
    Content and order rewrites have their own revision. Only reuse when the cursor still names
    the same slot and the complete trigger set remained installed since the original read.
    """
    with holder._read_ctx() as conn:
        if after is not None and _transcript_cursor_slot(conn, segment, after[1]) != after[0]:
            return None, None
        stamp = conn.execute(
            "SELECT (SELECT schema_version FROM pragma_schema_version), s.transcript_revision, r.revision,"
            " (SELECT MAX(id) FROM messages WHERE session_id=s.id),"
            " (SELECT MAX(display_order) FROM messages WHERE session_id=s.id AND (active=1 OR compacted=1))"
            " FROM sessions s JOIN session_listing_revisions r ON r.session_id=s.id WHERE s.id=?"
            " AND (SELECT COUNT(*) FROM sqlite_master WHERE type='trigger' AND name IN"
            f" ({_placeholders(_TRANSCRIPT_TOKEN_TRIGGERS)}))=?",
            (segment, *_TRANSCRIPT_TOKEN_TRIGGERS, len(_TRANSCRIPT_TOKEN_TRIGGERS))).fetchone()
        if stamp is None or None in tuple(stamp):
            return None, None
        stamp = tuple(stamp)
        if stamp == previous:
            return stamp, 0
        if previous is not None and stamp[:2] == previous[:2]:
            growth = stamp[2] - previous[2]
            if 0 < growth <= 64:
                suffix = conn.execute(
                    "SELECT display_order FROM messages WHERE session_id=? AND id>? AND active=1"
                    " AND display_order>? ORDER BY id LIMIT 65", (segment, previous[3], previous[4])).fetchall()
                if len(suffix) == growth and len({row[0] for row in suffix}) == growth:
                    return stamp, growth
        return stamp, None


@measure('sql')
def transcript_display_index_complete(holder: StoreHolder, segment: str) -> bool:
    """Whether every displayed row of *segment* has its display slot (``_ensure_display_order``'s check, read
    only, on the caller's ``transcript_read_snapshot`` when one is open). A store without the display columns
    has no index: False."""
    with holder._read_ctx() as conn:
        columns = set(_message_column_names(holder, conn))
    if not {"display_order", "display_identity"} <= columns:
        return False
    return holder._read_one(_DISPLAY_INDEX_MISSING_SQL, (segment,)) is None


def transcript_handoff_rows(holder: StoreHolder, shown_ids: list[int], segment_ids: list[str]) -> dict[int, list[dict[str, Any]]]:
    """``{shown row id: [candidate handoff message, ...]}`` in id order, for display rows *shown_ids* of the
    lineage *segment_ids*: the shown row when it can hold a handoff, and every earlier stored copy of its
    message that can (``_HANDOFF_ROW_SQL``), decoded as ``_row_to_message_dict`` does."""
    if not shown_ids:
        return {}
    params = {"segments": json.dumps(list(segment_ids)), "shown": json.dumps(sorted(set(shown_ids)))}
    with holder._read_ctx() as conn:
        shown = json.loads(conn.execute(_SHOWN_ROWS_SQL, params).fetchone()[0])
        uids = {uid for _, uid, _ in shown if uid}
        copies = conn.execute(_HANDOFF_COPIES_SQL, {
            **params, "uids": json.dumps(sorted(uids)),
            "below": max(row_id for row_id, _, _ in shown)}).fetchall() if uids else []
        holder_ids = sorted(row_id for row_id, _, holds in shown if holds)
        holders = {int(row["id"]): row for row in conn.execute(
            _HOLDER_ROWS_SQL, {"ids": json.dumps(holder_ids)}).fetchall()} if holder_ids else {}
    by_uid: dict[str, list[Any]] = {}
    for row in sorted([*copies, *holders.values()], key=lambda row: row["id"]):
        by_uid.setdefault(row["message_uid"], []).append(row)
    found: dict[int, list[dict[str, Any]]] = {}
    for row_id, uid, holds in sorted(shown):
        held = [copy for copy in by_uid.get(uid, ()) if copy["id"] < row_id] if uid else []
        own = holders.get(row_id) if holds else None
        held += [own] if own is not None else []
        for copy in held:
            message = _row_to_message_dict(holder, copy, warn_context="session.transcript", summary_flag=True)
            found.setdefault(row_id, []).append(message)
    return found


def transcript_handoffs_shown_before(holder: StoreHolder, segment: str, before: int, handoffs: Iterable[tuple[Any, Any]]) -> list[dict[str, Any]]:
    """The stored copies of *handoffs* (``(message_uid or None, content)``) that a row of *segment*'s display set
    at a ``display_order`` below *before* holds (``transcript_handoff_rows``'s rule), decoded as it decodes them."""
    handoffs = list(handoffs)
    uids = sorted({uid for uid, _ in handoffs if uid})
    # Structured (content-block) carriers are matched by their stored encoding, as strings are.
    contents = sorted({_encode_content(content) for uid, content in handoffs
                       if not uid and isinstance(content, (str, list, dict))})
    match = [*(["g.message_uid IN (SELECT value FROM json_each(:uids))"] if uids else []),
             *(["(g.message_uid IS NULL OR g.message_uid = '') AND g.content IN (SELECT value FROM json_each(:contents))"]
               if contents else [])]
    if not match:
        return []
    sql = _HANDOFF_SHOWN_BEFORE_SQL.format(match=" OR ".join(f"({part})" for part in match), visible=DISPLAY_VISIBLE_SQL,
                                           later=not_a_later_tool_copy_sql("candidate"))
    with holder._read_ctx() as conn:
        rows = conn.execute(sql, {"sid": segment, "before": int(before), "uids": json.dumps(uids),
                                  "contents": json.dumps(contents)}).fetchall()
    return [_row_to_message_dict(holder, row, warn_context="session.transcript", summary_flag=True) for row in rows]


@measure('sql')
def transcript_anchor_id(holder, segment, bound, *, latest):
    comparison, direction = ('<=', 'DESC') if latest else ('>=', 'ASC')
    row = holder._read_one(
        f"SELECT id FROM messages INDEXED BY idx_messages_session_id WHERE session_id = ? AND id {comparison} ? "
        f"AND (active = 1 OR compacted = 1) AND role <> 'tool' ORDER BY id {direction} LIMIT 1", (segment, bound))
    return row[0] if row else None


@measure('sql')
def transcript_reply_slot(holder, segment, after_id, since_ms, start):
    index, suffix, bound = 'idx_messages_session_id', 'id > ?', after_id
    if since_ms is not None:
        index, suffix, bound = 'idx_messages_session', 'timestamp >= ?', since_ms // 1000
    with holder._read_ctx() as conn:
        if conn.execute(f"SELECT 1 FROM messages INDEXED BY {index} WHERE session_id = ? AND {suffix} "
                        "LIMIT 1 OFFSET 64", (segment, bound)).fetchone():
            index = 'idx_messages_display_page'
        row = conn.execute(
            f"SELECT display_order FROM messages INDEXED BY {index} WHERE session_id = ? AND {suffix} "
            "AND (active = 1 OR compacted = 1) AND display_order >= ? AND id > ? "
            "AND role = 'assistant' AND COALESCE(display_kind, '') <> 'hidden' AND content IS NOT NULL AND content <> '' "
            "AND (? IS NULL OR CAST(timestamp * 1000 AS INTEGER) > ?) ORDER BY display_order LIMIT 1",
            (segment, bound, start, after_id, since_ms, since_ms)).fetchone()
    return row[0] if row else None


@measure('sql')
def transcript_segment_page(holder: StoreHolder, segment: str, *, latest: bool, after: Optional[tuple[int, int]],
                            count: int, inclusive: bool = False) -> tuple[list[Any], dict[int, int], list[Any]]:
    """``(rows, first durable ids, context row)`` of one keyset page of *segment*'s display index, in one read
    transaction (the cursor's slot, the page and its durable ids see one generation). *rows* are
    ``_display_rows_from_conn`` rows in display order; the context row is the display row before the page."""
    def read(conn):
        position = None
        if after is not None:
            found = _transcript_cursor_slot(conn, segment, after[1])
            position = after[0] if found is None else found
            if inclusive:
                position += 1 if latest else -1
        raw = _display_rows_from_conn(conn, segment, limit=count, latest=latest, after=position, replay_page=True)
        firsts = _transcript_durable_firsts(conn, segment, raw)
        before = _display_rows_from_conn(conn, segment, limit=1, latest=True,
                                         after=min(row["display_order"] for row in raw)) if raw else []
        return raw, firsts, before
    return _in_one_read(holder, read)


def segment_page_messages(holder: StoreHolder, segment: str, *, latest: bool, after: Optional[tuple[int, int]],
                          count: int, inclusive: bool = False):
    """``(messages with their (display_order, durable) key, full, edge key, first slot)`` of one segment page:
    the rows get the conversation normalization a resume applies, with the display row before the page as
    context (dropped) so a prompt/reply pair split by the page edge is still one pair."""
    raw, firsts, before = transcript_segment_page(holder, segment, latest=latest, after=after, count=count, inclusive=inclusive)
    keys = {row["id"]: (row["display_order"], firsts[row["id"]]) for row in raw}
    context = {row["id"] for row in before}
    messages = [message for message in _rows_to_conversation(
        holder, [*before, *raw], session_id=segment, include_ancestors=False, repair_alternation=False, include_row_ids=True)
        if message["_row_id"] not in context]
    edge = None if not raw else keys[raw[0]["id"] if latest else raw[-1]["id"]]
    start = min((row["display_order"] for row in raw), default=None)
    return [(message, keys[message["_row_id"]]) for message in messages], len(raw) == count, edge, start, len(raw)


def _transcript_cursor_slot(conn, segment: str, durable: int) -> Optional[int]:
    """The slot ``_CURSOR_*_SQL`` find for *durable*, or None (the message was rewound or deleted)."""
    row = conn.execute(_CURSOR_ROW_SQL, {"sid": segment, "durable": durable}).fetchone()
    if row is None:
        return None
    if row["display_identity"] is not None:
        copy = conn.execute(_CURSOR_COPY_SQL, {"sid": segment, "identity": row["display_identity"]}).fetchone()
        if copy is not None:
            return copy[0]
    if row["message_uid"]:
        carrier = conn.execute(_CURSOR_CARRIER_SQL, {"sid": segment, "uid": row["message_uid"]}).fetchone()
        if carrier is not None:
            return carrier[0]
    shown = (row["active"] == 1 or row["compacted"] == 1) and row["display_order"] is not None
    return row["display_order"] if shown else None


def _transcript_durable_firsts(conn, segment: str, raw) -> dict[int, int]:
    """``{row id: first durable id}`` for the page rows a compaction re-wrote: a carried copy (its removed
    original has the same identity) and a summary carrier (the first row with its ``message_uid``; only a
    carrier folds by uid, so a pruned tool result keeps its own identity, as the display dedupe keeps it).
    A copy and a carrier keep the original's timestamp, so both reads stay on the (session_id, active,
    timestamp) index."""
    identities = list({row["display_identity"] for row in raw if row["display_identity"] is not None})
    stamps = list({row["timestamp"] for row in raw if row["timestamp"] is not None})
    by_identity = dict(conn.execute(
        "SELECT display_identity, MIN(id) FROM messages INDEXED BY idx_messages_session_active WHERE "
        f"session_id = ? AND active = 0 AND timestamp IN ({_placeholders(stamps)}) AND compacted = 0 "
        f"AND display_identity IN ({_placeholders(identities)}) GROUP BY display_identity",
        (segment, *stamps, *identities)).fetchall()) if identities and stamps else {}
    carriers = [row for row in raw if row["_compressed_summary"] and row["message_uid"] and row["timestamp"] is not None]
    uids, carrier_stamps = list({row["message_uid"] for row in carriers}), list({row["timestamp"] for row in carriers})
    by_uid = dict(conn.execute(
        "SELECT message_uid, MIN(id) FROM messages INDEXED BY idx_messages_session_active WHERE session_id = ?"
        f" AND active = 0 AND timestamp IN ({_placeholders(carrier_stamps)}) AND message_uid IN ({_placeholders(uids)})"
        " GROUP BY message_uid", (segment, *carrier_stamps, *uids)).fetchall()) if carriers else {}
    return {row["id"]: min(row["display_order"], by_identity.get(row["display_identity"], row["id"]),
                           by_uid.get(row["message_uid"], row["id"]) if row["_compressed_summary"] else row["id"])
            for row in raw}


def transcript_tool_calls_before(holder: StoreHolder, segment_ids: list[str], before_id: int, limit: int = 16) -> list[tuple[Any, Any]]:
    """``(tool_calls, tool_call_uids)`` JSON of the *limit* newest assistant rows with tool calls among
    *segment_ids* below row id *before_id*, nearest first."""
    with holder._read_ctx() as conn:
        return [tuple(row) for row in conn.execute(
            "SELECT tool_calls, tool_call_uids FROM messages WHERE session_id IN (SELECT value FROM json_each(?))"
            " AND role = 'assistant' AND tool_calls IS NOT NULL AND id < ? ORDER BY id DESC LIMIT ?",
            (json.dumps(list(segment_ids)), int(before_id), int(limit))).fetchall()]


# -- session.list picker fields ----------------------------------------------------------------------

def sessions_in_workspace(holder: StoreHolder, session_ids: Iterable[str], workspace: str) -> set[str]:
    """The ids among *session_ids* whose row is in *workspace*: the clause the listing filters by
    (``hermes -c``'s rule: the same repo root, or at/under the folder)."""
    clause, params = _workspace_key_clause(workspace)
    with holder._read_ctx() as conn:
        rows = conn.execute(f"SELECT s.id FROM sessions s WHERE s.id IN (SELECT value FROM json_each(?)) AND {clause}",
                            (json.dumps(list(session_ids)), *params)).fetchall()
    return {row[0] for row in rows}


def _last_reply(candidates) -> Optional[str]:
    """The newest of a segment's replies that shows text, projected as a display read projects it: a pure
    handoff the compressor wrote as an assistant row shows nothing, so the reply before it stands; a carrier
    shows the reply it wraps."""
    for content, summary in candidates:
        shown = project_compaction_message_for_display(
            {"role": "assistant", "content": content, "_compressed_summary": summary})
        text = _shape_preview(flatten_message_text(shown["content"])) if shown is not None else ""
        if text:
            return text
    return None


def picker_session_facts(holder: StoreHolder, root_ids: Iterable[str], unlisted_ids: Iterable[str],
                         segment_ids: Iterable[str]) -> tuple[dict, dict, dict]:
    """``(roots, unlisted, last replies)`` in one store checkout. *roots*: ``{id: {id, cwd, git_repo_root}}``.
    *unlisted*: ``{id: {id, git_branch, pinned, _preview_raw, last_active}}``. *last replies*: ``{segment: the
    last reply text or None}`` from each segment's newest assistant rows with text (at most 8). Each row's
    columns and revisions come from one statement; what it derives from messages is reused while they hold."""
    root_ids, unlisted_ids, segment_ids = list(root_ids), list(unlisted_ids), set(segment_ids)
    memo = _message_reads(holder)
    with holder._read_ctx() as conn:
        state = _picker_state(conn, set(root_ids) | set(unlisted_ids) | segment_ids)
        if state is None:
            return _picker_session_facts_read(conn, memo, root_ids, unlisted_ids, segment_ids)
        held, reuse = state
        return _picker_selected(conn, memo, held, reuse, root_ids, unlisted_ids, segment_ids)


def _picker_selected(conn, memo, held, reuse, root_ids, unlisted_ids, segment_ids):
    from persistence.sqlite.conversation._store.session_list import picker_rows
    roots = {sid: {"id": sid, "cwd": held[sid][4], "git_repo_root": held[sid][5]}
             for sid in sorted(set(root_ids)) if sid in held}
    revisions = {sid: tuple(held[sid][:2]) if sid in held else (0, None)
                 for sid in set(unlisted_ids) | segment_ids} if reuse else None
    listed = [sid for sid in sorted(set(unlisted_ids)) if sid in held]
    active = {sid: memo.get(('active', sid, tuple(held[sid][:4]))) if reuse else None for sid in listed}
    stale = [sid for sid, found in active.items() if found is None]
    if stale:
        for row in picker_rows(conn, f"SELECT s.id, {_sql_session_last_active('s')} AS last_active FROM sessions s "
                                     "WHERE s.id IN (SELECT value FROM json_each(?))",
                               (_ids(stale),), ("id", "last_active")):
            active[row["id"]] = (row["last_active"],)
            if reuse:
                memo.put(('active', row["id"], tuple(held[row["id"]][:4])), active[row["id"]])
    unlisted = {sid: {"id": sid, "git_branch": held[sid][6], "pinned": held[sid][7],
                      "last_active": active[sid][0]} for sid in listed if sid in active}
    _picker_messages(conn, memo, revisions, unlisted)
    return roots, unlisted, _picker_last_replies(conn, memo, revisions, segment_ids)


def _picker_session_facts_read(conn, memo, root_ids, unlisted_ids, segment_ids):
    from persistence.sqlite.conversation._store.session_list import picker_rows
    roots = {row["id"]: row for row in picker_rows(conn,
        "SELECT id, cwd, git_repo_root FROM sessions WHERE id IN (SELECT value FROM json_each(?))",
        (_ids(root_ids),), ("id", "cwd", "git_repo_root"))}
    revisions = _listing_revisions(conn, set(unlisted_ids) | segment_ids)
    unlisted = {row["id"]: row for row in picker_rows(conn,
        f"SELECT s.id, s.git_branch, s.pinned, {_sql_session_last_active('s')} "
        "AS last_active FROM sessions s WHERE s.id IN (SELECT value FROM json_each(?))",
        (_ids(unlisted_ids),), ("id", "git_branch", "pinned", "last_active"))} if unlisted_ids else {}
    _picker_messages(conn, memo, revisions, unlisted)
    return roots, unlisted, _picker_last_replies(conn, memo, revisions, segment_ids)


def _picker_state(conn, session_ids) -> Optional[tuple[dict, bool]]:
    """``({id: [listing revision, transcript_revision, last_activity_at, started_at, cwd, git_repo_root, git_branch,
    pinned]}, revisions hold)`` for the ids with a session row, in one statement read before any message:
    a revision vouches only for what it saw. None when a cell cannot be carried as JSON."""
    if not session_ids:
        return {}, False
    try:
        found = conn.execute(
            f"SELECT (SELECT count(*) FROM sqlite_master WHERE type = 'trigger' AND name IN "
            f"({_placeholders(_LISTING_REVISION_TRIGGERS)})), "
            "(SELECT json_group_object(s.id, json_array(COALESCE(r.revision, 0), s.transcript_revision, "
            "CASE WHEN typeof(s.last_activity_at) = 'real' THEN json(printf('%!0.26g', s.last_activity_at)) "
            "ELSE s.last_activity_at END, "
            "CASE WHEN typeof(s.started_at) = 'real' THEN json(printf('%!0.26g', s.started_at)) ELSE s.started_at END, "
            "s.cwd, s.git_repo_root, s.git_branch, s.pinned)) FROM json_each(?) j JOIN sessions s ON s.id = j.value "
            "LEFT JOIN session_listing_revisions r ON r.session_id = j.value)",
            (*_LISTING_REVISION_TRIGGERS, _ids(session_ids))).fetchone()
    except sqlite3.OperationalError as exc:
        if "JSON cannot hold BLOB values" not in str(exc):
            raise
        return None
    return json.loads(found[1] or '{}'), found[0] == len(_LISTING_REVISION_TRIGGERS)


def _picker_messages(conn, memo, revisions, unlisted):
    previews = {sid: memo.get(('preview', sid, revisions[sid])) if revisions is not None else None
                for sid in unlisted}
    unread = [sid for sid, preview in previews.items() if preview is None]
    if unread:
        for row in conn.execute(f"SELECT s.id, {_sql_preview_raw('s.id')} FROM sessions s "
                                "WHERE s.id IN (SELECT value FROM json_each(?))", (_ids(unread),)).fetchall():
            previews[row["id"]] = row["_preview_raw"]
            if revisions is not None:
                memo.put(('preview', row["id"], revisions[row["id"]]), row["_preview_raw"])
    for sid, row in unlisted.items():
        row["_preview_raw"] = previews.get(sid) or ""


def _picker_last_replies(conn, memo, revisions, segment_ids):
    sql = _LAST_REPLIES_SQL.format(visible=DISPLAY_VISIBLE_SQL)
    last, missing = {}, []
    for segment in segment_ids:
        found = None if revisions is None else memo.get(('reply', segment, revisions[segment]))
        if found is None:
            missing.append(segment)
        else:
            last[segment] = found[0]
    if missing:
        cursor = iter(conn.execute(sql, (json.dumps(missing),)))
        row = next(cursor, None)
        for i, segment in enumerate(missing):
            candidates = []
            while row is not None and row[0] == i:
                candidates.append((_decode_content(row[1]), bool(row[2])))
                row = next(cursor, None)
            last[segment] = _last_reply(candidates)
            if revisions is not None:
                memo.put(('reply', segment, revisions[segment]), (last[segment],))
    return last


_LISTING_REVISION_TRIGGERS = ('messages_listing_revision_insert', 'messages_listing_revision_delete',
                              'messages_listing_revision_update', 'messages_listing_revision_replace_insert',
                              'messages_listing_revision_replace_update')


def _listing_revisions(conn, session_ids) -> Optional[dict[str, tuple]]:
    """``{id: (listing revision, transcript_revision)}``: together they move on every write to a session's messages
    that a preview or last reply reads (``session_listing_revisions`` counts what ``transcript_revision`` does
    not; 0 when absent, and a missing session row is ``None``). None when the triggers are missing, so nothing is
    reused."""
    ids = sorted(session_ids)
    found = conn.execute(
        f"SELECT (SELECT count(*) FROM sqlite_master WHERE type = 'trigger' AND name IN "
        f"({_placeholders(_LISTING_REVISION_TRIGGERS)})), "
        "(SELECT json_group_object(j.value, json_array(COALESCE(r.revision, 0), s.transcript_revision)) "
        "FROM json_each(?) j LEFT JOIN session_listing_revisions r ON r.session_id = j.value "
        "LEFT JOIN sessions s ON s.id = j.value)",
        (*_LISTING_REVISION_TRIGGERS, json.dumps(ids))).fetchone()
    if found[0] != len(_LISTING_REVISION_TRIGGERS):
        return None
    held = json.loads(found[1] or '{}')
    return {sid: tuple(held.get(sid) or (0, None)) for sid in ids}


class _MessageReads:
    """Each segment's preview and last reply under its listing revision; newest kept, oldest dropped."""

    MAX = 8192

    def __init__(self):
        self._lock = threading.Lock()
        self._held: OrderedDict = OrderedDict()

    def get(self, key):
        with self._lock:
            found = self._held.get(key)
            if found is not None:
                self._held.move_to_end(key)
            return found

    def put(self, key, value):
        with self._lock:
            self._held[key] = value
            self._held.move_to_end(key)
            while len(self._held) > self.MAX:
                self._held.popitem(last=False)


_message_reads_lock = threading.Lock()


def _message_reads(holder) -> _MessageReads:
    from persistence.conversation.picker_scope import scoped_memo
    if (memo := scoped_memo(holder, '_listing_scoped_messages', _MessageReads)) is not None:
        return memo
    with _message_reads_lock:
        return holder.__dict__.setdefault('_listing_message_reads', _MessageReads())


def session_current_segments(holder: StoreHolder, session_ids: Iterable[str]) -> dict[str, str]:
    """``{logical id: current physical segment}`` in one store checkout: a local receipt's entry (extracted in
    SQL), else the compression tip of a row compression ended. Ids with no session row are absent."""
    with holder._read_ctx() as conn:
        rows = conn.execute(
            "SELECT s.id, s.end_reason, (SELECT json_extract(m.value, '$.entry.session_id') FROM state_meta m "
            "WHERE m.key = ? || s.id AND json_valid(m.value)) AS entry FROM sessions s "
            "WHERE s.id IN (SELECT value FROM json_each(?))", (POLICY_PREFIX, _ids(session_ids))).fetchall()
        # Only a row compression ended has a tip past itself: walked on this one connection.
        return {row["id"]: row["entry"] or (_compression_tip_on(holder, conn, row["id"])
                                            if row["end_reason"] == "compression" else row["id"]) for row in rows}


# -- delegated children ------------------------------------------------------------------------------

def subagent_pane_token(holder: StoreHolder, owner_id: str, session_ids: list[str]) -> tuple:
    """What a subagent pane's resolution reads, in one statement: the owner's local receipt, each session row's
    lineage fields and markers, trash marks, the rows continuing any of them, and the subagent row set."""
    ids = json.dumps(sorted(set(session_ids)))
    found = holder._read_one(
        "SELECT (SELECT value FROM state_meta WHERE key = ?),"
        " (SELECT json_group_array(json_array(j.value, s.parent_session_id, s.end_reason, s.ended_at, s.source,"
        " s.model_config, t.key IS NOT NULL, predecessor.end_reason)) FROM json_each(?) j"
        " LEFT JOIN sessions s ON s.id = j.value LEFT JOIN sessions predecessor ON predecessor.id = s.parent_session_id"
        " LEFT JOIN state_meta t ON t.key = 'gateway.trash.v1.' || j.value),"
        " (SELECT json_array(count(*), max(rowid)) FROM sessions WHERE parent_session_id IN"
        " (SELECT value FROM json_each(?))),"
        " (SELECT json_array(count(*), max(rowid)) FROM sessions WHERE source = 'subagent'),"
        " (SELECT id FROM sessions WHERE source = 'subagent' ORDER BY rowid DESC LIMIT 1)",
        (POLICY_PREFIX + owner_id, ids, ids))
    receipt = found[0]
    digest = None if receipt is None else hashlib.blake2b(str(receipt).encode(), digest_size=16).digest()
    return (digest, *found[1:])


def subagent_session_ids(holder: StoreHolder, subagent_id: str, marker_key: str) -> list[str]:
    """Ids of the ``source='subagent'`` sessions whose ``model_config`` carries *subagent_id* under
    *marker_key*, newest ``started_at`` first (ties: id descending). The caller proves ownership.

    The marker is written when the row is created, so the matches change only when a subagent row is
    inserted or deleted. The last scan's matches are kept with the count, the highest rowid and its id of the
    ``source='subagent'`` rows (read from ``idx_sessions_source_id``); while those hold, only the kept rows
    are read again, by id."""
    marker = _sql_json_extract('model_config', '$.' + marker_key)
    cache = holder.__dict__.setdefault('_subagent_session_ids', _SubagentSessionIds())
    token = tuple(holder._read_one(
        "SELECT count(*), max(rowid), (SELECT id FROM sessions WHERE source = 'subagent' ORDER BY rowid DESC"
        " LIMIT 1) FROM sessions WHERE source = 'subagent'"))
    kept = cache.get((subagent_id, marker_key), token)
    if kept is not None:
        if not kept:
            return []
        rows = holder._read_all(
            f"SELECT id FROM sessions WHERE id IN ({_placeholders(kept)}) AND source = 'subagent' AND {marker} = ?"
            " ORDER BY started_at DESC, id DESC", (*kept, subagent_id))
        return [row["id"] for row in rows]
    rows = holder._read_all(
        f"SELECT id FROM sessions WHERE source = 'subagent' AND {marker} = ? ORDER BY started_at DESC, id DESC",
        (subagent_id,))
    found = [row["id"] for row in rows]
    cache.put((subagent_id, marker_key), token, tuple(found))
    return found


class _SubagentSessionIds:
    ENTRIES = 4096

    def __init__(self):
        self.lock = threading.Lock()
        self.entries = OrderedDict()

    def get(self, key, token):
        with self.lock:
            entry = self.entries.get(key)
            if entry is None or entry[0] != token:
                return None
            self.entries.move_to_end(key)
            return entry[1]

    def put(self, key, token, found):
        with self.lock:
            self.entries[key] = token, found
            self.entries.move_to_end(key)
            while len(self.entries) > self.ENTRIES:
                self.entries.popitem(last=False)
