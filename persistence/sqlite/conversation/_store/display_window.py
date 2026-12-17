"""The newest part of a session's display history, read without the rest of it.

A resume shows every live row and only the newest archived rows that fit a byte budget, but the whole
display read decodes, dedupes and projects every row the session ever had: a long chat compacted in place
holds tens of thousands of archived rows (tens of MB), all of it work on a worker thread that holds the GIL
against every running turn, to keep a few MB. This read walks the segment's display slots (``display_order``,
the store's one slot per logical message, which every copy of a message shares) newest first, stops once the
slots hold the bytes asked for, and runs the same display dedupe and projection over only those slots.

The window starts at a user turn and holds one whole extra turn before the slot where its result is exact
(``exact_from``): the projection's sequential passes (the replayed-user dedupe, the harness strip, tool-call
uid pairing) restart at a user row, so from that slot on the rows are the ones the whole read gives. The
removed rows' identities are all read (no bodies), and so are the archived originals of the window's tool
rows, so a removed copy still hides its message and a pruned copy still yields to its original. A lineage of
more than one segment, a legacy segment without display slots, or a window that reaches the oldest slot is
read whole (``exact_from`` None).
"""

from __future__ import annotations

import json
from typing import Any, Optional

from persistence.sqlite._holder import StoreHolder
from persistence.sqlite.conversation._store.core import _CONVERSATION_ROW_COLUMNS
from persistence.sqlite.conversation._store.display_batches import DISPLAY_COLUMNS, display_rows_by_id
from persistence.sqlite.conversation._store.messages import (
    _dedupe_display_generations, _resume_lineage_ids, _rows_to_conversation, _with_removed_identities,
    get_messages_as_conversation,
)
from persistence.sqlite.conversation._store.messages_sql import _DISPLAY_ACTIVE_CLAUSE, _DISPLAY_INDEX_MISSING_SQL
from persistence.sqlite.conversation._store.sql_common import _in_one_read, _placeholders

# The display slots of one segment, newest first, each with whether it is a user message and its stored size
# (a slot's copies are one message, so the largest copy stands for it): the characters of its text columns,
# never more than its projection's JSON, so slots that hold the bytes asked for hold at least that much JSON. Read lazily on the slot index: the
# caller stops at the slot it needs, and older rows are never read.
_SLOTS_SQL = (
    "SELECT json_group_array(json_array(display_order, user_slot, size)) FROM ("
    "SELECT display_order, MAX(role = 'user') AS user_slot, MAX("
    "COALESCE(length(content), 0) + COALESCE(length(tool_calls), 0) + COALESCE(length(reasoning), 0)"
    " + COALESCE(length(reasoning_content), 0) + COALESCE(length(reasoning_details), 0)"
    " + COALESCE(length(display_metadata), 0)) AS size"
    " FROM messages"
    " WHERE session_id = ? AND (active = 1 OR compacted = 1)"
    "{before} GROUP BY display_order ORDER BY display_order DESC LIMIT ?)")
_SLOT_BATCH = 128

_WINDOW_IDS_SQL = ("SELECT id FROM messages WHERE session_id = ?"
                   f"{_DISPLAY_ACTIVE_CLAUSE} AND display_order >= ? ORDER BY id")
# The archived originals a window's tool copies may yield to (``later_tool_copy_ids``): same uid and
# timestamp, an older slot. Found by timestamp on idx_messages_session_active, the uid checked in Python.
_TOOL_ORIGINALS_SQL = (f"SELECT {DISPLAY_COLUMNS} FROM messages WHERE session_id = ? AND active = 0"
                       " AND timestamp IN ({stamps}) AND role = 'tool' AND compacted = 1 AND display_order < ?")
_STAMPS_PER_READ = 900  # bound as REALs (exact), under SQLite's variable ceiling


def _window_slots(conn, session_id: str, newest_bytes: int) -> Optional[tuple[int, int]]:
    """``(first slot read, first exact slot)``: the user slot one whole turn before the user slot at or past
    which the slots newest first hold *newest_bytes*. None when the slots run out first (read it whole)."""
    held, exact = 0, None
    before = None
    while True:
        sql = _SLOTS_SQL.format(before="" if before is None else " AND display_order < ?")
        params = (session_id, _SLOT_BATCH) if before is None else (session_id, before, _SLOT_BATCH)
        slots = json.loads(conn.execute(sql, params).fetchone()[0])
        for slot, user_slot, size in slots:
            if exact is None:
                held += int(size or 0)
                if held >= newest_bytes and user_slot:
                    exact = int(slot)
            elif user_slot:
                return int(slot), exact
        if len(slots) < _SLOT_BATCH:
            return None
        before = slots[-1][0]


def read_display_window(holder: StoreHolder, session_id: str, newest_bytes: int) -> tuple[list[dict[str, Any]], Optional[int]]:
    """``(display messages with row ids, exact_from)``: the session's display history (as
    ``get_messages_as_conversation(include_ancestors, include_row_ids, include_compacted)`` reads it) from a
    window that holds at least *newest_bytes* of its newest slots. ``exact_from`` is the row id of the first
    message from which the list is the whole read's suffix; the messages before it are a margin only (None:
    the list is the whole read)."""
    def whole():
        return get_messages_as_conversation(holder, session_id, include_ancestors=True, include_row_ids=True,
                                            include_compacted=True), None

    if len(_resume_lineage_ids(holder, session_id)) > 1:
        return whole()

    def read(conn):
        if conn.execute(_DISPLAY_INDEX_MISSING_SQL, (session_id,)).fetchone() is not None:
            return None
        slots = _window_slots(conn, session_id, newest_bytes)
        if slots is None:
            return None
        start, exact = slots
        rows = display_rows_by_id(conn, _WINDOW_IDS_SQL, (session_id, start))
        tools = sorted({row["timestamp"] for row in rows if row["role"] == "tool" and row["message_uid"]
                        and row["timestamp"] is not None})
        uids = {row["message_uid"] for row in rows if row["role"] == "tool" and row["message_uid"]}
        originals = [row for at in range(0, len(tools), _STAMPS_PER_READ)
                     for chunk in (tools[at:at + _STAMPS_PER_READ],)
                     for row in conn.execute(_TOOL_ORIGINALS_SQL.format(stamps=_placeholders(chunk)),
                                             (session_id, *chunk, start))
                     if row["message_uid"] in uids]
        if originals:
            rows = sorted([*rows, *originals], key=lambda row: row["id"])
        return _with_removed_identities(holder, rows, [session_id], conn), exact

    read_rows = _in_one_read(holder, read)
    if read_rows is None:
        return whole()
    rows, exact_slot = read_rows
    kept = _dedupe_display_generations(holder, rows, drop_removed=True)
    slot_of = {row["id"]: row["display_order"] for row in kept}
    messages = _rows_to_conversation(holder, kept, session_id=session_id, include_ancestors=True,
                                     repair_alternation=False, include_row_ids=True)
    exact_from = next((m["_row_id"] for m in messages if (slot_of.get(m["_row_id"]) or 0) >= exact_slot), None)
    if exact_from is None:
        return whole()
    return messages, exact_from


def read_live_after(holder: StoreHolder, session_id: str, after_id: int, include_row_ids: bool) -> list[dict[str, Any]]:
    """``get_messages_as_conversation`` cut to the live rows with an id above *after_id*: a
    viewer that holds the rows up to it reads only what was appended since, not the whole transcript again."""
    rows = holder._read_all(
        f"SELECT {_CONVERSATION_ROW_COLUMNS} FROM messages WHERE session_id = ? AND active = 1 AND id > ? ORDER BY id",
        (session_id, int(after_id)))
    return _rows_to_conversation(holder, rows, session_id=session_id, include_ancestors=False, repair_alternation=False,
                                 include_row_ids=include_row_ids)


# The live rows of one session newest first, in chunks, with their stored size (the characters of the text
# columns) and the bytes every row's JSON holds beyond them (its keys and markers, at least this many).
_TAIL_CHUNK = 400
_ROW_JSON_FLOOR = 60
_STORED_SIZE = ("COALESCE(length(content), 0) + COALESCE(length(tool_calls), 0) + COALESCE(length(reasoning), 0)"
                " + COALESCE(length(reasoning_content), 0) + COALESCE(length(reasoning_details), 0)"
                " + COALESCE(length(display_metadata), 0)")
_TAIL_IDS_SQL = "SELECT id FROM messages WHERE session_id = ? AND active = 1 AND id < ? ORDER BY id DESC LIMIT ?"
_OLDER_SIZES_SQL = (f"SELECT COALESCE(SUM(size), 0), COUNT(*), COALESCE(MIN(id), 0) FROM (SELECT id, {_STORED_SIZE}"
                    f" + {_ROW_JSON_FLOOR} AS size FROM messages WHERE session_id = ? AND active = 1 AND id < ?"
                    " ORDER BY id DESC LIMIT 5000)")
_ANY_COMPACTED_SQL = "SELECT 1 FROM messages WHERE session_id = ? AND compacted = 1 LIMIT 1"


def read_live_tail(holder: StoreHolder, session_id: str, max_rows: Optional[int], max_bytes: Optional[int],
                   size_cap: int = 0) -> Optional[tuple[list[dict[str, Any]], bool, bool, int]]:
    """``(newest live messages, complete, archive, live_bytes)``: enough of the newest live rows of *session_id*
    (by id, as ``read_conversation`` reads them) to cut a window of *max_rows* rows and *max_bytes* of JSON from,
    plus a margin, read without the older ones; ``complete`` when they are the whole live transcript. *archive*:
    the display history may hold rows the live read lacks (the session has compaction-archived rows, or a
    compression lineage). *live_bytes*: a lower bound of the JSON size of ALL the live rows, summed from stored
    sizes only until it passes *size_cap* (then it is a lower bound still). None when no bound is given.
    The newest row is always read, however big, and a row's stored size never exceeds its JSON."""
    if max_rows is None and max_bytes is None:
        return None
    archive = len(_resume_lineage_ids(holder, session_id)) > 1
    rows: list[Any] = []
    state = {"held": 0, "total": 0}

    def read(conn):
        nonlocal archive
        archive = archive or conn.execute(_ANY_COMPACTED_SQL, (session_id,)).fetchone() is not None
        before = 1 << 62
        while True:
            # Never more rows than the row bound still needs (the byte bound may ask for more: next chunk).
            want = _TAIL_CHUNK if max_rows is None else max(1, min(_TAIL_CHUNK, max_rows + _TAIL_MARGIN - len(rows)))
            chunk = display_rows_by_id(conn, _TAIL_IDS_SQL, (session_id, before, want),
                                       columns=_CONVERSATION_ROW_COLUMNS, size_sql=f"{_STORED_SIZE} + {_ROW_JSON_FLOOR}")
            rows.extend(reversed(chunk))
            state["total"] += sum(int(row["stored_size"]) for row in chunk)
            if len(chunk) < want:
                return True
            state["held"] += sum(int(row["stored_size"]) for row in chunk)
            before = chunk[0]["id"]
            enough_rows = max_rows is not None and len(rows) >= max_rows + _TAIL_MARGIN
            enough_bytes = max_bytes is not None and state["held"] >= max_bytes + _TAIL_MARGIN_BYTES
            if enough_rows or enough_bytes:
                break
        while state["total"] <= size_cap:  # sizes only, no rows: does the whole live transcript pass the cap?
            size, count, lowest = conn.execute(_OLDER_SIZES_SQL, (session_id, before)).fetchone()
            if not count:
                break
            state["total"] += int(size)
            before = lowest
        return False

    complete = _in_one_read(holder, read)
    rows.reverse()
    messages = _rows_to_conversation(holder, rows, session_id=session_id, include_ancestors=False,
                                     repair_alternation=False, include_row_ids=True)
    return messages, complete, archive, state["total"]


# Rows and bytes read past what the window needs: the window never opens on a tool result (it moves forward past
# one), and a row older than its first must exist for the window to be marked as cut.
_TAIL_MARGIN = 8
_TAIL_MARGIN_BYTES = 64 * 1024
