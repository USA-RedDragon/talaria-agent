"""Transfer display reads across sqlite3's GIL boundary in batches, in the caller's snapshot.

Each result row steps SQLite with the GIL released. With a busy Python thread a few thousand
rows can spend seconds reacquiring it. Select the scoped ids first; fetch their columns by primary
key in bounded groups, never the whole archive as one JSON string. The original stored JSON
fields stay opaque strings throughout; no replay or display rules are applied here.
"""
from __future__ import annotations

import json
import sqlite3

from persistence.sqlite.conversation._store.core import _CONVERSATION_ROW_COLUMNS

DISPLAY_COLUMNS = f"session_id, compacted, display_order, {_CONVERSATION_ROW_COLUMNS}"
PAGE_COLUMNS = DISPLAY_COLUMNS + ", display_identity"
REMOVED_COLUMNS = (
    "session_id, id, role, timestamp, tool_call_id, tool_calls, tool_name, display_kind, display_metadata, "
    "message_uid, absorbed_message_uids, display_identity, active, compacted, "
    "CASE WHEN display_identity IS NULL THEN content END AS content")
# JSON's default REAL formatting on older SQLite drops digits. Display dedupe hashes the exact
# epoch; use SQLite's extended precision for the one REAL and parse it back with Python's float.
# A nested array tags a binary display identity; a legacy text or NULL identity stays as it is.
_ENCODE = {
    "timestamp": "printf('%!.26g', timestamp)",
    "display_identity": "CASE WHEN typeof(display_identity) = 'blob' THEN json_array(hex(display_identity)) "
                        "ELSE display_identity END",
}
# A row's large fields can include opaque API sidecars and reasoning as well as its content. Keep
# these out of the aggregate so a batch of large rows cannot require a giant contiguous allocation.
_BODY_FIELDS = frozenset(("content", "tool_calls", "reasoning", "reasoning_content", "reasoning_details",
                          "codex_reasoning_items", "codex_message_items", "api_content", "display_metadata"))
# Group only ids, never the bodies, in the sorter. Each batch does one bounded primary-key read.
# Don't expand large images/tool results into JSON: return just the id and fetch those rows natively.
_BATCHES = """
    SELECT (SELECT json_group_array(CASE
                WHEN typeof(timestamp) <> 'real' OR {size} > 131072
                THEN json_array(id) ELSE json_array({packed}) END)
            FROM (SELECT {columns} FROM messages WHERE id IN (SELECT value FROM json_each(batch.ids))))
    FROM (SELECT json_group_array(id) AS ids FROM (
              SELECT id, row_number() OVER () AS n FROM ({ids_sql})
          ) GROUP BY (n - 1) / 128) AS batch"""


def display_rows_by_id(conn, ids_sql, params, *, columns=DISPLAY_COLUMNS, size_sql=None):
    """The display projection of *ids_sql*, by id (page: by display slot), in one read transaction."""
    names = [column.split()[-1] for column in columns.split(", ")]
    if size_sql is not None:
        columns += f", {size_sql} AS stored_size"
        names.append("stored_size")
    packed = ", ".join(_ENCODE.get(name, name) for name in names)
    size = " + ".join(f"COALESCE(length(CAST({name} AS BLOB)), 0)" for name in names if name in _BODY_FIELDS)
    sql = _BATCHES.format(columns=columns, packed=packed, ids_sql=ids_sql, size=size)
    rows, native_ids = [], []
    try:
        for (encoded,) in conn.execute(sql, params):
            for values in json.loads(encoded):
                if len(values) == 1:
                    native_ids.append(values[0])
                    continue
                row = dict(zip(names, values, strict=True))
                row["timestamp"] = float(row["timestamp"])
                if isinstance(row.get("display_identity"), list):
                    row["display_identity"] = bytes.fromhex(row["display_identity"][0])
                rows.append(row)
    except (sqlite3.DataError, sqlite3.OperationalError) as exc:
        # A BLOB in a legacy TEXT column or a low SQLite value-size ceiling can preclude JSON
        # transport altogether. Read the same projection in the same snapshot, without packing.
        if exc.sqlite_errorcode != sqlite3.SQLITE_TOOBIG and "JSON cannot hold BLOB" not in str(exc):
            raise
        rows = conn.execute(f"SELECT {columns} FROM messages WHERE id IN ({ids_sql})", params).fetchall()
    else:
        if native_ids:
            rows.extend(conn.execute(f"SELECT {columns} FROM messages WHERE id IN (SELECT value FROM json_each(?))",
                                     (json.dumps(native_ids),)))
    key = "display_order" if columns == PAGE_COLUMNS else "id"
    rows.sort(key=lambda row: row[key])
    return rows
