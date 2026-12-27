from __future__ import annotations

import math

from persistence.sqlite.conversation._store.core import _is_background_review_harness_message
from persistence.sqlite.conversation._store.display_batches import DISPLAY_COLUMNS
from persistence.sqlite.conversation._store.messages import _is_model_only_row, _rows_to_conversation
from persistence.sqlite.conversation._store.sql_common import _in_one_read, _placeholders


_MAX_SUFFIX = 32
_NO_ABSORBED_UIDS = "(absorbed_message_uids IS NULL OR absorbed_message_uids IN ('', '[]'))"


def transcript_lineage_suffix(holder, session_id, lineage_ids, after_id):
    """A short, independent suffix of the lineage's normal display set, or None for the full pager.

    The cursor's assistant row stops replayed-user dedupe and clears harness state. None of the rows
    in the window can fold with the prefix: timestamps and UIDs are disjoint and there are no
    absorbed identities. A tool row without a durable call UID may need the earlier replay context.
    The caller has already checked the cursor state in the same read snapshot.
    """
    segments = _placeholders(lineage_ids)
    source = f"FROM messages WHERE session_id IN ({segments})"

    def read(conn):
        ids = tuple(row[0] for row in conn.execute(
            f"SELECT id {source} AND id >= ? ORDER BY id LIMIT ?", (*lineage_ids, after_id, _MAX_SUFFIX + 2)))
        if not ids or ids == (after_id,):
            return ()
        if ids[0] != after_id or len(ids) > _MAX_SUFFIX + 1:
            return None
        rows = conn.execute(
            f"SELECT {DISPLAY_COLUMNS} FROM messages WHERE id IN ({_placeholders(ids)}) ORDER BY id", ids
        ).fetchall()
        if rows[0]['role'] != 'assistant' or any(
            row['session_id'] != session_id or row['active'] != 1 or row['compacted']
            or row['_compressed_summary'] or not row['message_uid'] or row['absorbed_message_uids'] not in (None, '', '[]')
            or row['role'] not in ('assistant', 'user', 'tool') or (row['role'] == 'tool' and not row['tool_call_uid'])
            or _is_model_only_row(holder, row) or _is_background_review_harness_message(dict(row))
            for row in rows
        ):
            return None
        uids = {row['message_uid'] for row in rows}
        stamps = {row['timestamp'] for row in rows}
        if len(uids) != len(rows) or len(stamps) != len(rows) or any(
            not isinstance(stamp, (int, float)) or not math.isfinite(stamp) for stamp in stamps
        ):
            return None
        prefix = f"{source} AND id < ?"
        parameters = (*lineage_ids, after_id)
        if conn.execute(
            f"SELECT EXISTS (SELECT 1 {prefix} AND timestamp IN ({_placeholders(stamps)}))"
            f" OR EXISTS (SELECT 1 {prefix} AND message_uid IN ({_placeholders(uids)}))"
            f" OR EXISTS (SELECT 1 {prefix} AND NOT {_NO_ABSORBED_UIDS})",
            (*parameters, *stamps, *parameters, *uids, *parameters),
        ).fetchone()[0]:
            return None
        return rows

    rows = _in_one_read(holder, read)
    if not rows:
        return rows
    messages = _rows_to_conversation(holder, rows, session_id=session_id, include_ancestors=True,
                                     repair_alternation=False, include_row_ids=True)
    if not messages or messages[0]['_row_id'] != after_id or not (messages[0]['content'] or messages[0].get('tool_calls')):
        return None
    return messages[1:]
