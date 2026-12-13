"""Idempotent detached-result appends: delegation deliveries and completion notes."""


from __future__ import annotations
import time
from typing import Any
from persistence.sqlite._holder import StoreHolder
from persistence.sqlite.conversation._store.messages import _bump_session_counters, _check_transcript_write_guards, _message_row_params
from persistence.sqlite.conversation._store.rules import stamp_message_uid
from session_rules.authorship import NOTE, injected, kind_for_display_kind, settle, stamp_missing


_LINEAGE_MATCH_SQL = """WITH RECURSIVE lineage(id) AS (SELECT ? UNION
    SELECT s.parent_session_id FROM sessions s JOIN lineage l ON s.id = l.id
    JOIN sessions p ON p.id = s.parent_session_id WHERE p.end_reason = 'compression'
) SELECT m.id FROM messages m JOIN lineage l ON m.session_id = l.id WHERE """


_DELEGATION_DELIVERY_MATCH = ("m.display_kind IN ('async_delegation_complete', 'hidden') AND json_extract(m.display_metadata, "
                              "'$.delegation_id') = ? AND coalesce(json_extract(m.display_metadata, '$.delivery_notice'), '') = ?")


def append_delegation_delivery(holder: StoreHolder, session_id: str, content: str, metadata: dict[str, Any]) -> int:
    """Record a detached API result once, keyed by the event's unit id (not its text or active flag)."""
    delegation_id = metadata.get("delegation_id")
    if not delegation_id:
        raise ValueError("Delegation delivery requires a stable delegation_id")
    kind = "hidden" if metadata.get("presentation_suppressed") else "async_delegation_complete"
    return _append_detached_result(holder, session_id, content, kind, metadata, _DELEGATION_DELIVERY_MATCH,
                                        (delegation_id, metadata.get("delivery_notice", "")))


def append_completion_note(holder: StoreHolder, session_id: str, admission_id: str, content: str, display_kind: str,
                           metadata: dict[str, Any]) -> int:
    """Record an unviewed completion's note once, keyed by its admission (stored as ``completion_admission``)."""
    return _append_detached_result(holder,
        session_id, content, display_kind, {**metadata, "completion_admission": admission_id},
        "json_extract(m.display_metadata, '$.completion_admission') = ?", (admission_id,))


def _append_detached_result(holder: StoreHolder, session_id: str, content: str, display_kind: str, metadata: dict[str, Any],
                            match_sql: str, params: tuple) -> int:
    """Record a result that arrived between turns as a user row once, including replay after rotation: a row
    ``match_sql`` (a condition on ``m``) finds in the compression lineage is returned instead. Check and insert
    share the writer transaction, so independent gateway processes cannot duplicate it; a live turn refuses it."""
    from persistence.sqlite.conversation._store.messages_sql import _INSERT_MESSAGE_SQL
    msg = {"content": content, "display_kind": display_kind, "display_metadata": metadata}
    stamp_missing(msg, injected(kind_for_display_kind(display_kind) or NOTE))
    settle(msg, fresh=True)  # authorship is set above, so nothing comes back
    stamp_message_uid(msg)  # a fresh occurrence: mint its durable id
    row = _message_row_params(holder, session_id, "user", msg, None, time.time(), keep_reasoning=True)

    def _do(conn):
        existing = conn.execute(_LINEAGE_MATCH_SQL + match_sql + " LIMIT 1", (session_id, *params)).fetchone()
        if existing is not None:
            return existing[0]
        _check_transcript_write_guards(holder, conn, session_id, None, reject_active_turn_lease=True)
        msg_id = conn.execute(_INSERT_MESSAGE_SQL, row).lastrowid
        _bump_session_counters(conn, session_id, 1, 0, unit=True)
        return msg_id

    return holder._execute_write(_do, patience_s=holder._TRANSCRIPT_WRITE_PATIENCE_S)


def append_display_only(holder: StoreHolder, session_id: str, content: str, display_kind: str, metadata: dict[str, Any],
                        kind: str = NOTE) -> int:
    """Record a line the person saw (a slash command, its output, a lifecycle notice) as a ``user`` row the model never
    reads: written ``active = 0, compacted = 1``, the way a safety-refused turn is kept on screen. It takes its display
    slot from its own id, so it sits where it was written. No counter moves and no turn lease refuses it: it is not
    part of the conversation."""
    from persistence.sqlite.conversation._store.messages_sql import _INSERT_MESSAGE_SQL
    msg = {"content": content, "display_kind": display_kind, "display_metadata": dict(metadata)}
    stamp_missing(msg, injected(kind))
    settle(msg, fresh=True)
    stamp_message_uid(msg)
    row = _message_row_params(holder, session_id, "user", msg, None, time.time(), keep_reasoning=False)

    def _do(conn):
        _check_transcript_write_guards(holder, conn, session_id, None)
        msg_id = conn.execute(_INSERT_MESSAGE_SQL, row).lastrowid
        conn.execute("UPDATE messages SET active = 0, compacted = 1 WHERE id = ?", (msg_id,))
        # The row is display content but inactive, so the active-row count and highest id the resume cache
        # keys on (conversation_revision) do not move: without this a reload kept serving the rows read
        # before the command, and the stored line never showed.
        conn.execute("UPDATE sessions SET transcript_revision = transcript_revision + 1 WHERE id = ?", (session_id,))
        return msg_id

    return holder._execute_write(_do, patience_s=holder._TRANSCRIPT_WRITE_PATIENCE_S)
