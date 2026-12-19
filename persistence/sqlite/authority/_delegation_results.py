"""Transaction-level access to the owner's async delegation result inbox."""

from __future__ import annotations

import json
import sqlite3

from persistence.authority.coordination import DELEGATION_RESULT_MAX_LIMIT, DelegationResultReceipt
from persistence.core.identity import SessionId

from ..conversation._store.compression import COMPRESSION_ANCESTOR_IDS_SQL


def pending_delegation_results(
    conn: sqlite3.Connection, *, parent_session_id: SessionId, limit: int = 10,
) -> list[DelegationResultReceipt]:
    if not parent_session_id or limit <= 0:
        return []
    rows = conn.execute(
        "SELECT receipt_id, delegation_id, state, result_json FROM delegation_result_inbox "
        f"WHERE parent_session_id IN ({COMPRESSION_ANCESTOR_IDS_SQL}) "
        "ORDER BY completed_at, delegation_id, inbox_order LIMIT ?",
        (parent_session_id, min(limit, DELEGATION_RESULT_MAX_LIMIT)),
    ).fetchall()
    results = []
    for receipt_id, delegation_id, state, raw in rows:
        try:
            result = json.loads(raw)
        except ValueError:
            result = None
        results.append(DelegationResultReceipt(receipt_id, delegation_id, result if isinstance(result, dict) else {}, state))
    return results


def ack_delegation_result(conn: sqlite3.Connection, *, parent_session_id: SessionId, receipt_id: str) -> bool:
    if not parent_session_id or not receipt_id:
        return False
    return conn.execute(
        "DELETE FROM delegation_result_inbox WHERE receipt_id = ? "
        f"AND parent_session_id IN ({COMPRESSION_ANCESTOR_IDS_SQL})",
        (receipt_id, parent_session_id),
    ).rowcount == 1
