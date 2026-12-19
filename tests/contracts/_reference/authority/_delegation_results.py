"""Reference async delegation result inbox, shared by both completion writers."""

from __future__ import annotations

import copy
import uuid
from typing import Any

from persistence.authority.coordination import DELEGATION_RESULT_MAX_LIMIT, DelegationResultReceipt
from persistence.core.identity import SessionId


def delegation_result_parent_ids(backend, scope, sessions: dict, parent_session_id: SessionId) -> set[str]:
    """Same predecessor walk as SQLite; the caller supplies its current scope view."""
    seen = {parent_session_id}
    current = parent_session_id
    while (row := sessions.get(current)) is not None:
        parent = row["parent_session_id"]
        if not parent or parent in seen or backend.lineage._chain_step(scope, sessions, parent) != current:
            break
        seen.add(parent)
        current = parent
    return seen


def record_delegation_result(table: dict, row: dict[str, Any]) -> None:
    """Snapshot a freshly terminalized row (or an inserted terminal row)."""
    if (not row["parent_session_id"] or row["state"] in ("running", "handed_off", "stalling")
            or row["delivery_state"] != "pending" or row["completed_at"] is None):
        return
    receipt_id = uuid.uuid4().hex
    result = row["result"]
    receipt = DelegationResultReceipt(receipt_id, row["delegation_id"],
                                      copy.deepcopy(result) if isinstance(result, dict) else {}, row["state"])
    table[receipt_id] = (row["parent_session_id"], row["completed_at"], receipt)


def pending_delegation_results(
    table: dict, *, parent_session_id: SessionId, limit: int = 10, parent_session_ids: set[str] | None = None,
) -> list[DelegationResultReceipt]:
    if not parent_session_id or limit <= 0:
        return []
    rows = sorted(
        ((at, receipt) for owner, at, receipt in table.values() if owner in (parent_session_ids or {parent_session_id})),
        key=lambda item: (item[0], item[1].delegation_id),
    )
    return [copy.deepcopy(receipt) for _, receipt in rows[:min(limit, DELEGATION_RESULT_MAX_LIMIT)]]


def ack_delegation_result(table: dict, *, parent_session_id: SessionId, receipt_id: str,
                          parent_session_ids: set[str] | None = None) -> bool:
    row = table.get(receipt_id)
    if not parent_session_id or row is None or row[0] not in (parent_session_ids or {parent_session_id}):
        return False
    del table[receipt_id]
    return True
