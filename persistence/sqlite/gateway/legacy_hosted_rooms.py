"""Hosted-room operations bound to an exact legacy file, without a profile handle."""
from __future__ import annotations

import sqlite3
from contextlib import closing
from pathlib import Path

from persistence.core.errors import StoreUnavailable
from persistence.core.identity import JsonValue
from persistence.gateway.hosted_rooms import AuthorityConflictError, AuthoritySupersededError, EventConflictError
from session_rules.hosted_rooms import _claim_payload_json, _system_actor_json, clock

from .._backend import translated
from ._hosted_rooms_common import fenced_update
from ._hosted_rooms_schema import ROOMS_STEP
from ._hosted_store import _connect_shared
from .hosted_room_peers import _SELECT_LIVE_RESERVATION
from .hosted_rooms import _event_content, _event_from_row, _insert_event, _load_event, _reload, _require_authority, _room_from_row, _room_row


class SQLiteLegacyHostedRoomRepository:
    def __init__(self, path: Path) -> None:
        self._path = path

    def _open(self) -> sqlite3.Connection:
        try:
            return _connect_shared(self._path, (ROOMS_STEP,))
        except OSError as exc:
            raise StoreUnavailable(str(exc)) from exc

    def peer_room_is_reserved(self, *, room_id: str, target_profile: str, now: float | None = None) -> bool:
        params = (room_id, target_profile, clock(now))
        with translated(), closing(self._open()) as conn:
            return conn.execute(_SELECT_LIVE_RESERVATION, params).fetchone() is not None

    def list_remote_run_receipts(
        self, *, room_id: str | None = None, target_profile: str | None = None, session_id: str | None = None,
    ) -> list[dict[str, JsonValue]]:
        filters = [(column, value) for column, value in
                   (("room_id", room_id), ("target_profile", target_profile), ("session_id", session_id)) if value is not None]
        where = f" WHERE {' AND '.join(f'{column}=?' for column, _ in filters)}" if filters else ""
        with translated(), closing(self._open()) as conn:
            rows = conn.execute(
                "SELECT * FROM hosted_room_remote_runs" + where + " ORDER BY created_at, task_id, execution_generation",
                [value for _, value in filters],
            ).fetchall()
        return [dict(row) for row in rows]

    def claim_authority(
        self, *, room_id: str, expected_gateway_id: str, expected_epoch: int, new_gateway_id: str,
        event_id: str, now: float | None = None,
    ) -> dict[str, JsonValue]:
        timestamp = clock(now)
        target_epoch = expected_epoch + 1
        actor = _system_actor_json("authority-control")
        payload = _claim_payload_json(expected_gateway_id, new_gateway_id, target_epoch)
        with translated(), closing(self._open()) as conn, conn:
            conn.execute("BEGIN IMMEDIATE")
            room = _room_row(conn, """SELECT authority_gateway_id, authority_epoch, next_seq, event_bytes
                FROM hosted_rooms WHERE room_id=? AND disbanded_at IS NULL""", (room_id,), room_id)
            event = _load_event(conn, room_id, event_id)
            idempotent = event is not None
            if event is not None:
                if _event_content(event) != ("authority.claimed", actor, target_epoch, payload):
                    raise EventConflictError("event_id already exists with different content")
                if str(room["authority_gateway_id"]) != new_gateway_id or int(room["authority_epoch"]) != target_epoch:
                    raise AuthoritySupersededError("authority claim succeeded but was later superseded")
            else:
                _require_authority(room, expected_gateway_id, expected_epoch, "hosted room authority changed")
                claim_bytes = _insert_event(conn, room, room_id, int(room["next_seq"]), event_id, "authority.claimed",
                                            actor, target_epoch, payload, timestamp, allow_control=True)
                fenced_update(conn, """UPDATE hosted_rooms SET authority_gateway_id=?,
                    authority_epoch=authority_epoch+1, next_seq=next_seq+1,
                    event_bytes=event_bytes+?, revision=revision+1, updated_at=? WHERE room_id=?
                    AND disbanded_at IS NULL AND authority_gateway_id=? AND authority_epoch=?""",
                    (new_gateway_id, claim_bytes, timestamp, room_id, expected_gateway_id, expected_epoch),
                    AuthorityConflictError("hosted room authority changed"))
                event = _load_event(conn, room_id, event_id)
            state = _reload(conn, """SELECT room_id, name, members_json, authority_gateway_id, authority_epoch, next_seq,
                revision, created_at, updated_at FROM hosted_rooms WHERE room_id=?""", (room_id,),
                "claimed room could not be reloaded")
        if event is None:  # pragma: no cover - both claim paths set it
            raise RuntimeError("authority claim event could not be reloaded")
        return {**_room_from_row(state, idempotent=idempotent), "claim_event": _event_from_row(event, idempotent=idempotent)}
