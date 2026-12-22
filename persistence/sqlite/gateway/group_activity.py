"""Read-only SQLite projection of hosted-room activity."""

from __future__ import annotations

import os
import sqlite3
from contextlib import closing
from pathlib import Path

from persistence.core.errors import StoreUnavailable
from persistence.gateway.group_activity import GroupActivitySnapshot, RoomActivity

from .._backend import translated

# A standalone group chat handed to the gateway keeps a fenced row here; it is the gateway's to count.
_ROOMS = (
    "SELECT r.room_id, r.disbanded_at IS NOT NULL,"
    " EXISTS (SELECT 1 FROM hosted_room_events e WHERE e.room_id = r.room_id"
    " AND e.kind = 'message.user' AND e.created_at >= :since),"
    " r.created_at >= :since,"
    " EXISTS (SELECT 1 FROM hosted_room_links l WHERE l.room_id = r.room_id)"
    " FROM hosted_rooms r WHERE r.authority_gateway_id NOT LIKE '%:gateway-store'"
)


class SQLiteGroupActivityReader:
    def __init__(self, database: Path) -> None:
        self._database = database

    def read(self, *, since: float) -> GroupActivitySnapshot:
        try:
            database = self._database.absolute()
            if not database.is_file():
                return GroupActivitySnapshot({}, frozenset())
        except OSError as exc:
            raise StoreUnavailable(str(exc)) from exc
        # Without -wal/-shm, immutable reads keep SQLite from creating them. With either one, the WAL
        # may hold rows, so read it normally (a copied -wal alone gains a -shm).
        in_use = any(os.path.exists(f"{database}{suffix}") for suffix in ("-wal", "-shm"))
        uri = f"{database.as_uri()}?mode=ro{'' if in_use else '&immutable=1'}"
        with translated(), closing(sqlite3.connect(uri, uri=True, timeout=1)) as connection:
            tables = {name for (name,) in connection.execute("SELECT name FROM sqlite_master WHERE type = 'table'")}
            if "hosted_rooms" not in tables:
                return GroupActivitySnapshot({}, frozenset())
            rooms = {
                room_id: RoomActivity(bool(disbanded), bool(active), bool(created), bool(peer))
                for room_id, disbanded, active, created, peer in connection.execute(_ROOMS, {"since": since})
            }
            retired_ids = frozenset()
            if "hosted_room_retired_ids" in tables:
                retired_ids = frozenset(
                    room_id for (room_id,) in connection.execute("SELECT room_id FROM hosted_room_retired_ids")
                )
            return GroupActivitySnapshot(rooms, retired_ids)
