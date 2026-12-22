"""Read-only activity projection of one hosted-room store."""

from __future__ import annotations

from collections.abc import Mapping
from dataclasses import dataclass
from typing import Protocol


@dataclass(frozen=True, slots=True)
class RoomActivity:
    disbanded: bool
    active_since: bool
    created_since: bool
    has_peer: bool


@dataclass(frozen=True, slots=True)
class GroupActivitySnapshot:
    rooms: Mapping[str, RoomActivity]
    retired_ids: frozenset[str]


class GroupActivityReader(Protocol):
    def read(self, *, since: float) -> GroupActivitySnapshot:
        """Read the rooms still driven by this store, including disbanded rooms, and pruned room ids.

        Activity means a user or scheduled message posted at or after `since`, not a bot reply.
        Missing stores and stores without a room schema read empty; unreadable stores raise a
        persistence error. The reader never creates or migrates a store.
        """
        ...
