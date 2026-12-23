"""Durable outbox for RetainDB session ingestion; not the cloud storage API."""

from __future__ import annotations

from dataclasses import dataclass
from typing import Any, Protocol


@dataclass(frozen=True, slots=True)
class PendingRetainDBWrite:
    write_id: int
    user_id: str
    session_id: str
    messages: list[dict[str, Any]]


class RetainDBWriteQueue(Protocol):
    def list_pending(self, *, limit: int) -> list[PendingRetainDBWrite]:
        """Return up to ``limit`` unacknowledged writes, oldest first."""
        ...

    def append(self, user_id: str, session_id: str, messages: list[dict[str, Any]], *, at: float) -> int:
        """Persist a batch for replay before returning its acknowledgement id."""
        ...

    def acknowledge(self, write_id: int) -> None:
        """Remove a batch after a successful remote ingest."""
        ...

    def record_failure(self, write_id: int, error: str) -> None:
        """Keep the batch pending and store the last failure for diagnostics."""
        ...
