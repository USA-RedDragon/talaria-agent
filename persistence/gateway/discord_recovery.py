"""Profile-scoped ledger for Discord reconnect recovery."""

from __future__ import annotations

from typing import AbstractSet, Protocol


class DiscordRecoveryLedger(Protocol):
    def check_available(self) -> None:
        """Prepare the ledger on first use; raise a persistence error if unavailable."""
        ...

    def get_channel_cursor(self, channel_id: str) -> str | None: ...

    def advance_channel_cursor(self, channel_id: str, message_id: str, *, at: float) -> None: ...

    def record_message_seen(
        self, message_id: str, *, channel_id: str, thread_id: str | None,
        parent_channel_id: str | None, author_id: str, created_at: float | None, status: str, at: float,
    ) -> None:
        """Discovery preserves the existing status and timestamp; seeing a response never un-completes it."""
        ...

    def record_attempt(self, message_id: str, *, status: str, error: str | None, at: float) -> None:
        """Record a recovery transition. Only a queued dispatch adds to the lifetime count."""
        ...

    def start_processing(self, message_id: str, *, emoji_ack: bool, at: float) -> None: ...

    def finish_processing(self, message_id: str, *, status: str, at: float) -> None: ...

    def record_response(
        self, message_id: str, *, completed: bool, response_message_id: str | None, at: float,
    ) -> None: ...

    def get_message_channel(self, message_id: str) -> str | None:
        """The message's thread when present, otherwise its channel."""
        ...

    def is_complete(self, message_id: str) -> bool: ...

    def has_active_claim(self, message_id: str, *, since: float) -> bool: ...

    def attempts_exhausted(self, message_id: str, *, limit: int) -> bool: ...

    def start_scan(
        self, scan_id: str, *, channels: AbstractSet[str], window_seconds: float, limit: int, at: float,
    ) -> None: ...

    def finish_scan(
        self, scan_id: str, *, status: str, scanned: int, missed: int, dispatched: int, error: str | None, at: float,
    ) -> None: ...
