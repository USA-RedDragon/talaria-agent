"""Read-only conversation projections for the companion, including on older state stores."""

from __future__ import annotations

from dataclasses import dataclass
from typing import Mapping, Protocol

# Session sources that are the user's own chats (not job runs, subagents or tool sessions).
USER_SOURCES = ("local", "cli", "gui", "tui", "desktop", "acp")


@dataclass(frozen=True)
class CompanionMessage:
    id: int
    content: str
    timestamp: float


@dataclass(frozen=True)
class CompanionRecentChat:
    session_id: str
    title: str
    messages: tuple[CompanionMessage, ...]
    cursor: int
    last_reply: str | None


@dataclass(frozen=True)
class CompanionHistoryRow:
    session_id: str
    title: str
    folder: str
    message: CompanionMessage


@dataclass(frozen=True)
class CompanionSkillLoad:
    session_id: str
    skill: str
    timestamp: float


@dataclass(frozen=True)
class CompanionPeer:
    id: str
    title: str
    folder: str | None
    cwd: str | None
    source: str | None
    parent_session_id: str | None
    archived: bool


class CompanionReader(Protocol):
    """One explicit read-only target. Times are epoch seconds; message order is insertion order."""

    def recent_chats(self, since: float, *, after: Mapping[str, int], per_chat: int) -> list[CompanionRecentChat]:
        """Active visible user chats by activity time, with new human messages and the last reply."""
        ...

    def user_messages_since(self, session_id: str, since: float) -> list[CompanionMessage]:
        """Human messages in the given chat, strictly after the timestamp."""
        ...

    def user_history(self, since: float) -> list[CompanionHistoryRow]:
        """Human messages since the inclusive bound, including visible archived chats."""
        ...

    def skill_loads(self, since: float) -> list[CompanionSkillLoad]:
        """Skill loads in visible user chats since the inclusive bound, or empty if not recorded."""
        ...

    def last_user_at(self, session_id: str) -> float | None:
        """Timestamp of the newest human message among the last 200 user-role rows, if any."""
        ...

    def peers(self) -> list[CompanionPeer]:
        """All visible chats with their routing metadata, including archived chats and subagents."""
        ...
