"""Profile-scoped coding verification evidence and workspace status."""

from __future__ import annotations

from collections.abc import Sequence
from dataclasses import asdict, dataclass, field
from typing import Any, Protocol


@dataclass(frozen=True)
class VerificationEvidence:
    """A classified command result worth recording."""

    command: str
    canonical_command: str
    kind: str
    scope: str
    status: str
    exit_code: int
    cwd: str
    root: str
    session_id: str
    output_summary: str = ""


@dataclass(frozen=True)
class VerificationEvent:
    id: int
    created_at: str
    evidence: VerificationEvidence

    def to_dict(self) -> dict[str, Any]:
        return {"id": self.id, **asdict(self.evidence), "created_at": self.created_at}


@dataclass(frozen=True)
class VerificationStatus:
    status: str
    event: VerificationEvent | None = None
    changed_paths: list[str] = field(default_factory=list)


class VerificationEvidenceRepository(Protocol):
    def record(self, evidence: VerificationEvidence, *, created_at: str) -> int:
        """Append and return an event ID, clearing the session's edit state atomically.

        A full passing hermes verify also satisfies other sessions at the same root.
        """
        ...

    def mark_edited(self, *, session_id: str, root: str, edited_at: str, changed_paths: Sequence[str]) -> None:
        """Mark the workspace edited, merging its bounded history of changed paths."""
        ...

    def status(self, *, session_id: str, root: str) -> VerificationStatus:
        """Read the freshest applicable proof and report whether edits made it stale."""
        ...
