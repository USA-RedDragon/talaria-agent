"""Storage contract for tenant-scoped API run reservations and recovery receipts."""

from typing import Any, Literal, Protocol, TypedDict

TERMINAL_STATUSES = frozenset({"completed", "failed", "cancelled", "interrupted"})
RETENTION_SECONDS = 24 * 60 * 60
ACKNOWLEDGED_RETENTION_SECONDS = 24 * 60 * 60


class RunStatusRecord(TypedDict):
    status: dict[str, Any]
    owner_pid: int
    owner_started: int
    updated_at: float


class RunReservation(RunStatusRecord):
    run_id: str


ReservationOutcome = Literal['created', 'reused', 'conflict']
LookupOutcome = tuple[Literal['missing'], None] | tuple[Literal['reused', 'conflict'], RunReservation]
FindOrCloseOutcome = tuple[Literal['closed'], None] | tuple[Literal['found'], RunReservation]


class RunIdempotencyRepository(Protocol):
    """A unique scoped reservation shared by every worker on the same ledger."""

    @property
    def durable(self) -> bool: ...

    def reserve(self, scope: str, key: str, fingerprint: str, run_id: str, status: dict[str, Any], *,
                owner_pid: int = 0, owner_started: int = 0,
                retention_until: float = 0) -> tuple[ReservationOutcome, RunReservation]: ...
    def lookup(self, scope: str, key: str, fingerprint: str, *, retention_until: float = 0) -> LookupOutcome: ...
    def find_or_close(self, scope: str, key: str) -> FindOrCloseOutcome:
        """Return the admitted run or close its key against future admission, atomically."""
        ...

    def status_for_run(self, scope: str, run_id: str, *, retention_until: float = 0) -> RunStatusRecord | None: ...
    def extend_retention(self, scope: str, run_id: str, until: float) -> bool: ...
    def owns_run(self, scope: str, run_id: str) -> bool: ...
    def update_status(self, run_id: str, status: dict[str, Any]) -> None: ...
    def forget(self, scope: str, key: str) -> None: ...
    def close(self) -> None: ...
