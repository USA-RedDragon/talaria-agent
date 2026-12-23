"""Default run-idempotency ledger for HTTP and peer status recovery."""

from gateway.hosted_room_peer import MAX_STATUS_GRANT_TTL_SECONDS
from persistence_assembly import open_api_run_idempotency_repository
from persistence.gateway.api_runs import RunIdempotencyRepository


def open_run_idempotency_store(db_path: str | None = None) -> RunIdempotencyRepository:
    return open_api_run_idempotency_repository(db_path=db_path,
                                               closed_key_retention_seconds=MAX_STATUS_GRANT_TTL_SECONDS)
