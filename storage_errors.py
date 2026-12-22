"""Storage failure policy for application boundaries and compatibility callers."""

from persistence.core.errors import PERSISTENCE_ERROR_CAUSES, PersistenceError, StoreFailureInfo

__all__ = [
    "PERSISTENCE_ERROR_CAUSES",
    "classify_persistence_error",
    "is_disk_full_error",
    "is_fts_scoped_corruption_error",
    "is_lock_contention",
    "is_malformed_db_error",
    "is_sqlite_lock_error",
    "schema_not_built",
    "store_failure_info",
]


def _diagnostics():
    from persistence_assembly import storage_diagnostics

    return storage_diagnostics()


def __getattr__(name: str):
    if name in {"SQLITE_CORRUPT_VTAB", "_MALFORMED_SCHEMA_MARKERS"}:
        return getattr(_diagnostics(), name)
    raise AttributeError(name)


def store_failure_info(exc: BaseException | None) -> StoreFailureInfo:
    """Identify a translated store failure or a driver error from a legacy boundary."""
    if isinstance(exc, PersistenceError):
        if exc.failure_info is not None:
            return exc.failure_info
        exc = exc.__cause__
    if exc is None:
        return StoreFailureInfo()
    return _diagnostics().driver_failure_info(exc)


def classify_persistence_error(exc_or_str: BaseException | str | None) -> str:
    return _diagnostics().classify_persistence_error(exc_or_str)


def is_disk_full_error(exc: BaseException | str | None) -> bool:
    return _diagnostics().is_disk_full_error(exc)


def is_fts_scoped_corruption_error(exc_or_str: BaseException | str | None) -> bool:
    return _diagnostics().is_fts_scoped_corruption_error(exc_or_str)


def is_lock_contention(exc_or_str: BaseException | str | None) -> bool:
    return _diagnostics().is_lock_contention(exc_or_str)


def is_malformed_db_error(exc: BaseException) -> bool:
    return _diagnostics().is_malformed_db_error(exc)


def is_sqlite_lock_error(exc_or_str: BaseException | str | None) -> bool:
    return _diagnostics().is_driver_lock_error(exc_or_str)


def schema_not_built(exc: BaseException) -> bool:
    return _diagnostics().schema_not_built(exc)
