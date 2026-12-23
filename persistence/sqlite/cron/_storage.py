"""SQLite support for the standalone cron stores."""

from __future__ import annotations

import sqlite3
from contextlib import contextmanager
from pathlib import Path

from persistence.core.errors import CorruptStoreError, DiskFull, StoreContention, StoreUnavailable
from persistence.sqlite._diagnostics import classify_persistence_error, is_disk_full_error, is_lock_contention


@contextmanager
def storage_errors():
    try:
        yield
    except (sqlite3.Error, OSError) as exc:
        if is_lock_contention(exc):
            raise StoreContention(str(exc)) from exc
        if is_disk_full_error(exc):
            raise DiskFull(str(exc)) from exc
        if classify_persistence_error(exc) == "corrupt":
            raise CorruptStoreError(str(exc)) from exc
        raise StoreUnavailable(str(exc)) from exc


class CronSQLiteTable:
    def __init__(self, path: Path) -> None:
        self.path = path

    @contextmanager
    def _transaction(self):
        from hermes_cli.sqlite_util import transaction

        with storage_errors(), self._lock, transaction(self._connect()) as conn:
            yield conn


def ensure_cron_dir(path: Path) -> None:
    from cron.jobs import _ensure_cron_dir

    _ensure_cron_dir(path)
