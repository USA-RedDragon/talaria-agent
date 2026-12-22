"""Reuse completed session reads only within one SQLite connection generation."""

import sqlite3
import threading
from collections import OrderedDict
from typing import Callable, Generic, Optional, TypeVar

T = TypeVar("T")


def _version(conn: sqlite3.Connection) -> Optional[tuple[int, int]]:
    if conn.in_transaction:
        return None
    try:
        return conn.total_changes, conn.execute("PRAGMA main.data_version").fetchone()[0]
    except sqlite3.Error:
        return None


class SessionReadCache(Generic[T]):
    def __init__(self) -> None:
        self._entries: OrderedDict[tuple[sqlite3.Connection, tuple[int, int], str], T] = OrderedDict()
        self._lock = threading.Lock()

    def read(self, conn: sqlite3.Connection, session_id: str, load: Callable[[], tuple[T, bool]]) -> T:
        version = _version(conn)
        if version is not None:
            key = (conn, version, session_id)
            with self._lock:
                if (cached := self._entries.get(key)) is not None:
                    self._entries.move_to_end(key)
                    return cached
        value, complete = load()
        if complete and version is not None and _version(conn) == version:
            with self._lock:
                self._entries[key] = value
                if len(self._entries) > 512:
                    self._entries.popitem(last=False)
        return value
