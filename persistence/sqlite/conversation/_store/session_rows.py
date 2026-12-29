"""Bounded per-holder copies of session rows, validated against the reader's SQLite snapshot."""

import sys
import threading
from collections import OrderedDict

from persistence.conversation.picker_scope import scoped_memo
from persistence.sqlite._schema_ddl import SESSION_ROW_OBJECTS


class SessionRows:
    _holder_key = '_session_rows'
    _max_rows = 512

    @classmethod
    def for_holder(cls, holder):
        if (memo := scoped_memo(holder, cls._holder_key + '_scoped', cls)) is not None:
            return memo
        if cls._holder_key not in holder.__dict__:
            supported = not holder.read_only or SESSION_ROW_OBJECTS.issubset(
                row[0] for row in holder._read_all(
                    "SELECT name FROM sqlite_master WHERE (type='table' AND name='session_row_revisions') "
                    "OR (type='trigger' AND name GLOB 'session_row_revision_*')"))
            holder.__dict__.setdefault(cls._holder_key, cls() if supported else None)
        return holder.__dict__[cls._holder_key]

    def __init__(self):
        self._lock = threading.Lock()
        self._rows = OrderedDict()
        self._size = 0

    def get(self, key):
        with self._lock:
            entry = self._rows.get(key)
            if entry is not None:
                self._rows.move_to_end(key)
            return entry

    def put(self, key, revision, row):
        size = sys.getsizeof(row) + sum(map(sys.getsizeof, row.values()))
        if size > 512 * 1024:
            return
        with self._lock:
            old = self._rows.pop(key, None)
            if old is not None:
                self._size -= old[2]
            self._rows[key] = revision, row.copy(), size
            self._size += size
            while len(self._rows) > self._max_rows or self._size > 8 * 1024 * 1024:
                self._size -= self._rows.popitem(last=False)[1][2]


class PickerRows(SessionRows):
    _holder_key = '_picker_rows'
    _max_rows = 8192

    def hits(self, page):
        found = {}
        with self._lock:
            for sid, revision, _ in page:
                entry = self._rows.get(sid)
                if entry is not None and entry[0] == revision:
                    self._rows.move_to_end(sid)
                    found[sid] = entry[1]
        return found
