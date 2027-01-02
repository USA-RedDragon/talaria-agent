"""Live gateway registries shared by owner loops and worker threads."""
from collections.abc import MutableMapping
from threading import RLock


class SessionRegistry(MutableMapping):
    """Snapshot membership under the writer lock; never hold it while visiting a session."""

    def __init__(self):
        self._entries = {}
        self._lock = RLock()

    def __getitem__(self, key):
        with self._lock:
            return self._entries[key]

    def __setitem__(self, key, value):
        with self._lock:
            self._entries[key] = value

    def __delitem__(self, key):
        with self._lock:
            del self._entries[key]

    def __len__(self):
        with self._lock:
            return len(self._entries)

    def get(self, key, default=None):
        with self._lock:
            return self._entries.get(key, default)

    def setdefault(self, key, default=None):
        with self._lock:
            return self._entries.setdefault(key, default)

    def pop(self, key, *default):
        with self._lock:
            return self._entries.pop(key, *default)

    def clear(self):
        with self._lock:
            self._entries.clear()

    def copy(self):
        with self._lock:
            return self._entries.copy()

    def __iter__(self):
        return iter(self.copy())

    def keys(self):
        return self.copy().keys()

    def items(self):
        with self._lock:
            return list(self._entries.items())

    def values(self):
        with self._lock:
            return list(self._entries.values())
