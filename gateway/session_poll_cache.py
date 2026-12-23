"""Bounded, authority-local projections. A generation is sampled before any dependent read."""
import json
import sys
import threading
from collections import OrderedDict


class PollCache:
    def __init__(self):
        self.lock = threading.Lock()
        self.listing_lock = threading.Lock()
        self.entries = OrderedDict()
        self.size = 0

    def get(self, key, generation):
        with self.lock:
            entry = self.entries.get(key)
            if entry is None or entry[0] != generation:
                return None
            self.entries.move_to_end(key)
        return json.loads(entry[1])

    def put(self, key, generation, result):
        encoded = json.dumps(result, ensure_ascii=False)
        with self.lock:
            if old := self.entries.pop(key, None):
                self.size -= sys.getsizeof(old[1])
            self.entries[key] = generation, encoded
            self.size += sys.getsizeof(encoded)
            while len(self.entries) > 128 or self.size > 64 * 1024 * 1024:
                _, (_, removed) = self.entries.popitem(last=False)
                self.size -= sys.getsizeof(removed)


def cache_for(authority):
    return getattr(authority, '_poll_cache', None) or authority.__dict__.setdefault('_poll_cache', PollCache())


def stored_value(authority, key, load):
    cache = cache_for(authority)
    generation = authority.persistence.sessions.read_generation()
    value = cache.get(key, generation)
    if value is None:
        value = load()
        if value is not None:
            cache.put(key, generation, value)
    return value
