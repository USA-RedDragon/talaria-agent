"""Bounded, authority-local projections. A generation is sampled before any dependent read."""
import json
import sys
import threading
from collections import OrderedDict
from contextlib import contextmanager


_snapshot = threading.local()


@contextmanager
def poll_snapshot(authority, generation):
    previous = getattr(_snapshot, 'current', None)
    _snapshot.current = (authority, generation)
    try:
        yield
    finally:
        _snapshot.current = previous


def poll_generation(authority):
    current = getattr(_snapshot, 'current', None)
    return current[1] if current is not None and current[0] is authority else None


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
        result = json.loads(entry[1])
        if entry[2] is not None:
            from tui_gateway.transport import EncodedFrame
            result = EncodedFrame(result)
            result.text = entry[2]
        return result

    def put(self, key, generation, result):
        encoded = json.dumps(result, ensure_ascii=False)
        clean = None
        if key[0] in ('transcript', 'stored'):
            from agent.message_sanitization import _sanitize_surrogates
            from tui_gateway.frame_encode import CleanText
            sanitized = _sanitize_surrogates(encoded)
            clean = CleanText(sanitized)
            if sanitized is encoded:
                encoded = clean
        size = sys.getsizeof(encoded) + (sys.getsizeof(clean) if clean is not encoded else 0)
        with self.lock:
            if old := self.entries.pop(key, None):
                self.size -= old[3]
            self.entries[key] = generation, encoded, clean, size
            self.size += size
            while len(self.entries) > 128 or self.size > 64 * 1024 * 1024:
                _, removed = self.entries.popitem(last=False)
                self.size -= removed[3]


def cache_for(authority):
    return getattr(authority, '_poll_cache', None) or authority.__dict__.setdefault('_poll_cache', PollCache())


def stored_value(authority, key, load):
    cache = cache_for(authority)
    generation = poll_generation(authority)
    if generation is None:
        generation = authority.persistence.sessions.read_generation()
    value = cache.get(key, generation)
    if value is None:
        value = load()
        if value is not None:
            cache.put(key, generation, value)
    return value
