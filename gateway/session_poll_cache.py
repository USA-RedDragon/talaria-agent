"""Bounded, authority-local projections. A generation is sampled before any dependent read."""
import json
import sys
import threading
import time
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


def _encode(result, frame):
    encoded = json.dumps(result, ensure_ascii=False)
    clean = None
    if frame:
        from agent.message_sanitization import _sanitize_surrogates
        from tui_gateway.frame_encode import CleanText
        sanitized = _sanitize_surrogates(encoded)
        clean = CleanText(sanitized)
        if sanitized is encoded:
            encoded = clean
    return encoded, clean, sys.getsizeof(encoded) + (sys.getsizeof(clean) if clean is not encoded else 0)


def _decode(encoded, clean):
    result = json.loads(encoded)
    if clean is not None:
        from tui_gateway.transport import EncodedFrame
        result = EncodedFrame(result)
        result.text = clean
    return result


class TranscriptCache:
    """Transcript pages per stored session, each session's under the token of what its read depends on
    (``messages.transcript_token`` of its lineage) and the store generation sampled before it. A page is served
    while the generation is unchanged, or while the session's token holds after other sessions wrote."""

    SESSIONS = 512
    PAGES = 16
    BYTES = 64 * 1024 * 1024

    def __init__(self):
        self.lock = threading.Lock()
        self.sessions = OrderedDict()
        self.size = 0

    def _drop(self, session_id):
        entry = self.sessions.pop(session_id, None)
        if entry is not None:
            self.size -= sum(page[2] for page in entry['pages'].values())

    def get(self, session_id, key, policy, generation, token_of):
        with self.lock:
            entry = self.sessions.get(session_id)
            if entry is None or entry['policy'] != policy or key not in entry['pages']:
                return None
            if entry['generation'] == generation:
                self.sessions.move_to_end(session_id)
                return _decode(*entry['pages'][key][:2])
            lineage, token = entry['lineage'], entry['token']
        current = token_of(lineage)
        with self.lock:
            entry = self.sessions.get(session_id)
            if entry is None or entry['token'] != token or key not in entry['pages']:
                return None
            if current is None or current != token:
                self._drop(session_id)
                return None
            entry['generation'] = generation
            self.sessions.move_to_end(session_id)
            return _decode(*entry['pages'][key][:2])

    def put(self, session_id, key, policy, generation, lineage, token, result):
        encoded, clean, size = _encode(result, True)
        with self.lock:
            entry = self.sessions.get(session_id)
            if entry is None or (entry['policy'], entry['lineage'], entry['token']) != (policy, lineage, token):
                self._drop(session_id)
                entry = self.sessions[session_id] = {'policy': policy, 'lineage': lineage, 'token': token,
                                                     'generation': generation, 'pages': OrderedDict()}
            entry['generation'] = generation
            pages = entry['pages']
            if old := pages.pop(key, None):
                self.size -= old[2]
            pages[key] = encoded, clean, size
            self.size += size
            while len(pages) > self.PAGES:
                self.size -= pages.popitem(last=False)[1][2]
            self.sessions.move_to_end(session_id)
            while self.sessions and (len(self.sessions) > self.SESSIONS or self.size > self.BYTES):
                self._drop(next(iter(self.sessions)))


def transcript_cache_for(authority):
    return (getattr(authority, '_transcript_cache', None)
            or authority.__dict__.setdefault('_transcript_cache', TranscriptCache()))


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
        return _decode(entry[1], entry[2])

    def put(self, key, generation, result):
        encoded, clean, size = _encode(result, key[0] in ('transcript', 'stored'))
        with self.lock:
            if old := self.entries.pop(key, None):
                self.size -= old[3]
            self.entries[key] = generation, encoded, clean, size, time.monotonic()
            self.size += size
            while len(self.entries) > 128 or self.size > 64 * 1024 * 1024:
                _, removed = self.entries.popitem(last=False)
                self.size -= removed[3]


    def recent(self, key, stamp, max_age):
        """The page last stored under *key* whatever generation it was read at, while its live stamp is still
        *stamp* and it is younger than *max_age* seconds; else None."""
        with self.lock:
            entry = self.entries.get(key)
            if entry is None or entry[0][1] != stamp or time.monotonic() - entry[4] > max_age:
                return None
            self.entries.move_to_end(key)
        return _decode(entry[1], entry[2])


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
