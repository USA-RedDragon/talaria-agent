from collections import OrderedDict
from threading import Lock


class _ProjectionCache:
    def __init__(self):
        self._entries = OrderedDict()
        self._lock = Lock()

    def get(self, key):
        with self._lock:
            entry = self._entries.get(key)
            if entry is not None:
                self._entries.move_to_end(key)
            return entry

    def put(self, key, generation, revision, value):
        with self._lock:
            self._entries[key] = generation, revision, value
            self._entries.move_to_end(key)
            while len(self._entries) > 16:
                self._entries.popitem(last=False)


def scoped_projection(authority, key, token_of, load):
    """Reuse pure store projections; callers still evaluate authorization and live state.

    Get the old entry before sampling generation. If it then matches the generation sampled before that
    entry's SQL read, no commit occurred between either sample and the completed read between them.
    """
    store = authority.persistence
    if len(key[1]) > 4096:
        with store.messages.read_snapshot():
            return load()
    cache = getattr(authority, '_live_picker_projections', None)
    if cache is None:
        cache = authority.__dict__.setdefault('_live_picker_projections', _ProjectionCache())
    previous = cache.get(key)
    generation = store.sessions.read_generation()
    if previous is not None and previous[0] == generation:
        return previous[2]
    with store.messages.read_snapshot() as check:
        revision = token_of() if token_of is not None and isinstance(generation, tuple) and check.pinned else None
        revision = (generation[0], revision) if revision is not None else None
        value = previous[2] if revision is not None and previous is not None and previous[1] == revision else load()
        if check():
            cache.put(key, generation, revision, value)
        return value
