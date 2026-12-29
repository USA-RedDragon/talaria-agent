"""Bounded, authority-local projections. A generation is sampled before any dependent read."""
import json
import sys
import threading
import time
from collections import OrderedDict
from contextlib import contextmanager

from gateway.rpc_latency import note_page_hit
from gateway.session_transcript_window import Windows
from session_rules.transcript_metrics import current as current_read, measure

try:
    from compression import zstd as _page_codec
except ImportError:
    import zlib as _page_codec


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


def _encode(result, frame, *, rows=None, row_field='rows'):
    if rows is None:
        encoded = json.dumps(result, ensure_ascii=False)
    else:
        envelope = json.dumps({**result, row_field: []}, ensure_ascii=False)
        start = f'"{row_field}": ['
        encoded = envelope.replace(start + ']', start + rows + ']', 1)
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
    return _with_frame(json.loads(encoded), clean)


def _with_frame(result, clean):
    if clean is not None:
        from tui_gateway.transport import EncodedFrame
        result = EncodedFrame(result)
        result.text = clean
    return result


def _json_weight(value):
    size = sys.getsizeof(value)
    if isinstance(value, dict):
        return size + sum(sys.getsizeof(key) + _json_weight(child) for key, child in value.items())
    if isinstance(value, (list, tuple)):
        return size + sum(_json_weight(child) for child in value)
    return size


def uses_live_redaction(row):
    """These fields depend on display settings and exact-value redaction registries, not just the transcript."""
    return isinstance(row, dict) and ('reasoning' in row or 'reasoning_content' in row or 'codex_message_items' in row)


@measure('compression')
def _pack(text):
    if 256 * 1024 <= sys.getsizeof(text) <= 8 * 1024 * 1024:
        return _page_codec.compress(text.encode('utf-8', 'surrogatepass'), 1)
    return text


@measure('compression')
def _unpack(value):
    if isinstance(value, bytes):
        return _page_codec.decompress(value).decode('utf-8', 'surrogatepass')
    return value


@measure('decode')
def _decode_page(page, refresh):
    encoded, clean, _, projection = page
    if isinstance(encoded, bytes):
        from tui_gateway.frame_encode import CleanText
        encoded = _unpack(encoded)
        if clean is not None:
            clean = CleanText(encoded)
    if projection is None:
        return _decode(encoded, clean)
    from agent.history_commentary import commentary_enabled, project_history_commentary
    from agent.reasoning_projection import owning_home
    from agent.redact_phone_policy import display_revision
    from gateway.session_stored_reads import PAGE_BYTES, _size

    home, inputs, revision, enabled = projection
    decoded = _decode(encoded, clean)
    with owning_home(home):
        current_enabled = commentary_enabled() if enabled is not None else None
        current = display_revision()
    if (revision, enabled) == (current, current_enabled):
        return decoded
    if (read := current_read.get()) is not None:
        read.page(False, 'policy')
    if inputs is None:
        return None
    result = dict(decoded)
    indexes, originals = zip(*json.loads(_unpack(inputs)))
    messages = [original if original is not None else result['rows'][index]
                for index, original in zip(indexes, originals, strict=True)]
    observed = []

    def capture(rows, commentary):
        observed.append((commentary, display_revision()))

    from agent.redact_phone_policy import redaction_batch
    with redaction_batch({}):
        projected = project_history_commentary(messages, home=home, before_projection=capture)
    if observed != [(current_enabled, current)]:
        return None
    for index, row in zip(indexes, projected, strict=True):
        result['rows'][index] = {**row, 'row_kind': 'message'}
    if _size(result['rows']) > PAGE_BYTES:
        return None
    with owning_home(home):
        if (enabled is not None and current_enabled != commentary_enabled()) or current != display_revision():
            return None
    return refresh(result, {'home': home, 'projection': list(zip(indexes, messages, strict=True)),
                            'display_revision': current, 'commentary': current_enabled})


def _page_difference(pages, key):
    if not isinstance(key, tuple) or len(key) != 6:
        return 'other'
    for held in reversed(pages):
        if held[:2] == key[:2] and held[3:] == key[3:]:
            return 'cursor'
        if held[:3] == key[:3] and held[4:] == key[4:]:
            return 'limit'
    return 'projection'


class _PageScrubs:
    """Unmodified public strings only. Admit a batch after validating its policy fence."""

    def __init__(self, cache, session_id, revision):
        self.cache = cache
        self.scope = session_id, revision
        self.pending = set()

    def __contains__(self, text):
        return text in self.pending or (self.scope, text) in self.cache.scrubs

    def add(self, text):
        self.pending.add(text)

    def publish(self):
        cache = self.cache
        with cache.lock:
            for text in self.pending:
                key = self.scope, text
                size = sys.getsizeof(text) + 256
                if key not in cache.scrubs and size <= cache.BYTES // 4:
                    cache.scrubs[key] = size
                    cache.scrub_size += size
            cache.trim_scrubs()


class TranscriptCache:
    """Transcript pages and normalized rotated lineages, scoped to a caller and their read policy."""

    SESSIONS = 512
    PAGES = 48
    BYTES = 64 * 1024 * 1024
    LINEAGE_BYTES = 24 * 1024 * 1024
    LINEAGE_ROWS = 4000

    def __init__(self):
        self.lock = threading.Lock()
        self.sessions = OrderedDict()
        self.size = 0
        self.lineages = OrderedDict()
        self.lineage_size = 0
        self.windows = Windows()
        self.evicted = OrderedDict()
        self.scrubs = OrderedDict()
        self.scrub_size = 0

    def page_scrubs(self, session_id, revision):
        return _PageScrubs(self, session_id, revision)

    def trim_scrubs(self):
        limit = min(self.BYTES // 4, self.BYTES - self.size)
        while self.scrubs and self.scrub_size > limit:
            self.scrub_size -= self.scrubs.popitem(last=False)[1]
        self.windows.trim(self.BYTES - self.size - self.scrub_size)

    def lineage(self, session_id, proof, load, valid):
        with self.lock:
            entry = self.lineages.get(session_id)
            if entry is not None and entry[0] == proof:
                self.lineages.move_to_end(session_id)
                return entry[1]
        rows = load()
        if len(rows[0]) <= self.LINEAGE_ROWS and valid():
            size = _json_weight(rows)
            if size <= self.LINEAGE_BYTES:
                with self.lock:
                    if old := self.lineages.pop(session_id, None):
                        self.lineage_size -= old[2]
                    self.lineages[session_id] = proof, rows, size
                    self.lineage_size += size
                    while self.lineage_size > self.LINEAGE_BYTES:
                        self.lineage_size -= self.lineages.popitem(last=False)[1][2]
        return rows

    def _drop(self, session_id):
        entry = self.sessions.pop(session_id, None)
        if entry is not None:
            self.size -= sum(page[2] for page in entry['pages'].values())

    def _evicted(self, session_id, key):
        self.evicted[session_id, key] = None
        while len(self.evicted) > self.SESSIONS:
            self.evicted.popitem(last=False)

    def _miss(self, session_id, key, entry):
        if (session_id, key) in self.evicted:
            return 'evicted'
        return 'cold' if entry is None else _page_difference(entry['pages'], key)

    def may_have_page(self, session_id, key):
        if not self.lock.acquire(blocking=False):
            return True
        try:
            entry = self.sessions.get(session_id)
            if entry is None:
                note_page_hit(False, self._miss(session_id, key, entry))
                return False
            if key in entry['pages']:
                return True
            note_page_hit(False, self._miss(session_id, key, entry))
            return False
        finally:
            self.lock.release()

    def get(self, session_id, key, policy, generation, token_of):
        with self.lock:
            entry = self.sessions.get(session_id)
            if entry is None:
                note_page_hit(False, self._miss(session_id, key, entry))
                return None
            if entry['policy'] != policy:
                note_page_hit(False, 'policy')
                return None
            if key not in entry['pages']:
                note_page_hit(False, self._miss(session_id, key, entry))
                return None
            if entry['generation'] == generation:
                self.sessions.move_to_end(session_id)
                page = entry['pages'][key]
            else:
                page = None
        if page is None:
            current = token_of(entry['lineage'])
            with self.lock:
                if self.sessions.get(session_id) is not entry or key not in entry['pages']:
                    note_page_hit(False, 'unstable')
                    return None
                if current is None or current != entry['token']:
                    self._drop(session_id)
                    note_page_hit(False, 'untracked' if current is None else 'revision')
                    return None
                entry['generation'] = generation
                self.sessions.move_to_end(session_id)
                page = entry['pages'][key]
        def refresh(result, tail):
            return self.put(session_id, key, policy, generation, entry['lineage'], entry['token'],
                            result, tail=tail, replace=page)

        result = _decode_page(page, refresh)
        if result is None:
            note_page_hit(False, 'refit')
        return result

    @measure('encode')
    def put(self, session_id, key, policy, generation, lineage, token, result, *, tail=None, replace=None):
        reply = result
        projection = None
        if tail and tail.get('unstable'):
            note_page_hit(False, 'unstable')
            return reply
        if tail and 'display_revision' in tail:
            inputs = tail.get('projection')
            packed = None
            if inputs:
                changes = [(index, None if 'codex_message_items' not in row and
                            {**row, 'row_kind': 'message'} == result['rows'][index] else row)
                           for index, row in inputs]
                packed = _pack(json.dumps(changes, ensure_ascii=False))
            projection = tail['home'], packed, tail['display_revision'], tail.get('commentary')
        if (read := current_read.get()) is not None:
            read['rows_encoded'] += (tail or {}).get('fresh_rows', len(result['rows']))
        encoded, clean, size = _encode(result, True, rows=(tail or {}).get('encoded_rows'))
        reply = _with_frame(reply, clean)
        if clean is None or clean is encoded:
            encoded = _pack(encoded)
            if clean is not None:
                clean = encoded
            size = sys.getsizeof(encoded)
        if projection is not None:
            size += sys.getsizeof(projection[1])
        with self.lock:
            entry = self.sessions.get(session_id)
            if replace is not None and (entry is None or entry['pages'].get(key) is not replace):
                return reply
            if entry is None or (entry['policy'], entry['lineage'], entry['token']) != (policy, lineage, token):
                self._drop(session_id)
                entry = self.sessions[session_id] = {'policy': policy, 'lineage': lineage, 'token': token,
                                                     'generation': generation, 'pages': OrderedDict()}
            entry['generation'] = generation
            pages = entry['pages']
            if old := pages.pop(key, None):
                self.size -= old[2]
            self.evicted.pop((session_id, key), None)
            pages[key] = encoded, clean, size, projection
            self.size += size
            while len(pages) > self.PAGES:
                removed, victim = pages.popitem(last=False)
                self._evicted(session_id, removed)
                self.size -= victim[2]
            self.sessions.move_to_end(session_id)
            while self.sessions and (len(self.sessions) > self.SESSIONS or self.size > self.BYTES):
                oldest = next(iter(self.sessions))
                for removed in self.sessions[oldest]['pages']:
                    self._evicted(oldest, removed)
                self._drop(oldest)
            self.trim_scrubs()
            if session_id not in self.sessions:
                note_page_hit(False, 'capacity')
        return reply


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
