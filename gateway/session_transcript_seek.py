import hashlib
import json

from persistence.core.errors import AuthorityRefusal

from gateway import session_stored_reads as pages
from gateway.session_transcript_rows import page_handoffs, project_entries


def _valid_key(key):
    return (isinstance(key, dict) and set(key) == {'row_id', 'hash'} and pages._uint(key['row_id'])
            and key['row_id'] > 0 and isinstance(key['hash'], str) and 0 < len(key['hash']) <= 64)


def validate_seek(query):
    if (not isinstance(query, dict) or set(query) - {'keys', 'since_ms', 'anchor', 'before', 'after'}
            or len(set(query) & {'keys', 'since_ms', 'anchor'}) != 1
            or any(not pages._uint(query.get(side, 0)) or query.get(side, 0) > pages.MAX_PAGE_ROWS
                   for side in ('before', 'after'))):
        raise AuthorityRefusal('invalid_params', field='seek')
    if 'keys' in query:
        keys = query['keys']
        valid = isinstance(keys, list) and 1 <= len(keys) <= 17 and all(map(_valid_key, keys))
    elif 'anchor' in query:
        valid = _valid_key(query['anchor'])
    else:
        at = query['since_ms']
        valid = type(at) is int and -pages._INT_MAX <= at < pages._INT_MAX
    if not valid:
        raise AuthorityRefusal('invalid_params', field='seek')


def _key(row):
    identity = f"{row['role']}\0{row.get('text', '')}\0{row['row_id']}"
    return {'row_id': row['row_id'], 'hash': hashlib.sha256(identity.encode()).hexdigest()[:12]}


def _later(row, after_id, since_ms):
    return (row.get('role') == 'assistant' and row.get('row_id', row.get('_row_id', 0)) > after_id
            and (since_ms is None or (row.get('timestamp') and int(row['timestamp'] * 1000) > since_ms)))


class _Projection:
    def __init__(self, store, target, lineage, whole, home):
        self.store, self.target, self.lineage, self.home = store, target, lineage, home
        self.loaded = pages._normalized_lineage(store, target, lineage) if whole else None
        self.options = dict(lineage=lineage, whole=whole, load_lineage=(lambda: self.loaded) if whole else None)
        self.policy = {}

    def capture(self, rows, enabled):
        from agent.redact_phone_policy import display_revision
        from gateway.session_poll_cache import uses_live_redaction
        if any(uses_live_redaction(row) for row in rows):
            revision = display_revision()
            if self.policy.setdefault('redaction', revision) != revision:
                self.policy['unstable'] = True
        if enabled is not None and self.policy.setdefault('commentary', enabled) != enabled:
            self.policy['unstable'] = True

    def stable(self):
        from agent.history_commentary import commentary_enabled
        from agent.redact_phone_policy import display_revision, redaction_batch
        with redaction_batch({}):
            return ('unstable' not in self.policy
                    and ('redaction' not in self.policy or self.policy['redaction'] == display_revision())
                    and ('commentary' not in self.policy or self.policy['commentary'] == commentary_enabled()))

    def window(self, cursor, latest, count):
        from gateway.session_controls import display_projection
        rows, keys, more, edge, segments, earlier = pages._window(
            self.store, self.target, latest, cursor, count, **self.options)
        if not rows:
            return [], edge, more
        handoffs = page_handoffs(self.store, rows, segments, earlier)
        entries = pages._entries(rows, handoffs, pages._items(rows, keys, handoffs, False, None))
        projected = project_entries(entries, lambda marked: display_projection(
            marked, self.home, image_urls=False, before_projection=self.capture))
        return [pages._bounded(row, pages.PAGE_BYTES - 2) if pages._size([row]) > pages.PAGE_BYTES else row
                for row in projected if row.get('row_id')], edge, more

    def group(self, position, durable):
        rows, edge, _ = self.window((position, durable, 0), False, 1)
        return rows, edge

    def locate(self, row_id, expected=None):
        durable = row_id
        if self.loaded:
            _, ids, uids = self.loaded
            durable = next((d for d, (_, current) in zip(ids, uids) if current == row_id), row_id)
        group, edge = self.group(0, durable)
        return next(((group, edge, i) for i, row in enumerate(group)
                     if row['row_id'] == row_id and (expected is None or _key(row) == expected)), None)

    def fallback_ids(self, bound):
        if self.loaded:
            ids = sorted({current for _, current in self.loaded[2] if current})
            yield from (i for i in reversed(ids) if i <= bound)
            yield from (i for i in ids if i > bound)
            return
        for latest, start in ((True, bound), (False, bound + 1)):
            while pages._uint(start):
                row_id = self.store.messages.transcript_anchor_id(self.target, start, latest=latest)
                if row_id is None:
                    break
                yield row_id
                start = row_id - 1 if latest else row_id + 1

    def replies(self, after_id, since_ms):
        if self.loaded:
            rows, ids, _ = self.loaded
            for row, durable in zip(rows, ids):
                if _later(row, after_id, since_ms):
                    yield self.group(durable, durable)
        else:
            start = 0
            while (slot := self.store.messages.transcript_reply_slot(self.target, after_id, since_ms, start)) is not None:
                yield self.group(slot, 0)
                start = slot + 1

    def resolve(self, query):
        if anchor := query.get('anchor'):
            if found := self.locate(anchor['row_id'], anchor):
                return 0, found
            for row_id in self.fallback_ids(anchor['row_id']):
                if found := self.locate(row_id):
                    return -1, found
            return -1, None
        matched, after_id = -1, 0
        for index, key in enumerate(query.get('keys', ())):
            if self.locate(key['row_id'], key):
                matched, after_id = index, key['row_id']
                break
        since_ms = query.get('since_ms')
        for group, edge in self.replies(after_id, since_ms):
            for i, row in enumerate(group):
                if row.get('text') and row['row_kind'] == 'message' and _later(row, after_id, since_ms):
                    return matched, (group, edge, i)
        return matched, None

    def neighbors(self, edge, order, count, initial):
        latest = order == 'latest'
        rows = list(reversed(initial)) if latest else initial
        remaining = pages.PAGE_BYTES - sum(pages._size(row) + 2 for row in rows)
        while len(rows) <= count:
            side, edge, more = self.window(edge, latest, 64)
            for row in reversed(side) if latest else side:
                remaining -= pages._size(row) + 2
                if remaining < 0 or len(rows) == count:
                    return rows, True
                rows.append(row)
            if not more or edge is None:
                break
        return rows[:count], len(rows) > count

    def result(self, query):
        matched, found = self.resolve(query)
        result = {'rows': [], 'reset': True, 'next_cursor': None, 'matched': matched, 'next': None,
                  'has_before': False, 'has_after': False}
        if not found:
            return result
        group, edge, i = found
        anchor = group[i]
        result['next'] = _key(anchor)
        if 'before' in query or 'after' in query:
            left, older = self.neighbors(edge, 'latest', query.get('before', 0), group[:i])
            right, newer = self.neighbors(edge, 'oldest', query.get('after', 0), group[i + 1:])
            while pages._size([*left, anchor, *right]) > 2 * pages.PAGE_BYTES and (left or right):
                if len(left) > len(right):
                    del left[len(left) // 2:]
                    older = True
                else:
                    del right[len(right) // 2:]
                    newer = True
            result.update(rows=[*reversed(left), anchor, *right], has_before=older, has_after=newer)
        return result


def read_seek(store, target, home, query, child_lineage=None):
    from agent.reasoning_projection import owning_home
    from agent.redact_phone_policy import redaction_batch
    for _ in range(pages._STABLE_READS):
        with store.messages.read_snapshot() as consistent, owning_home(home), redaction_batch({}):
            lineage = child_lineage or store.lineage.resume_lineage_ids(target)
            whole = pages._scope(store, target, lineage)
            if whole is not None:
                token = store.messages.transcript_token(lineage)
                if token is None:
                    raise AuthorityRefusal('storage_unavailable', detail='no transcript revision')
                projection = _Projection(store, target, lineage, whole, home)
                result = projection.result(query)
                if projection.stable() and consistent():
                    proof = json.dumps([target, lineage, whole, token], default=str)
                    return {**result, 'revision': hashlib.sha256(proof.encode()).hexdigest()}
        if whole is None:
            pages._whole_lineage(store, target, lineage)
    raise AuthorityRefusal('storage_unavailable', detail='the transcript kept changing')
