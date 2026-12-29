"""Shift a latest-order page across an append without reprojecting its overlapping rows."""
import json
from collections import OrderedDict
from typing import NamedTuple

from session_rules.transcript_metrics import current, measure, shift_count


class Fragment(NamedTuple):
    key: tuple
    role: str
    wire: bytes
    width: int


class Packed(NamedTuple):
    key: tuple
    role: str
    block: bytes
    index: int
    width: int


@measure('compression')
def pack(parts):
    from gateway.session_poll_cache import _page_codec

    if sum(len(part.wire) for part in parts) < 16384:
        return parts, 0
    block = _page_codec.compress(b'\n'.join(part.wire for part in parts), 1)
    return [Packed(part.key, part.role, block, i, part.width) for i, part in enumerate(parts)], len(block) + 64


@measure('compression')
def unpack(parts):
    from gateway.session_poll_cache import _page_codec

    block = None
    for i, part in enumerate(parts):
        if isinstance(part, Packed):
            if block is not part.block:
                block = part.block
                rows = _page_codec.decompress(block).split(b'\n')
            parts[i] = Fragment(part.key, part.role, rows[part.index], part.width)
    return parts


@measure('encode')
def fragments(source, keys, handoffs, items, projected):
    """Each item links to the cursor just after it, including a split carrier's remaining slots."""
    from agent.server_tool_events import SERVER_TOOLS
    from gateway.session_stored_reads import ROW_KIND_COMPACTION
    from session_rules.turns import is_compaction_summary_message

    pending = set()
    result = []
    index = 0
    for i, slot in reversed(items):
        key = (*keys[i], slot) if slot else keys[i]
        row = source[i]
        handoff = slot < len(handoffs[i])
        role = ROW_KIND_COMPACTION if handoff else row.get('role')
        metadata = row.get('display_metadata')
        if ((isinstance(metadata, dict) and SERVER_TOOLS in metadata)
                or (row.get('tool_calls') and is_compaction_summary_message(row))):
            return None
        if role == 'tool':
            if not row.get('tool_call_id') or row['tool_call_id'] not in pending:
                return None
        else:
            pending = {call.get('id') for call in row.get('tool_calls') or ()
                       if role == 'assistant' and isinstance(call, dict)}
        shown = projected[index] if index < len(projected) else None
        if handoff and shown is not handoffs[i][slot]:
            return None
        if handoff or (shown and shown.get('row_kind') == 'message' and shown.get('role') == role and (
                (role == 'tool' and row['tool_call_id'] == shown.get('tool_call_id'))
                or (role != 'tool' and row['_row_id'] == shown.get('row_id')))):
            if shown.get('truncated'):
                return None
            text = json.dumps(shown, ensure_ascii=False)
            width = len(text) if text.isascii() else len(json.dumps(shown))
            wire = text.encode('utf-8', 'surrogatepass')
            index += 1
        elif role == 'tool':
            return None
        else:
            wire, width = b'', 0
        result.append(Fragment(key, role, wire, width))
    return result[::-1] if index == len(projected) else None


def valid_policy(home, policy):
    revision, enabled = policy
    if revision is None:
        return True
    from agent.history_commentary import commentary_enabled
    from agent.reasoning_projection import owning_home
    from agent.redact_phone_policy import display_revision, redaction_batch

    with owning_home(home), redaction_batch({}):
        return (enabled is None or enabled == commentary_enabled()) and revision == display_revision()


class Window:
    def __init__(self, scope, stamp):
        self.scope = scope
        self.stamp = stamp
        self.policy = (None, None)
        self.links = {}
        self.size = 512

    def page(self, after, count):
        found = []
        while len(found) < count and after in self.links:
            part = self.links[after]
            if part is None:
                return found, True
            found.append(part)
            after = part.key
        return found, self.links.get(after, False) is None

    def add(self, after, parts, end, growth, charge):
        if growth:
            self.links[parts[-1].key] = self.links[None]
        for part in parts:
            if after not in self.links or growth:
                if isinstance(part, Packed):
                    self.size += charge + 384
                    charge = 0
                else:
                    self.size += len(part.wire) + 384
                self.links[after] = part
            after = part.key
        if end:
            self.links[after] = None


class Windows:
    """Under the owning transcript cache lock. Each cursor links to the slot immediately before it."""

    def __init__(self):
        self.by_session = OrderedDict()
        self.size = 0

    def keep(self, identity, window, limit):
        self.by_session[identity] = window
        self.by_session.move_to_end(identity)
        self.size += window.size
        self.trim(limit)

    def trim(self, limit):
        while self.by_session and (self.size > limit or len(self.by_session) > 512):
            shift_count('evicted')
            self.size -= self.by_session.popitem(last=False)[1].size


class Shift:
    def __init__(self, cache, identity, scope, home):
        self.cache = cache
        self.identity = identity
        self.home = home
        self.scope = scope
        with cache.lock:
            old = cache.windows.by_session.get(identity)
            self.previous = old if old is not None and old.scope == self.scope else None
            if self.previous is None:
                shift_count('cold' if old is None else 'scope')
            self.previous_stamp = self.previous.stamp if self.previous else None
            self.previous_policy = self.previous.policy if self.previous else (None, None)
        self.policy = self.previous_policy

    def prepare(self, fence, target, after, count):
        self.after = after
        self.stamp, self.growth = fence(target, self.previous_stamp, after)
        if self.stamp is None:
            shift_count('unverified')
        elif self.previous_stamp is not None and self.growth is None:
            shift_count('rewrite' if self.previous_stamp[:2] != self.stamp[:2] else 'nonappend')
        elif self.growth:
            shift_count('growth_rows', self.growth)
            shift_count('midwalk' if after is not None else 'append')
        if self.growth and after is not None and after[0] <= self.previous_stamp[4]:
            self.stamp, self.growth = self.previous_stamp, 0
        if self.growth is None or (self.growth and after is not None):
            return [], False
        with self.cache.lock:
            old = self.previous
            if old is None or (old.stamp, old.policy) != (self.previous_stamp, self.previous_policy):
                return [], False
            found, end = old.page(after, count)
            if not found:
                shift_count('gap')
            else:
                shift_count('available_rows', len(found))
        return unpack(found), end

    def publish(self, parts, end, *, append=False):
        if not parts or self.stamp is None:
            return
        parts, charge = pack(parts)
        with self.cache.lock:
            windows = self.cache.windows
            old = windows.by_session.get(self.identity)
            if old is not self.previous and old is not None and old.scope == self.scope:
                return
            if old is self.previous and old is not None and (
                    old.stamp != self.previous_stamp or old.policy != self.previous_policy):
                return
            if old is self.previous and old is not None and (self.growth == 0 or append):
                window = old
                window.stamp = self.stamp
            elif append:
                return
            else:
                window = Window(self.scope, self.stamp)
            if old is not None:
                windows.size -= old.size
            window.policy = self.policy
            shift_count('saved')
            window.add(self.after, parts, end, append, charge)
            windows.keep(self.identity, window, self.cache.BYTES - self.cache.size - self.cache.scrub_size)

    def matches(self, tail):
        old = self.previous_policy
        new = tail.get('display_revision'), tail.get('commentary')
        if any(a is not None and b is not None and a != b for a, b in zip(old, new, strict=True)):
            return False
        self.policy = tuple(b if b is not None else a for a, b in zip(old, new, strict=True))
        return True

    def capture(self, tail, parts, end):
        if not parts or self.stamp is None:
            return
        if self.growth != 0 or not self.matches(tail) or not valid_policy(self.home, self.policy):
            self.growth = None
            self.policy = tail.get('display_revision'), tail.get('commentary')
        tail['publish'] = lambda: self.publish(parts, end)
        with measure('encode'):
            tail['encoded_rows'] = b', '.join(part.wire for part in reversed(parts) if part.wire).decode(
                'utf-8', 'surrogatepass')

    def replay(self, store, target, after, limit, count, tail, load):
        found, end = self.prepare(store.messages.transcript_append_fence, target, after, count)
        if not found:
            return None
        added = []
        if self.growth:
            boundary = next((i + 1 for i, part in enumerate(found) if part.role != 'tool'), 0)
            length = self.growth + boundary
            if not boundary or length > limit:
                return None
            fresh = {}
            load(length, tail=fresh, suffix=length)
            parts = fresh.get('parts')
            if not parts or not self.matches(fresh) or parts[self.growth:] != found[:boundary]:
                shift_count('boundary')
                return None
            added = parts[:self.growth]
        return self.serve(found, end, added, limit, tail)

    def serve(self, found, end, added, limit, tail):
        from gateway.session_stored_reads import PAGE_BYTES, _cut, _take, _TOOL_RUN

        items = (added + found)[:limit + _TOOL_RUN]
        roles = [part.role for part in items]
        taken = _take(roles, True, limit)
        if not taken or taken == limit + _TOOL_RUN or (not end and taken == len(items)):
            return None
        while True:
            chosen = [part for part in reversed(items[:taken]) if part.wire]
            if not chosen:
                return None
            if roles[taken - 1] == 'tool':
                return None
            if sum(part.width + 2 for part in chosen) <= PAGE_BYTES:
                break
            if taken == 1:
                return None
            taken = _cut(roles, True, taken)
        with measure('decode'):
            body = b', '.join(part.wire for part in chosen).decode('utf-8', 'surrogatepass')
            projected = json.loads('[' + body + ']')
        if not valid_policy(self.home, self.policy):
            shift_count('policy')
            return None
        if added:
            tail['publish'] = lambda: self.publish(added, False, append=True)
        if self.policy[0] is not None:
            tail.update(home=self.home, display_revision=self.policy[0], commentary=self.policy[1])
        tail.update(encoded_rows=body, fresh_rows=sum(bool(part.wire) for part in added))
        if (read := current.get()) is not None:
            read['rows_reused'] += sum(bool(part.wire) for part in found[:max(0, taken - len(added))])
        more = taken < len(added) + len(found) or not end
        return projected, items[taken - 1].key if more else None, 0
