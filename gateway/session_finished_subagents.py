"""The finished subagents of one chat, read from stored data for ``subagent.list``.

The live roster forgets a child when it ends and dies with a reload, so a viewer that reopened a chat saw
only the running ones. A delegated child is a stored session of its own (``source='subagent'``, stamped with
``_subagent_id`` and the goal it was given, ``tools/delegate_tool_sessions.py``); the durable subagent record
(``resumable_subagents``) adds how it ended. Only children that descend from this conversation through
delegate and compression hops are named: the walk starts at the conversation, so another chat's children,
whatever their markers say, are never reached.

The list is paged: a chat can own over a thousand finished children, and a viewer asks for one page at a time. Pages
are keyset pages (``persistence.conversation.lineage.delegate_finished_page``) ordered ``(ended_at, id)``
descending; the cursor is an opaque encoding of the last row's key and names the chat and the list it belongs to, so a
cursor never shifts when rows finish between fetches and one from elsewhere is refused (``invalid_cursor``).
"""
import base64
import binascii
import json
import sys
from collections import OrderedDict
from threading import Lock

from persistence.conversation.messages import TranscriptRead
from persistence.core.errors import AuthorityRefusal
from persistence.core.identity import SessionId
from tools.delegate_tool_sessions import BRIEF_GOAL_KEY, SUBAGENT_ID_KEY

_STOPPED_REASONS = frozenset({'interrupted', 'stopped', 'cancelled'})


def _outcome(row, record):
    """``(status, stop_cause, failure_reason)`` of an ended child: the durable record's word first, else what its
    stored session says (a session ended by close completed; one never ended was cut off)."""
    document = getattr(record, 'document', None) or {}
    status = document.get('outcome')
    if not isinstance(status, str) or not status or status == 'running':
        if row.ended_at is None:
            status = 'unknown'
        else:
            status = 'interrupted' if row.end_reason in _STOPPED_REASONS else 'completed'
    cause = getattr(record, 'stop_cause', None)
    reason = document.get('failure_reason')
    return status, cause if isinstance(cause, str) and cause else None, reason if isinstance(reason, str) and reason else None


def _ledger_records(store, subagent_ids, on_read_error):
    try:
        return store.coordination.get_subagents(subagent_ids=subagent_ids)
    except Exception as exc:
        if on_read_error is not None:
            on_read_error(exc)
        return {}


DEFAULT_PAGE = 50
TITLE_CHARS = 160
MAX_PAGE = 200


def page_size(value):
    """The page size a viewer asked for: absent is :data:`DEFAULT_PAGE`; a count is held to ``1..MAX_PAGE``."""
    if value is None:
        return DEFAULT_PAGE
    if isinstance(value, bool) or not isinstance(value, int):
        raise AuthorityRefusal('invalid_params', field='finished_limit')
    return max(1, min(value, MAX_PAGE))


def encode_cursor(kind, scope, key, row_id):
    """The opaque cursor of a page ending at ``(key, row_id)`` of list *kind* in chat *scope*."""
    raw = json.dumps([kind, str(scope), key, row_id], separators=(',', ':')).encode()
    return base64.urlsafe_b64encode(raw).rstrip(b'=').decode()


def decode_cursor(cursor, kind, scope):
    """``(key, row_id)`` of a cursor made by :func:`encode_cursor` for this list and chat; None for no cursor.
    Anything else (undecodable, another list's, another chat's) is refused as ``invalid_cursor``."""
    if cursor is None:
        return None
    try:
        if not isinstance(cursor, str) or not cursor:
            raise ValueError
        raw = base64.urlsafe_b64decode(cursor + '=' * (-len(cursor) % 4))
        found_kind, found_scope, key, row_id = json.loads(raw)
        if (found_kind, found_scope) != (kind, str(scope)) or isinstance(key, bool) or not isinstance(key, (int, float)) \
                or not isinstance(row_id, str) or not row_id:
            raise ValueError
    except (ValueError, TypeError, binascii.Error):
        raise AuthorityRefusal('invalid_cursor', field='finished_after') from None
    return float(key), row_id


def _revision_size(value):
    return sys.getsizeof(value) + (sum(map(_revision_size, value)) if isinstance(value, tuple) else 0)


class FinishedRowsCache:
    MAX_BYTES = 16 * 1024 * 1024

    def __init__(self):
        self.lock = Lock()
        self.entries = OrderedDict()
        self.size = 0
        self.stamps = OrderedDict()

    def stamp(self, target, generation):
        with self.lock:
            entry = self.stamps.get(target)
            if entry is not None and entry[0] == generation:
                self.stamps.move_to_end(target)
                return entry[1]
        return None

    def remember(self, target, generation, stamp):
        if _revision_size(stamp) > 32768:
            return
        with self.lock:
            self.stamps[target] = generation, stamp
            self.stamps.move_to_end(target)
            if len(self.stamps) > 128:
                self.stamps.popitem(last=False)

    def read(self, scope, fallback, cacheable, page_rows, load):
        keys = {r.session_id: (scope, r.row_token if r.row_token is not None else fallback, r.session_id)
                for r in page_rows}
        if not cacheable():
            return load(list(keys))
        rows, missing = {}, []
        with self.lock:
            for tip, key in keys.items():
                entry = self.entries.get(key)
                if entry is None:
                    missing.append(tip)
                else:
                    self.entries.move_to_end(key)
                    rows[tip] = entry[0]
        if missing:
            found = load(missing)
            if not cacheable():
                return load(list(keys)) if rows else found
            rows.update(found)
            additions = [(keys[tip], row, _revision_size(keys[tip]) + sys.getsizeof(row)
                          + sum(map(sys.getsizeof, row.values()) if row is not None else ()))
                         for tip, row in found.items()]
            with self.lock:
                for key, row, size in additions:
                    if size > self.MAX_BYTES:
                        continue
                    if old := self.entries.pop(key, None):
                        self.size -= old[1]
                    self.entries[key] = row, size
                    self.size += size
                while len(self.entries) > 4096 or self.size > self.MAX_BYTES:
                    _, (_, size) = self.entries.popitem(last=False)
                    self.size -= size
        return {tip: None if row is None else dict(row) for tip, row in rows.items()}


def finished_rows_cache_for(authority):
    return (getattr(authority, '_finished_rows_cache', None)
            or authority.__dict__.setdefault('_finished_rows_cache', FinishedRowsCache()))


def finished_subagents(store, conversation_ids, live_ids, *, scope, limit=DEFAULT_PAGE, after=None,
                       on_read_error=None, cached_rows=None):
    """``(rows, total, next_cursor)``: one page of the children of *conversation_ids* (the chat's stored segments)
    that no longer run, newest first, then how many the chat has in all and the cursor of the page after this one
    (None on the last page). *live_ids* are the subagents the live roster already names; *after* is a cursor."""
    key = decode_cursor(after, 'subagent', scope)
    page = store.lineage.delegate_finished_page(
        [SessionId(c) for c in conversation_ids], limit=limit, after=key, exclude_subagent_ids=sorted(live_ids))
    tips = [found.session_id for found in page.rows]

    def load(missing):
        return _finished_rows(store, missing, on_read_error)

    rows = cached_rows(page.rows, load) if cached_rows is not None else load(tips)
    last = page.rows[-1] if page.rows else None
    next_cursor = encode_cursor('subagent', scope, last.sort_time, str(last.session_id)) if page.more and last else None
    return [rows[tip] for tip in tips if rows[tip] is not None], page.total, next_cursor


def _finished_rows(store, tips, on_read_error):
    sessions = dict(store.sessions.get_compact_many(tips, with_parents=True)) if tips else {}
    parents = {sessions[tip].parent_session_id for tip in tips if tip in sessions and sessions[tip].parent_session_id}
    for sid in parents.union(tips):
        sessions.setdefault(sid, None)

    def get_session(sid):
        if sid not in sessions:
            sessions[sid] = store.sessions.get(sid, compact=True)
        return sessions[sid]

    chains = {str(tip): _chain(store, tip, sessions) for tip in tips}
    segments = {str(tip): _segments(chain, get_session) for tip, chain in chains.items()}
    ids = [sid for rows in segments.values() if (sid := _subagent_id(rows)) is not None]
    records = _ledger_records(store, ids, on_read_error) if ids else {}
    return {tip: _row(store, segments[str(tip)], records, get_session, on_read_error) for tip in tips}


def _first_line_of_brief(store, session_id, on_read_error):
    """A short title for a child stored with no goal stamp: the first line of its first message (what it was asked),
    cut to :data:`TITLE_CHARS`; '' when it has none."""
    try:
        rows = store.messages.read_transcript(session_id, TranscriptRead(limit=1))
    except Exception as exc:
        if on_read_error is not None:
            on_read_error(exc)
        return ''
    text = rows[0].content if rows and rows[0].role == 'user' else ''
    for line in (text if isinstance(text, str) else '').splitlines():
        if line.strip():
            line = line.strip()
            return line if len(line) <= TITLE_CHARS else line[:TITLE_CHARS - 1].rstrip() + '\u2026'
    return ''


def _chain(store, tip, sessions):
    """The compression chain from *tip*: a page tip that did not end by compression continues into nothing, so only
    a tip that did is walked."""
    found = sessions.get(tip)
    if found is not None and found.end_reason != 'compression':
        return (tip,)
    return store.lineage.chain(SessionId(tip))


def _segments(chain, get_session):
    rows = [get_session(sid) for sid in chain]
    return sorted((r for r in rows if r is not None and r.source == 'subagent'),
                  key=lambda r: (r.started_at, str(r.session_id)))


def _subagent_id(rows):
    return next((r.model_config.get(SUBAGENT_ID_KEY) for r in reversed(rows)
                 if isinstance(r.model_config.get(SUBAGENT_ID_KEY), str) and r.model_config[SUBAGENT_ID_KEY]), None)


def _row(store, rows, records, get_session, on_read_error):
    """The roster row of the subagent whose stored segments are *rows*, with its goal and how it ended."""
    if not rows:
        return None
    first, tip = rows[0], rows[-1]
    subagent_id = _subagent_id(rows)
    if subagent_id is None:
        return None
    status, cause, reason = _outcome(tip, records.get(subagent_id))
    goal = first.model_config.get(BRIEF_GOAL_KEY)
    if not isinstance(goal, str) or not goal.strip():
        goal = _first_line_of_brief(store, first.session_id, on_read_error)
    parent = get_session(first.parent_session_id) if first.parent_session_id else None
    parent_id = parent.model_config.get(SUBAGENT_ID_KEY) if parent is not None and parent.source == 'subagent' else None
    return {
        'subagent_id': subagent_id, 'parent_id': parent_id if isinstance(parent_id, str) and parent_id else None,
        'goal': goal if isinstance(goal, str) else '', 'model': tip.model, 'started_at': first.started_at,
        'ended_at': tip.ended_at, 'status': status, 'stop_cause': cause, 'failure_reason': reason,
        'tool_count': sum(int(r.tool_call_count or 0) for r in rows), 'child_session_id': str(tip.session_id)}
