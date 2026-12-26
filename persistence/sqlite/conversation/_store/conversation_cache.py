"""Replay projections kept per conversation revision.

A busy gateway reads the same unchanged transcripts over and over (a transcript load per hub open, a
subagent continued, a lane resumed), and each read fetched and decoded every row again. A read now first
takes the revision of what it would load: the lineage, the active rows' count and highest id, and the
write-side counters every row write moves (``sessions.transcript_revision`` and
``session_listing_revisions``, kept by triggers whoever wrote). While that holds, the projection decoded
for it is handed out again, with its JSON values copied so a caller's edits never reach another reader.
"""
from __future__ import annotations

import dataclasses
import threading
import weakref
from collections import OrderedDict
from typing import Any, Callable, Hashable

from persistence.sqlite._holder import StoreHolder
from persistence.sqlite.conversation._store.messages import _resume_lineage_ids
from persistence.sqlite.conversation._store.sql_common import _placeholders

ROWS = 20000
LARGEST = 4000

_JSON_FIELDS = ("content", "tool_call_uids", "display_metadata", "tool_calls", "reasoning_details",
                "codex_reasoning_items", "codex_message_items", "retired_durable_rows")


class _Cache:
    def __init__(self) -> None:
        self.lock = threading.Lock()
        self.entries: OrderedDict[Hashable, tuple[tuple, tuple]] = OrderedDict()
        self.rows = 0


_CACHES: weakref.WeakKeyDictionary[StoreHolder, _Cache] = weakref.WeakKeyDictionary()
_CACHES_LOCK = threading.Lock()


def _cache_of(holder: StoreHolder) -> _Cache:
    with _CACHES_LOCK:
        cache = _CACHES.get(holder)
        if cache is None:
            cache = _CACHES[holder] = _Cache()
        return cache


def revision(holder: StoreHolder, session_id: str, include_ancestors: bool) -> tuple:
    """What any write to the rows a conversation read of *session_id* loads moves (any view of them)."""
    ids = _resume_lineage_ids(holder, session_id) if include_ancestors else [session_id]
    marks = _placeholders(ids)
    row = holder._read_one(
        f"SELECT (SELECT COUNT(*) FROM messages WHERE session_id IN ({marks}) AND active = 1), "
        f"(SELECT COALESCE(MAX(id), 0) FROM messages WHERE session_id IN ({marks})), "
        f"(SELECT COALESCE(SUM(transcript_revision), 0) FROM sessions WHERE id IN ({marks})), "
        f"(SELECT COALESCE(SUM(revision), 0) FROM session_listing_revisions WHERE session_id IN ({marks}))",
        (*ids, *ids, *ids, *ids))
    return (tuple(ids), *(int(v) for v in row))


def _copy_json(value: Any) -> Any:
    if isinstance(value, dict):
        return {k: _copy_json(v) for k, v in value.items()}
    if isinstance(value, list):
        return [_copy_json(v) for v in value]
    if isinstance(value, tuple):
        return tuple(_copy_json(v) for v in value)
    return value


def _frozen(messages: tuple) -> tuple:
    """Each message with the field values and the positions of its JSON values, to copy those alone."""
    out = []
    for message in messages:
        names = [f.name for f in dataclasses.fields(message)]
        values = tuple(getattr(message, name) for name in names)
        json_at = tuple(i for i, name in enumerate(names)
                        if name in _JSON_FIELDS and values[i] and isinstance(values[i], (dict, list, tuple)))
        out.append((message, values, json_at))
    return tuple(out)


def _own(frozen: tuple) -> tuple:
    out = []
    for message, values, json_at in frozen:
        if not json_at:
            out.append(message)
            continue
        fresh = list(values)
        for i in json_at:
            fresh[i] = _copy_json(fresh[i])
        out.append(type(message)(*fresh))
    return tuple(out)


def cached_conversation(holder: StoreHolder, session_id: str, request_key: Hashable, include_ancestors: bool,
                        read: Callable[[], tuple]) -> tuple:
    """``read()``'s projection of *session_id*, read again only when the conversation's revision moved."""
    cache = _cache_of(holder)
    key = (session_id, request_key)
    current = revision(holder, session_id, include_ancestors)
    with cache.lock:
        hit = cache.entries.get(key)
        if hit is not None and hit[0] == current:
            cache.entries.move_to_end(key)
            frozen = hit[1]
        else:
            frozen = None
    if frozen is not None:
        return _own(frozen)
    messages = read()
    if len(messages) > LARGEST:
        return messages
    frozen = _frozen(messages)
    with cache.lock:
        old = cache.entries.pop(key, None)
        if old is not None:
            cache.rows -= len(old[1])
        cache.entries[key] = (current, frozen)
        cache.rows += len(frozen)
        while cache.rows > ROWS:
            _, (_, dropped) = cache.entries.popitem(last=False)
            cache.rows -= len(dropped)
    return _own(frozen)
