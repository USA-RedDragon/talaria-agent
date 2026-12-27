"""Per-segment compression tip and title projections with a durable revision fence."""

import json
import sqlite3
import threading
from collections import OrderedDict
from contextlib import contextmanager
from typing import NamedTuple, Sequence

from persistence import SessionId
from persistence.sqlite._compression_revisions import _IDENTITY_SQL, verified_compression_schema
from persistence.sqlite._holder import StoreHolder
from persistence.sqlite._state.trash import not_trashed_sql
from . import compression

_REVISION_COLUMN = "CASE WHEN s.id IS NOT NULL THEN COALESCE(r.revision, x'') END"
_REVISION_JOINS = 'LEFT JOIN session_compression_revisions r ON r.session_id = s.id'
_TIP_REVISION_SQL = (
    f'SELECT {_IDENTITY_SQL}, {_REVISION_COLUMN} FROM sessions s {_REVISION_JOINS} '
    "WHERE s.id = ? AND s.end_reason = 'compression'"
)
_BATCH_REVISION_SQL = (
    f'SELECT {_IDENTITY_SQL}, {_REVISION_COLUMN}, j.value, s.end_reason FROM json_each(?) j '
    f'LEFT JOIN sessions s ON s.id = j.value {_REVISION_JOINS}'
)
_TITLES_SQL = ('SELECT s.id, s.title FROM sessions s WHERE s.id IN (SELECT value FROM json_each(?)) '
               f"AND typeof(s.title) = 'text' AND {not_trashed_sql('s')}")


class _Tip(NamedTuple):
    revision: tuple
    tip: str
    facts: tuple[str, str] | None = None


class _Tips:
    MAX = 4096

    def __init__(self):
        self.entries: OrderedDict[str, _Tip] = OrderedDict()
        self.schema_proof: tuple[tuple, bool] | None = None
        self.lock = threading.Lock()

    def verifies(self, conn, identity):
        if identity[2] is None:
            return False
        with self.lock:
            known = self.schema_proof
        if known is not None and known[0] == identity:
            return known[1]
        verified = verified_compression_schema(conn, identity)
        with self.lock:
            self.schema_proof = identity, verified
        return verified

    def get_one(self, sid, revision):
        with self.lock:
            entry = self.entries.get(sid)
            if entry is not None and entry.revision == revision:
                self.entries.move_to_end(sid)
                return entry
        return None

    def get(self, revisions):
        with self.lock:
            hits = {}
            for sid, revision in revisions:
                entry = self.entries.get(sid)
                if entry is not None and entry.revision == revision:
                    self.entries.move_to_end(sid)
                    hits[sid] = entry
            return hits

    def put(self, entries):
        with self.lock:
            for sid, entry in entries.items():
                self.entries[sid] = entry
                self.entries.move_to_end(sid)
            while len(self.entries) > self.MAX:
                self.entries.popitem(last=False)


def _cache(holder) -> _Tips:
    return holder.__dict__.get('_compression_tips') or holder.__dict__.setdefault('_compression_tips', _Tips())


def _revision_rows(conn, sql, param):
    try:
        return conn.execute(sql, (param,)).fetchall()
    except sqlite3.OperationalError as exc:
        if str(exc) not in {'no such table: session_compression_revisions', 'no such column: r.revision',
                            'no such column: r.session_id'}:
            raise
        return None


def _revision(row):
    return (*row[:4], compression._CHAIN_CAP)


def _walk(conn, session_id: str) -> str:
    if not session_id:
        return session_id
    last = session_id
    for (last,) in conn.execute(compression._chain_walk_sql(compression._CHAIN_CAP), (session_id,)):
        pass
    return last


def tip(holder, session_id: str) -> str:
    with holder._read_ctx() as conn:
        if not isinstance(holder, StoreHolder):
            return _walk(conn, session_id)
        rows = _revision_rows(conn, _TIP_REVISION_SQL, session_id)
        if rows == []:
            return session_id
        if not rows:
            return _walk(conn, session_id)
        cache = _cache(holder)
        if not cache.verifies(conn, tuple(rows[0][:3])):
            return _walk(conn, session_id)
        revision = _revision(rows[0])
        cached = cache.get_one(session_id, revision)
        if cached is not None:
            return cached.tip
        current = _walk(conn, session_id)
        rows = _revision_rows(conn, _TIP_REVISION_SQL, session_id)
        if rows and _revision(rows[0]) == revision:
            cache.put({session_id: _Tip(revision, current)})
        return current


@contextmanager
def _read_transaction(conn):
    began = not conn.in_transaction
    if began:
        conn.execute('BEGIN')
    try:
        yield
    finally:
        if began and conn.in_transaction:
            conn.execute('ROLLBACK')


def tip_titles(holder, session_ids: Sequence[SessionId]) -> dict[SessionId, tuple[SessionId, str]]:
    """Return the tip and visible title (tip first, then root) from one SQLite snapshot."""
    ids = dict.fromkeys(session_ids)
    if not ids:
        return {}
    cache = _cache(holder)
    with holder._read_ctx() as conn, _read_transaction(conn):
        rows = _revision_rows(conn, _BATCH_REVISION_SQL, json.dumps(list(ids)))
        valid = rows and cache.verifies(conn, tuple(rows[0][:3]))
        revisions = {row[4]: _revision(row) for row in rows} if valid else {}
        terminal = {row[4] for row in rows or () if row[5] != 'compression'}
        cached = cache.get(revisions.items())
        tips = {sid: cached[sid].tip if sid in cached else sid if sid in terminal else _walk(conn, sid) for sid in ids}
        relevant = list(dict.fromkeys([*ids, *tips.values()]))
        titles = dict(conn.execute(_TITLES_SQL, (json.dumps(relevant),)))
        facts = {}
        updated = {}
        for sid, tip_id in tips.items():
            title = (titles.get(tip_id) or titles.get(sid) or '')[:200]
            entry = cached.get(sid)
            if entry is not None and entry.facts is not None and entry.facts[1] == title:
                facts[sid] = entry.facts
            else:
                facts[sid] = SessionId(tip_id), title
                if sid in revisions:
                    updated[sid] = _Tip(revisions[sid], tip_id, facts[sid])
        if updated:
            cache.put(updated)
        return facts
