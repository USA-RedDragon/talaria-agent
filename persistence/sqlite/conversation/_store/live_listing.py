import json
import sqlite3
from collections import OrderedDict
from threading import Lock
from types import MappingProxyType
from typing import NamedTuple

from persistence.conversation.sessions import LiveListingFacts, LiveListingRow, PendingAdmissionRef
from persistence.sqlite._state.trash import not_trashed_sql
from .local import POLICY_PREFIX
from .session_list import _ROW_REVISION_TRIGGERS
from .sql_common import _in_one_read


_TARGET_JOINS = """
LEFT JOIN state_meta m ON m.key = ? || s.id
LEFT JOIN sessions t ON t.id = CASE WHEN json_valid(m.value) THEN json_extract(m.value, '$.entry.session_id') END
"""
_ROWS_SQL = f"""
SELECT s.id, s.source, s.title, s.started_at, s.ended_at, s.message_count, s.model, s.hidden,
       s.archived, s.runtime_revision, s.runtime_generation, t.ended_at
FROM sessions s {_TARGET_JOINS}
WHERE s.id IN (SELECT value FROM json_each(?)) AND {not_trashed_sql('s')}
"""
_PENDING_FROM = """
FROM session_admissions
WHERE target_session_id IN ({ids}) AND status IN ('queued','started','unknown') ORDER BY seq
"""
_PENDING_SQL = 'SELECT target_session_id, admission_id, seq, status ' + _PENDING_FROM.format(ids='SELECT value FROM json_each(?)')
_MAX_ROWS = 4096
_MAX_BATCHES = 4
_MAX_BATCH_INPUT = 128 * 1024
_MAX_PROBE_SIZE = 512 * 1024
_MAX_VALUE_SIZE = 1024
_PROBE_SQL = f"""
WITH requested AS MATERIALIZED (SELECT value FROM json_each(?)),
     visible AS MATERIALIZED (
         SELECT s.id, COALESCE(r.compact_revision, 0) AS revision,
                CASE WHEN length(CAST(t.id AS BLOB)) > {_MAX_VALUE_SIZE} THEN 1 ELSE t.id END AS target,
                COALESCE(tr.compact_revision, 0) AS target_revision
         FROM sessions s
         LEFT JOIN session_row_revisions r ON r.session_id = s.id
         {_TARGET_JOINS}
         LEFT JOIN session_row_revisions tr ON tr.session_id = t.id
         WHERE s.id IN (SELECT value FROM requested) AND {not_trashed_sql('s')}
         ORDER BY s.id),
     pending AS MATERIALIZED (
         SELECT CASE WHEN length(CAST(target_session_id AS BLOB)) <= {_MAX_VALUE_SIZE} THEN target_session_id END AS sid,
                CASE WHEN length(CAST(admission_id AS BLOB)) <= {_MAX_VALUE_SIZE} THEN admission_id END AS admission,
                seq, status
         {_PENDING_FROM.format(ids='SELECT value FROM requested')} LIMIT {_MAX_ROWS + 1})
SELECT schema_version,
       (SELECT count(*) FROM sqlite_master WHERE type = 'trigger' AND name IN (?, ?)),
       CASE WHEN (SELECT count(*) = count(CASE WHEN typeof(target) != 'integer' THEN 1 END) AND
                         total(64 + length(CAST(json_quote(id) AS BLOB)) + length(CAST(json_quote(target) AS BLOB)))
                         <= {_MAX_PROBE_SIZE} FROM visible)
            THEN (SELECT json_group_array(json_array(id, revision, target, target_revision)) FROM visible) END,
       CASE WHEN (SELECT count(*) <= {_MAX_ROWS} AND count(*) = count(sid) AND count(*) = count(admission) AND
                         total(64 + length(CAST(json_quote(sid) AS BLOB)) + length(CAST(json_quote(admission) AS BLOB)) +
                               length(CAST(json_quote(status) AS BLOB))) <= {_MAX_PROBE_SIZE} FROM pending)
            THEN (SELECT json_group_array(json_array(sid, admission, seq, status)) FROM pending) END
FROM pragma_schema_version
"""


class _Row(NamedTuple):
    revision: tuple
    value: LiveListingRow


class _Cache:
    def __init__(self):
        self.rows: OrderedDict = OrderedDict()
        self.batches: OrderedDict = OrderedDict()
        self.lock = Lock()

    def batch(self, ids, stamp):
        with self.lock:
            entry = self.batches.get(ids)
            if entry is not None and entry[0] == stamp:
                self.batches.move_to_end(ids)
                return entry[1]
        return None

    def partition(self, revisions):
        rows = {}
        misses = []
        with self.lock:
            for sid, revision in revisions.items():
                entry = self.rows.get(sid)
                if entry is not None and entry.revision == revision:
                    rows[sid] = entry.value
                    self.rows.move_to_end(sid)
                else:
                    misses.append(sid)
        return rows, misses

    def save(self, ids, stamp, revisions, fresh, facts):
        eligible = {sid: _Row(revisions[sid], row) for sid, row in fresh.items() if _fits(row, revisions[sid][2])}
        with self.lock:
            for sid, entry in eligible.items():
                self.rows[sid] = entry
                self.rows.move_to_end(sid)
            while len(self.rows) > _MAX_ROWS:
                self.rows.popitem(last=False)
            if len(eligible) == len(fresh):
                self.batches[ids] = stamp, facts
                self.batches.move_to_end(ids)
                if len(self.batches) > _MAX_BATCHES:
                    self.batches.popitem(last=False)


def _fits(row, target):
    values = (target, row.id, row.source, row.title, row.ended_at, row.message_count, row.model, row.target_ended_at)
    return sum(len(value) for value in values if isinstance(value, (str, bytes))) <= _MAX_VALUE_SIZE


def _rows(conn, ids):
    return {sid: LiveListingRow(sid, source or '', title, float(started or 0.0), ended, count, model,
                               bool(hidden), bool(archived), int(runtime_revision or 0), int(generation or 0), target_ended)
            for sid, source, title, started, ended, count, model, hidden, archived, runtime_revision, generation, target_ended
            in conn.execute(_ROWS_SQL, (POLICY_PREFIX, ids))}


def _facts(rows, admissions):
    pending = {}
    for sid, admission_id, seq, status in admissions:
        pending.setdefault(sid, []).append(PendingAdmissionRef(admission_id, int(seq), status))
    return LiveListingFacts(MappingProxyType(rows), MappingProxyType({sid: tuple(refs) for sid, refs in pending.items()}))


def _probe(conn, ids):
    try:
        schema, triggers, rows, pending = conn.execute(_PROBE_SQL, (ids, POLICY_PREFIX, *_ROW_REVISION_TRIGGERS)).fetchone()
    except sqlite3.OperationalError as exc:
        if str(exc) == 'no such table: session_row_revisions' or 'JSON cannot hold BLOB values' in str(exc):
            return None
        raise
    except sqlite3.DataError as exc:
        if exc.sqlite_errorcode == sqlite3.SQLITE_TOOBIG:
            return None
        raise
    if triggers == len(_ROW_REVISION_TRIGGERS) and rows is not None and pending is not None:
        return schema, rows, pending
    return None


def live_listing_facts(holder, session_ids):
    ids = tuple(dict.fromkeys(session_ids))
    if not ids:
        return _facts({}, ())
    packed_ids = json.dumps(ids)
    cache = holder.__dict__.get('_live_listing_rows')
    if cache is None:
        cache = holder.__dict__.setdefault('_live_listing_rows', _Cache())

    cacheable = len(ids) <= _MAX_ROWS and len(packed_ids) <= _MAX_BATCH_INPUT

    def read(conn):
        stamp = _probe(conn, packed_ids) if cacheable else None
        if stamp is None:
            from gateway.rpc_latency import note_count
            note_count('live_fallback_rows', len(ids))
            pending = conn.execute(_PENDING_SQL, (packed_ids,)).fetchall()
            return _facts(_rows(conn, packed_ids), pending)
        batch = cache.batch(ids, stamp)
        if batch is not None:
            return batch
        schema, packed_rows, packed_pending = stamp
        revisions = {sid: (schema, rev, target, target_rev) for sid, rev, target, target_rev in json.loads(packed_rows)}
        rows, misses = cache.partition(revisions)
        fresh = _rows(conn, json.dumps(misses)) if misses else {}
        rows.update(fresh)
        facts = _facts({sid: rows[sid] for sid in revisions}, json.loads(packed_pending))
        cache.save(ids, stamp, revisions, fresh, facts)
        return facts

    return _in_one_read(holder, read)
