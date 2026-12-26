"""The admission ledger's media reads and writes: the held paths, the transcript mentions, the settled media lists
and the durable retirement candidates. File checks and unlinks stay with the owner, after these return.
"""

from __future__ import annotations

import json
import re
import sqlite3
import threading
import weakref
from pathlib import Path

from persistence.sqlite._schema_ddl import MESSAGES_CONTENT_CHANGE_TRIGGERS
from persistence.sqlite._state.keys import prefix_range
from session_rules.media import hosted_document_references

__all__ = [
    "drop_retired_candidates",
    "history_mentions",
    "record_retired_media",
    "retired_candidates",
    "settled_media",
    "unheld_media",
]


# The paths still held: each live admission's media and hosted documents, and every API turn's images.
def _held_media_paths(conn, media_root):
    # Project only references, not potentially large inline-image/history payloads; a live hosted
    # row's prompt is projected too, because its documents are held by text, not by a reference.
    rows = conn.execute("""SELECT status, request_id, json_extract(payload_json,
            '$.attachments_v1.media', '$.native_text_v1.media', '$.api_turn_v1.media'),
            CASE WHEN status!='terminal' AND request_id LIKE 'hosted:%'
                 THEN json_extract(payload_json, '$.text') END
            FROM session_admissions WHERE status!='terminal'
            OR json_type(payload_json, '$.api_turn_v1.media') IS NOT NULL""").fetchall()
    held = set()
    for status, request_id, encoded, text in rows:
        attachments, native, api = json.loads(encoded)
        # API images remain canonical history context after the turn completes.
        references = list(api or ())
        if status != 'terminal':
            references.extend(attachments or ())
            references.extend(native or ())
            references.extend(hosted_document_references(request_id, {'text': text}, media_root))
        held.update(reference['path'] for reference in references)
    return held


def _history_mentions(conn, references, after_id=0):
    """Candidate paths any transcript row (id > after_id) mentions raw or JSON-escaped, in ONE
    messages pass. Rows are prefiltered in SQL on the literal text before each candidate's digest
    directory, so only rows that could name a candidate reach Python's exact substring test."""
    # Matched by the content-addressed tail ``<sha256>/<name>`` with either separator, so every
    # spelling a note can carry (the host path, a sandbox backend's ``to_agent_visible_cache_path``)
    # counts as a mention.
    prefixes = sorted({reference['sha256'] for reference in references})
    # The digests are ONE bound JSON array, never one ``instr`` term each: the statement's size
    # must not grow with the candidate count (SQLite's expression-depth limit fails at ~1000 terms).
    query = ('WITH digests(value) AS MATERIALIZED (SELECT value FROM json_each(?)) SELECT content FROM messages '
             'WHERE EXISTS (SELECT 1 FROM digests WHERE instr(content, digests.value))' + (' AND id>?' if after_id else ''))
    return _mentions_in(conn.execute(query, (json.dumps(prefixes), *((after_id,) if after_id else ()))), references)


def _mentions_in(rows, references):
    needles = {}
    for reference in references:
        raw = reference['path']
        for tail in (reference['sha256'] + sep + Path(raw).name for sep in ('/', '\\')):
            needles[tail] = needles[json.dumps(tail)[1:-1]] = raw
    mentioned = set()
    for (content,) in rows:
        if content is None:
            continue
        text = content.decode('utf-8', 'replace') if isinstance(content, bytes) else str(content)
        mentioned.update(raw for needle, raw in needles.items() if needle in text)
    return mentioned


_MAX_POSTINGS = 250_000
_DIGEST = re.compile(r'[0-9A-Fa-f]{64}')
_HEX_RUN = re.compile(r'[0-9A-Fa-f]{64,}')


class _MentionIndex:
    """Digest -> ids of the rows whose content names it right before a ``/`` or ``\\`` (every needle of
    ``_history_mentions`` does), for one store file. Covers every row up to ``last_id`` and every content change
    logged up to ``change_seq``; postings of rows since rewritten or deleted stay, as each candidate is tested again."""

    def __init__(self):
        self.lock = threading.Lock()
        self.reset(None)

    def reset(self, key):
        self.key, self.postings, self.size, self.full = key, {}, 0, False
        self.last_id = self.change_seq = 0
        self.change_mark = None

    def add(self, rows):
        for row_id, content in rows:
            if content is None or self.full:
                continue
            text = content.decode('utf-8', 'replace') if isinstance(content, bytes) else str(content)
            for match in _HEX_RUN.finditer(text):
                if text[match.end():match.end() + 1] not in ('/', '\\'):
                    continue
                ids = self.postings.setdefault(match.group()[-64:], set())
                if row_id not in ids:
                    ids.add(row_id)
                    self.size += 1
            if self.size > _MAX_POSTINGS:
                self.postings, self.full = {}, True


_indexes = weakref.WeakKeyDictionary()
_indexes_lock = threading.Lock()


def _index_for(holder):
    with _indexes_lock:
        index = _indexes.get(holder)
        if index is None:
            index = _indexes[holder] = _MentionIndex()
        return index


def _change_log_state(conn):
    """``(key, high, low)`` of the store's content change log, None when a trigger or the AUTOINCREMENT ids
    it relies on is missing. Any trigger drop or table rebuild moves the schema cookie in the key."""
    try:
        triggers, autoincrement, instance, high, low = conn.execute(
            "SELECT (SELECT count(*) FROM sqlite_master WHERE type='trigger' AND name IN (?,?)),"
            " (SELECT instr(upper(sql), 'AUTOINCREMENT') FROM sqlite_master WHERE type='table' AND name='messages'),"
            " (SELECT value FROM state_meta WHERE key='store_instance_id'),"
            " (SELECT coalesce(max(seq), 0) FROM sqlite_sequence WHERE name='messages_content_changes'),"
            " (SELECT min(seq) FROM messages_content_changes)", MESSAGES_CONTENT_CHANGE_TRIGGERS).fetchone()
        schema = conn.execute('PRAGMA schema_version').fetchone()[0]
    except sqlite3.OperationalError:
        return None
    if triggers != len(MESSAGES_CONTENT_CHANGE_TRIGGERS) or not autoincrement:
        return None
    return (schema, instance), high, low


def _change_mark(conn, seq):
    row = conn.execute('SELECT message_id FROM messages_content_changes WHERE seq=?', (seq,)).fetchone()
    return None if row is None else row[0]


def _indexed_mentions(index, conn, references, last_id):
    """``_history_mentions`` on the caller's snapshot, reading only the rows the index names; None when the index
    cannot answer exactly. The caller holds ``index.lock`` from before its snapshot began, so snapshots reach the
    index in commit order."""
    if not all(_DIGEST.fullmatch(str(reference['sha256'])) for reference in references):
        return None
    state = _change_log_state(conn)
    if state is None:
        return None
    key, high, low = state
    if (index.key == key and high >= index.change_seq
            and (low is not None and low <= index.change_seq + 1 or high == index.change_seq)
            and (index.change_seq == 0 or _change_mark(conn, index.change_seq) == index.change_mark)):
        if high > index.change_seq:
            index.add(conn.execute('SELECT id, content FROM messages WHERE id IN (SELECT message_id FROM '
                                   'messages_content_changes WHERE seq>? AND seq<=?) AND id<=?',
                                   (index.change_seq, high, index.last_id)))
    else:
        index.reset(key)
    index.change_seq, index.change_mark = high, _change_mark(conn, high)
    if last_id > index.last_id:
        index.add(conn.execute('SELECT id, content FROM messages WHERE id>? AND id<=?', (index.last_id, last_id)))
        index.last_id = last_id
    if index.full:
        return None
    candidates = sorted({row_id for reference in references for row_id in index.postings.get(reference['sha256'], ())})
    if not candidates:
        return set()
    return _mentions_in(conn.execute('SELECT content FROM messages WHERE id IN (SELECT value FROM json_each(?))',
                                     (json.dumps(candidates),)), references)


def history_mentions(holder, references):
    """``(watermark, mentioned)``: the highest ``messages.id`` and the mentioned paths, from one read snapshot.
    The holder's digest index answers when the store's content change log keeps it exact; otherwise every row is
    scanned."""
    index = _index_for(holder)
    with holder._read_ctx() as conn, index.lock:
        conn.execute('BEGIN')  # one snapshot: the id watermark and the scan agree
        try:
            last_id = conn.execute('SELECT coalesce(max(id), 0) FROM messages').fetchone()[0]
            try:
                seen = _indexed_mentions(index, conn, references, last_id)
            except BaseException:
                index.reset(None)
                raise
            if seen is None:
                seen = _history_mentions(conn, references)
        finally:
            if conn.in_transaction:
                conn.execute('ROLLBACK')
    return last_id, seen


def unheld_media(holder, references, *, after_id, retain_history, media_root):
    """``(candidates, held)`` under the writer: a new admission cannot commit while the held set is computed."""
    def collect(conn):
        held = _held_media_paths(conn, media_root)
        if retain_history:
            held |= _history_mentions(conn, references, after_id=after_id)
        return [reference for reference in references if reference['path'] not in held], held
    return holder._execute_write(collect)


# Each settled admission's attachment and native media, one list per row.
def settled_media(holder):
    with holder._read_ctx() as conn:
        rows = conn.execute("""SELECT json_extract(payload_json, '$.attachments_v1.media', '$.native_text_v1.media')
            FROM session_admissions WHERE status='terminal' AND (json_type(payload_json, '$.attachments_v1.media')
            IS NOT NULL OR json_type(payload_json, '$.native_text_v1.media') IS NOT NULL)""").fetchall()
    media = []
    for (encoded,) in rows:
        attachments, native = json.loads(encoded)
        media.append((attachments or []) + (native or []))
    return media


# Records the references as durable retirement candidates, read back by ``retired_candidates``.
def record_retired_media(holder, references):
    from ..conversation._store.media import retire_media
    # No request id names a hosted prompt, so the media root is never read.
    holder._execute_write(lambda conn: retire_media(conn, {'attachments_v1': {'media': list(references)}}, media_root=None))


def retired_candidates(holder, kind):
    from ..conversation._store.media import PREFIX, SPILLOVER_PREFIX
    with holder._read_ctx() as conn:
        # Primary-key range, not LIKE: the common no-candidate case costs one index probe.
        rows = conn.execute('SELECT key,value FROM state_meta WHERE key>=? AND key<?',
                            prefix_range(PREFIX if kind == 'media' else SPILLOVER_PREFIX)).fetchall()
    return [(key, json.loads(raw)) for key, raw in rows]


def drop_retired_candidates(holder, keys):
    done = [(key,) for key in keys]
    holder._execute_write(lambda conn: conn.executemany('DELETE FROM state_meta WHERE key=?', done))
