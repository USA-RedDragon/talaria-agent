"""Exact inactive-row totals for forward transcript cursors, including removed rows.

SQLite REPLACE can delete a conflicting row without firing delete triggers. Mark its
session unknown before the conflict, then recount only that session after the write.
An ignored conflict can leave a NULL; readers count directly until the next insert.
"""

_MARK = """INSERT INTO transcript_counts(session_id, inactive)
    SELECT session_id, NULL FROM messages WHERE id = new.id AND active = 0
    ON CONFLICT(session_id) DO UPDATE SET inactive = NULL;"""
_REPAIR = """UPDATE transcript_counts SET inactive = (
        SELECT COUNT(*) FROM messages WHERE session_id = transcript_counts.session_id AND active = 0
    ) WHERE inactive IS NULL;"""
_ADD = """INSERT INTO transcript_counts(session_id, inactive)
    SELECT new.session_id, NULL WHERE new.active = 0
    ON CONFLICT(session_id) DO UPDATE SET inactive = inactive + 1;"""
_REMOVE = """INSERT INTO transcript_counts(session_id, inactive)
    SELECT old.session_id, NULL WHERE old.active = 0
    ON CONFLICT(session_id) DO UPDATE SET inactive = inactive - 1;"""
_KEYS = 'id, rowid, _rowid_, oid'
_TRIGGERS = {
    'transcript_counts_conflict': f'BEFORE INSERT ON messages BEGIN {_MARK} END',
    'transcript_counts_move': f'BEFORE UPDATE OF {_KEYS} ON messages WHEN old.id IS NOT new.id BEGIN {_MARK} END',
    'transcript_counts_insert': f'AFTER INSERT ON messages BEGIN {_ADD} {_REPAIR} END',
    'transcript_counts_delete': f'AFTER DELETE ON messages WHEN old.active = 0 BEGIN {_REMOVE} {_REPAIR} END',
    'transcript_counts_update': f'''AFTER UPDATE OF active, session_id, {_KEYS} ON messages
    WHEN old.active IS NOT new.active OR old.session_id IS NOT new.session_id OR old.id IS NOT new.id
    BEGIN {_REMOVE} {_ADD} {_REPAIR} END''',
}
_OBJECTS = {
    'transcript_counts': 'CREATE TABLE transcript_counts (session_id TEXT PRIMARY KEY, inactive INTEGER) WITHOUT ROWID',
    'transcript_counts_unknown': 'CREATE INDEX transcript_counts_unknown ON transcript_counts(session_id) WHERE inactive IS NULL',
    **{name: f'CREATE TRIGGER {name} {body}' for name, body in _TRIGGERS.items()},
}
TRIGGER_SQL = tuple(_OBJECTS[name] for name in _TRIGGERS)

_BACKFILLED = 'transcript_counts.backfilled.v1'


def _installed(conn):
    rows = conn.execute("SELECT name, sql FROM sqlite_master WHERE name GLOB 'transcript_counts*'")
    return dict(rows) == _OBJECTS


def ensure_transcript_counts(conn):
    """Upgrade after the schema commit. A settled open takes no writer lock.

    First install the triggers. Each intervening inactive write initializes its
    own session from the post-write rows, even when deleting its last one. The
    off-lock census only fills absent sessions, so cannot undo those writes.
    A crash before the marker leaves exact reads and an idempotent retry.
    """
    if not _installed(conn):
        with conn:
            conn.execute('BEGIN IMMEDIATE')
            if not _installed(conn):
                for name in _TRIGGERS:
                    conn.execute(f'DROP TRIGGER IF EXISTS {name}')
                conn.execute('DROP TABLE IF EXISTS transcript_counts')
                for statement in _OBJECTS.values():
                    conn.execute(statement)
                conn.execute('DELETE FROM state_meta WHERE key = ?', (_BACKFILLED,))
    if conn.execute('SELECT 1 FROM state_meta WHERE key = ?', (_BACKFILLED,)).fetchone():
        return
    schema = conn.execute('PRAGMA schema_version').fetchone()[0]
    rows = conn.execute("""SELECT session_id, COUNT(*) FROM messages INDEXED BY idx_messages_session_active
        WHERE active = 0 GROUP BY session_id""").fetchall()
    with conn:
        conn.execute('BEGIN IMMEDIATE')
        if conn.execute('PRAGMA schema_version').fetchone()[0] != schema:
            return
        conn.executemany('INSERT OR IGNORE INTO transcript_counts(session_id, inactive) VALUES (?, ?)', rows)
        conn.execute("INSERT OR IGNORE INTO state_meta(key, value) VALUES (?, '1')", (_BACKFILLED,))
