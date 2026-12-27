"""Durable compression revision fences maintained by the SQLite writers."""

import functools
from contextlib import contextmanager

from ._schema_ddl import compression_continuation_sql

_REVISIONS = 'session_compression_revisions'
_WINNERS = 'session_compression_winners'
_EPOCH_KEY = 'sessions.compression_tip_schema_epoch'
_IDENTITY_SQL = (
    '(SELECT schema_version FROM pragma_schema_version), '
    "(SELECT value FROM state_meta WHERE key = 'db_file_generation'), "
    f"(SELECT value FROM state_meta WHERE key = '{_EPOCH_KEY}')"
)


def _parents(alias, *, rows=None, competing=False):
    source = f'sessions {alias} JOIN sessions p' if rows else 'sessions p'
    condition = f' AND ({rows})' if rows else ''
    siblings = (f' AND EXISTS (SELECT 1 FROM sessions k WHERE k.parent_session_id = p.id '
                f'AND k.id IS NOT {alias}.id AND {compression_continuation_sql("k")})') if competing else ''
    return (f'SELECT p.id FROM {source} WHERE p.id = {alias}.parent_session_id '
            f"AND p.end_reason = 'compression' AND {compression_continuation_sql(alias)}{condition}{siblings}")


def _bump_revisions(seeds):
    return f"""INSERT INTO {_REVISIONS}(session_id, revision)
        SELECT id, randomblob(16) FROM (
            WITH RECURSIVE affected(id) AS (
                {seeds}
                UNION
                SELECT p.id FROM affected a JOIN sessions c ON c.id = a.id
                JOIN sessions p ON p.id = c.parent_session_id
                WHERE p.end_reason = 'compression' AND {compression_continuation_sql('c')}
            ) SELECT id FROM affected
        ) WHERE id IS NOT NULL
        ON CONFLICT(session_id) DO UPDATE SET revision = excluded.revision;"""


def _rerank(seeds):
    from .conversation._store.compression import _chain_step_sql

    return f"""INSERT INTO {_WINNERS}(session_id, child_id)
        SELECT p.id, ({_chain_step_sql('p.id')}) FROM ({seeds}) p WHERE p.id IS NOT NULL
        ON CONFLICT(session_id) DO UPDATE SET child_id = excluded.child_id
        WHERE {_WINNERS}.child_id IS NOT excluded.child_id;"""


def _forget_winners(seeds):
    return f'DELETE FROM {_WINNERS} WHERE session_id IN ({seeds});'


@functools.lru_cache(maxsize=1)
def schema_objects():
    """Keep one winning edge per affected parent; only a changed edge invalidates its ancestry."""
    objects = {
        _REVISIONS: f'CREATE TABLE {_REVISIONS} (session_id TEXT PRIMARY KEY, revision BLOB NOT NULL) WITHOUT ROWID',
        _WINNERS: f'CREATE TABLE {_WINNERS} (session_id TEXT PRIMARY KEY, child_id TEXT) WITHOUT ROWID',
    }

    def trigger(name, event, body, when=''):
        name = f'compression_tip_revision_{name}'
        guard = f'\nWHEN {when}' if when else ''
        objects[name] = f'CREATE TRIGGER {name} {event}{guard}\nBEGIN\n{body}\nEND'

    trigger('winner_insert', f'AFTER INSERT ON {_WINNERS}', _bump_revisions('SELECT new.session_id'))
    trigger('winner_update', f'AFTER UPDATE OF child_id ON {_WINNERS}',
            _bump_revisions('SELECT new.session_id'), 'new.child_id IS NOT old.child_id')

    trigger('session_insert', 'AFTER INSERT ON sessions', _rerank(
        f"SELECT new.id WHERE new.end_reason = 'compression' OR EXISTS (SELECT 1 FROM {_WINNERS} WHERE session_id = new.id)"
        + f" UNION {_parents('new')}"))
    trigger('session_delete', 'AFTER DELETE ON sessions', _rerank(_parents('old'))
            + f'\n{_forget_winners("SELECT old.id")}\nDELETE FROM {_REVISIONS} WHERE session_id = old.id;')

    closure = "(old.end_reason IS 'compression') IS NOT (new.end_reason IS 'compression')"
    edge = ("new.id IS NOT old.id OR new.parent_session_id IS NOT old.parent_session_id OR "
            f"({compression_continuation_sql('new')}) IS NOT ({compression_continuation_sql('old')})")
    trigger('session_edge', 'AFTER UPDATE OF id, parent_session_id, source, model_config, end_reason ON sessions',
            _rerank(f"SELECT new.id WHERE {closure} OR new.id IS NOT old.id UNION {_parents('old')} UNION {_parents('new')}")
            + f'\n{_forget_winners("SELECT old.id WHERE new.id IS NOT old.id")}\n'
            + f'DELETE FROM {_REVISIONS} WHERE session_id = old.id AND new.id IS NOT old.id;', f'{closure} OR {edge}')
    trigger('session_rank', 'AFTER UPDATE OF started_at, ended_at, last_activity_at ON sessions',
            _rerank(_parents('new', competing=True)),
            'old.started_at IS NOT new.started_at OR (old.ended_at IS NULL) IS NOT (new.ended_at IS NULL) '
            'OR old.last_activity_at IS NOT new.last_activity_at')

    def forget(name, event, affected, when=''):
        trigger(name, event, f'{_bump_revisions(affected)}\n{_forget_winners(affected)}', when)

    conflict = 's.id = new.id OR s.rowid = new.rowid OR s.title = new.title'

    def displaced_sessions(condition):
        return (f'{_parents("s", rows=condition)} UNION '
                f"SELECT s.id FROM sessions s WHERE ({condition}) AND s.end_reason = 'compression'")

    forget('session_replace_insert', 'BEFORE INSERT ON sessions', displaced_sessions(conflict))
    forget('session_replace_update', 'BEFORE UPDATE OF id, rowid, _rowid_, oid, title ON sessions',
           displaced_sessions(f's.id IS NOT old.id AND ({conflict})'),
           'new.id IS NOT old.id OR new.rowid IS NOT old.rowid OR new.title IS NOT old.title')

    def message_parents(expr):
        return _parents('s', rows=f's.id = {expr}', competing=True)

    after_insert = message_parents('new.session_id')
    after_delete = message_parents('old.session_id')
    trigger('message_insert', 'AFTER INSERT ON messages', _rerank(after_insert), f'EXISTS ({after_insert})')
    trigger('message_delete', 'AFTER DELETE ON messages', _rerank(after_delete), f'EXISTS ({after_delete})')
    trigger('message_update', 'AFTER UPDATE OF session_id, timestamp ON messages',
            _rerank(f'{after_delete} UNION {after_insert}'),
            'new.session_id IS NOT old.session_id OR new.timestamp IS NOT old.timestamp')
    displaced = 'SELECT session_id FROM messages WHERE id = new.id AND session_id IS NOT new.session_id'
    forget('message_replace_insert', 'BEFORE INSERT ON messages',
           message_parents(f'({displaced})'), f'EXISTS ({displaced})')
    forget('message_replace_update', 'BEFORE UPDATE OF id, rowid, _rowid_, oid ON messages',
           message_parents('(SELECT session_id FROM messages WHERE id = new.id)'), 'new.id IS NOT old.id')
    return objects


def _schema_rows(conn):
    names = tuple(schema_objects())
    placeholders = ', '.join('?' for _ in names)
    return conn.execute(f'SELECT name, sql FROM sqlite_master WHERE name IN ({placeholders})', names)


def verified_compression_schema(conn, identity):
    """Verify the objects and the winners in the snapshot that supplied a revision."""
    from .conversation._store.compression import _chain_step_sql

    with _savepoint(conn, 'read_compression_tip_schema'):
        if tuple(conn.execute(f'SELECT {_IDENTITY_SQL}').fetchone()) != identity:
            return False
        if dict(_schema_rows(conn)) != schema_objects():
            return False
        return conn.execute(f"""SELECT 1 FROM {_WINNERS} w
            WHERE w.child_id IS NOT ({_chain_step_sql('w.session_id')}) LIMIT 1""").fetchone() is None


@contextmanager
def _savepoint(conn, name):
    conn.execute(f'SAVEPOINT {name}')
    try:
        yield
    except BaseException:
        conn.execute(f'ROLLBACK TO {name}')
        raise
    finally:
        conn.execute(f'RELEASE {name}')


def _settled(conn):
    return (dict(_schema_rows(conn)) == schema_objects()
            and conn.execute('SELECT 1 FROM state_meta WHERE key = ?', (_EPOCH_KEY,)).fetchone() is not None)


@contextmanager
def _schema_write(conn):
    if conn.in_transaction:
        with _savepoint(conn, 'init_compression_tip_schema'):
            yield
    else:
        conn.execute('BEGIN IMMEDIATE')
        with conn:
            yield


def ensure_compression_schema(conn):
    """Install or repair the derived tables atomically; a settled open takes no write lock."""
    if _settled(conn):
        return
    objects = schema_objects()
    with _schema_write(conn):
        if _settled(conn):
            return
        for name in objects:
            if name not in (_REVISIONS, _WINNERS):
                conn.execute(f'DROP TRIGGER IF EXISTS {name}')
        for name in (_REVISIONS, _WINNERS):
            conn.execute(f'DROP TABLE IF EXISTS {name}')
            conn.execute(objects[name])
        conn.execute(_rerank("SELECT id FROM sessions WHERE end_reason = 'compression'"))
        for name, statement in objects.items():
            if name not in (_REVISIONS, _WINNERS):
                conn.execute(statement)
        conn.execute('INSERT INTO state_meta(key, value) VALUES (?, lower(hex(randomblob(16)))) '
                     'ON CONFLICT(key) DO UPDATE SET value = excluded.value', (_EPOCH_KEY,))
