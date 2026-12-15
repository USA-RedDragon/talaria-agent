"""Cost and donor ordering of the user rows copied into a compaction tail."""

import json

import pytest

from persistence.sqlite.conversation._store.messages import _insert_message_rows
from persistence.sqlite.conversation._store.sessions import create_session


@pytest.fixture
def holder(backend, scope_a):
    db = backend.open(scope_a).holder()
    create_session(db, 'parent', 'cli')
    create_session(db, 'child', 'cli', parent_session_id='parent')
    return db


def _copy(i):
    return {'role': 'user', 'content': 'copy', 'message_uid': f'{i:032x}'}


_INSERT = ('INSERT INTO messages (session_id, role, message_uid, display_metadata, active, timestamp, content) '
           "VALUES (?, ?, ?, ?, ?, 1, 'original')")
_TYPED = json.dumps({'authorship': {'by': 'user'}})
_GOAL = json.dumps({'authorship': {'by': 'hermes', 'kind': 'goal'}})


def test_tail_does_not_rescan_archived_history_for_every_copy(holder):
    copies = [_copy(i) for i in range(64)]

    def write(conn):
        conn.executemany(_INSERT, [('child', 'user', msg['message_uid'], _GOAL, 0) for msg in copies])
        conn.executemany(_INSERT, [('child', 'assistant', None, None, 0)] * 3000)
        steps = 0

        def progress():
            nonlocal steps
            steps += 100
            return 0

        conn.set_progress_handler(progress, 100)
        try:
            _insert_message_rows(holder, conn, 'child', copies)
        finally:
            conn.set_progress_handler(None, 0)
        return steps

    steps = holder._execute_write(write)
    assert all(msg['display_metadata']['authorship']['kind'] == 'goal' for msg in copies)
    # ~59k steps including inserts and snapshotting; a scan per copy takes over a million.
    assert steps < 200_000, steps


def test_newest_non_null_user_metadata_wins_across_parent_archive_and_batch(holder):
    create_session(holder, 'other', 'cli')
    copies = [_copy(1), _copy(2), _copy(3), _copy(4), _copy(4)]
    copies[-2]['display_metadata'] = json.loads(_GOAL)

    def write(conn):
        one, two, three, four = (_copy(i)['message_uid'] for i in range(1, 5))
        conn.executemany(_INSERT, [
            ('child', 'user', one, _GOAL, 1),
            ('parent', 'user', one, _TYPED, 0),
            ('child', 'user', one, None, 1),
            ('child', 'assistant', one, _GOAL, 1),
            ('other', 'user', one, _GOAL, 1),
            ('parent', 'user', two, _TYPED, 1),
            ('child', 'user', two, _GOAL, 0),
            ('child', 'user', three, _TYPED, 1),
            ('parent', 'user', three, '{}', 0),
            ('child', 'user', four, _TYPED, 0),
        ])
        _insert_message_rows(holder, conn, 'child', copies)

    holder._execute_write(write)
    assert copies[0]['display_metadata']['authorship'] == {'by': 'user', 'typed_text': 'original'}
    assert copies[1]['display_metadata'] == json.loads(_GOAL)
    assert 'display_metadata' not in copies[2]  # No fallback past a non-null donor without authorship.
    assert copies[-1]['display_metadata'] == json.loads(_GOAL)
