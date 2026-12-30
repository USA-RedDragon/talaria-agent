import json

from persistence.sqlite._holder import StoreHolder
from persistence.sqlite.conversation._store import session_list
from persistence.sqlite.conversation._store.local import POLICY_PREFIX


def test_resolved_picker_facts_probe_only_requested_sessions(tmp_path, monkeypatch):
    plan = []
    revision = session_list._revision

    def observe(conn, query, params, triggers):
        plan.extend(row[3] for row in conn.execute('EXPLAIN QUERY PLAN ' + query, params))
        return revision(conn, query, params, triggers)

    monkeypatch.setattr(session_list, '_revision', observe)
    with StoreHolder(tmp_path / 'state.db') as store:
        db = store._conn
        db.executemany("INSERT INTO sessions(id, source, started_at) VALUES (?, 'local', 1)",
                       [('root',), ('target',), ('other',)])
        db.execute('INSERT INTO state_meta(key, value) VALUES (?, ?)',
                   (POLICY_PREFIX + 'root', json.dumps({'entry': {'session_id': 'target'}})))
        assert not db.execute("SELECT 1 FROM sqlite_master WHERE name='sqlite_stat1'").fetchone()

        def token():
            return session_list.picker_facts_revision(store, ['root', 'missing'], resolve=True)

        before = token()
        assert before is not None
        assert not any(step.startswith('SCAN s ') for step in plan), plan
        assert sum(step.startswith('SEARCH s ') and '(id=?)' in step for step in plan) == 2, plan
        db.execute("UPDATE sessions SET title='unrelated' WHERE id='other'")
        assert token() == before
        db.execute("UPDATE sessions SET title='updated' WHERE id='target'")
        assert token() != before
