from contextlib import closing
import json
import sqlite3

from persistence.sqlite.authority import _local
from tests.fixtures.storage_holder import policy_key, raw_holder
from tests.gateway.test_session_list_poll_cache import _chat, _poll, _trace, poll_store


def test_one_policy_change_only_hashes_one_receipt(poll_store, monkeypatch):
    owner, actor = poll_store
    ids = [_chat(owner, actor, str(i)) for i in range(20)]
    before = _poll(owner, actor)
    assert len(before['sessions']) == len(ids)
    hashed = []
    original = _local._stored_version

    def record(data):
        hashed.append(len(data))
        return original(data)

    monkeypatch.setattr(_local, '_stored_version', record)
    with closing(sqlite3.connect(raw_holder(owner.persistence).db_path)) as writer:
        with writer:
            writer.execute("UPDATE state_meta SET value=json_set(value, '$.extra', 1) WHERE key=?",
                           (policy_key(ids[0]),))
        assert json.dumps(_poll(owner, actor)) == json.dumps(before)
        assert len(hashed) == 1
        with writer:
            writer.execute("UPDATE state_meta SET value=json_set(value, '$.principal_id', 'other') WHERE key=?",
                           (policy_key(ids[1]),))
        before['sessions'] = [row for row in before['sessions'] if row['id'] != ids[1]]
        assert json.dumps(_poll(owner, actor)) == json.dumps(before)
        assert len(hashed) == 2
        with writer:
            writer.execute('DROP TRIGGER state_meta_listing_key_revision_update')
            writer.execute("UPDATE state_meta SET value=json_set(value, '$.principal_id', 'other') WHERE key=?",
                           (policy_key(ids[2]),))
        before['sessions'] = [row for row in before['sessions'] if row['id'] != ids[2]]
        assert json.dumps(_poll(owner, actor)) == json.dumps(before)
        assert len(hashed) == 2 + len(ids)


def test_one_policy_change_does_not_parse_all_lineages(poll_store, monkeypatch):
    owner, actor = poll_store
    ids = [_chat(owner, actor, str(i)) for i in range(20)]
    before = _poll(owner, actor)
    with closing(sqlite3.connect(raw_holder(owner.persistence).db_path)) as writer, writer:
        writer.execute("UPDATE state_meta SET value=json_set(value, '$.lineage', json_array(?, ?)) WHERE key=?",
                       (ids[0], ids[1], policy_key(ids[0])))
        writer.execute("UPDATE sessions SET end_reason='session_reset' WHERE id=?", (ids[0],))
    with _trace(monkeypatch) as statements:
        after = _poll(owner, actor)
    assert after != before
    assert not any('json_array_length' in sql and 'FROM state_meta WHERE key GLOB' in sql for sql in statements)
    with closing(sqlite3.connect(raw_holder(owner.persistence).db_path)) as writer, writer:
        writer.execute("UPDATE state_meta SET value=json_set(value, '$.lineage', json_array(?)) WHERE key=?",
                       (ids[0], policy_key(ids[0])))
        writer.execute('UPDATE sessions SET end_reason=NULL WHERE id=?', (ids[0],))
    assert json.dumps(_poll(owner, actor)) == json.dumps(before)
