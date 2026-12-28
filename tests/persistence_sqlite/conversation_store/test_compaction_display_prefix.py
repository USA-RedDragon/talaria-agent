from persistence.sqlite.conversation._store import messages
from persistence.sqlite.conversation._store.sessions import create_session


def test_compaction_skips_settled_payloads_but_folds_their_copies(backend, scope_a, monkeypatch):
    db = backend.open(scope_a).holder()
    create_session(db, "history", "cli")
    rows = [dict(role="tool", content=f"{i}:" + "line\n" * 1000, timestamp=1000 + i, tool_call_id=str(i))
            for i in range(128)]
    messages.append_messages_batch(db, "history", rows)
    messages.archive_and_compact(db, "history", [{"role": "assistant", "content": "handoff"}])
    original = rows[0]
    uid = original["message_uid"]
    through = rows[-1]["_row_id"]
    seen = []
    key = messages._display_dedupe_key

    def display(holder, row):
        if "id" in row.keys() and row["id"] <= through:
            seen.append(row["id"])
        return key(holder, row)

    monkeypatch.setattr(messages, "_display_dedupe_key", display)
    for i in range(2):
        messages.append_message(db, "history", "assistant", f"response {i}")
        messages.archive_and_compact(db, "history", [
            {"role": "user", "content": f"wrapped {i}", "message_uid": uid, "_compressed_summary": True},
            rows[-1].copy(),
        ])
        orders = db._read_all("SELECT display_order FROM messages WHERE session_id = 'history' AND active = 1 ORDER BY id")
        assert [r[0] for r in orders] == [original["_row_id"], through]
    assert not seen


def test_archived_carrier_lookup_stays_off_the_writer_without_uid_index(backend, scope_a):
    db = backend.open(scope_a).holder()
    db._execute_write(lambda conn: conn.execute("DROP INDEX IF EXISTS idx_messages_uid_copies"))
    create_session(db, "history", "cli")
    rows = [{"role": "user", "content": "source"}]
    messages.append_messages_batch(db, "history", rows)
    messages.archive_and_compact(db, "history", [{"role": "assistant", "content": "handoff"}])
    seen = []
    db._conn.set_trace_callback(lambda sql: seen.append(sql) if "message_uid IN (" in sql else None)
    try:
        messages.archive_and_compact(db, "history", [
            {"role": "user", "content": "wrapped", "message_uid": rows[0]["message_uid"], "_compressed_summary": True},
        ])
    finally:
        db._conn.set_trace_callback(None)
    assert db._read_one("SELECT display_order FROM messages WHERE active = 1")[0] == rows[0]["_row_id"]
    assert not seen


def test_new_carrier_does_not_fetch_every_archived_uid(backend, scope_a, monkeypatch):
    from contextlib import contextmanager

    db = backend.open(scope_a).holder()
    create_session(db, "history", "cli")
    messages.append_messages_batch(db, "history", [{"role": "assistant", "content": str(i)} for i in range(200)])
    messages.archive_and_compact(db, "history", [{"role": "assistant", "content": "handoff"}])
    scans = []
    read = db._read_ctx

    @contextmanager
    def trace(*args, **kwargs):
        with read(*args, **kwargs) as conn:
            conn.set_trace_callback(lambda sql: scans.append(sql) if "SELECT message_uid, display_identity" in sql else None)
            try:
                yield conn
            finally:
                conn.set_trace_callback(None)

    monkeypatch.setattr(db, "_read_ctx", trace)
    db._conn.set_trace_callback(lambda sql: scans.append(sql) if "SELECT message_uid, display_identity" in sql else None)
    try:
        messages.archive_and_compact(db, "history", [{"role": "user", "content": "fresh", "_compressed_summary": True}])
    finally:
        db._conn.set_trace_callback(None)
    assert scans and all("message_uid IN" in sql for sql in scans)


def test_prefix_proof_fails_closed_after_an_external_rewrite(backend, scope_a, monkeypatch):
    import sqlite3

    db = backend.open(scope_a).holder()
    create_session(db, "history", "cli")
    rows = [{"role": "assistant", "content": "source", "timestamp": 100.0}]
    messages.append_messages_batch(db, "history", rows)
    messages.archive_and_compact(db, "history", [{"role": "assistant", "content": "handoff"}])
    original = rows[0]["_row_id"]
    identity = db._read_one("SELECT display_identity FROM messages WHERE id = ?", (original,))[0]
    write = db._execute_write
    path = db._read_one("PRAGMA database_list")[2]

    def race(fn, **kwargs):
        monkeypatch.setattr(db, "_execute_write", write)
        other = sqlite3.connect(path)
        try:
            other.execute("UPDATE messages SET display_identity = zeroblob(32) WHERE id = ?", (original,))
            other.commit()
        finally:
            other.close()
        return write(fn, **kwargs)

    monkeypatch.setattr(db, "_execute_write", race)
    messages.archive_and_compact(db, "history", [rows[0].copy()])
    projected = db._read_all("SELECT display_order, display_identity FROM messages WHERE content = 'source'")
    assert [tuple(row) for row in projected] == [(original, identity)] * 2


def test_prefix_is_not_reused_across_a_trigger_gap(backend, scope_a):
    db = backend.open(scope_a).holder()
    create_session(db, "history", "cli")
    row_id = messages.append_message(db, "history", "assistant", "one")
    messages.archive_and_compact(db, "history", [{"role": "assistant", "content": "two"}])
    identity = db._read_one("SELECT display_identity FROM messages WHERE id = ?", (row_id,))[0]

    def damage(conn):
        trigger = conn.execute("SELECT sql FROM sqlite_master WHERE name = 'messages_prefix_update'").fetchone()[0]
        conn.execute("DROP TRIGGER messages_prefix_update")
        conn.execute("UPDATE messages SET display_identity = zeroblob(32) WHERE id = ?", (row_id,))
        conn.execute(trigger)

    db._execute_write(damage)
    messages.archive_and_compact(db, "history", [{"role": "assistant", "content": "three"}])
    assert db._read_one("SELECT display_identity FROM messages WHERE id = ?", (row_id,))[0] == identity
