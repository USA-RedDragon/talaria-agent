"""Coverage for a reload without row ids must not monopolize the transcript writer."""

from persistence.sqlite.conversation._store.coverage import _proved_coverage
from persistence.sqlite.conversation._store.messages import append_messages_batch, get_messages_as_conversation
from persistence.sqlite.conversation._store.sessions import create_session


def test_compaction_proofs_do_not_hold_the_writer(backend, scope_a, monkeypatch):
    from persistence.sqlite.conversation._store import coverage, messages

    db = backend.open(scope_a).holder()
    create_session(db, 'history', 'cli')
    rows = [{'role': 'tool', 'content': f'result {i}: ' + 'line\n' * 1000, 'tool_call_id': str(i)} for i in range(256)]
    append_messages_batch(db, 'history', rows)
    held = get_messages_as_conversation(db, 'history', include_row_ids=False)
    locked = []
    proof = coverage._coverage_text_matches
    key = messages._display_dedupe_key

    def match(*args):
        locked.append(db._lock.locked())
        return proof(*args)

    def display(holder, row):
        if 'id' in row.keys() and row['id'] <= rows[-1]['_row_id']:
            locked.append(db._lock.locked())
        return key(holder, row)

    monkeypatch.setattr(coverage, '_coverage_text_matches', match)
    monkeypatch.setattr(messages, '_display_dedupe_key', display)
    assert messages.archive_and_compact(db, 'history', [{'role': 'user', 'content': 'summary'}],
                                        covered_ids=[], unresolved_held=held) == 1
    assert len(locked) == 257
    assert sum(locked) == 0


def test_compaction_rechecks_coverage_after_a_concurrent_append(backend, scope_a, monkeypatch):
    from persistence.sqlite.conversation._store import messages

    db = backend.open(scope_a).holder()
    create_session(db, 'history', 'cli')
    rows = [{'role': 'assistant', 'content': 'answer'}, {'role': 'user', 'content': 'question'}]
    append_messages_batch(db, 'history', rows)
    write = db._execute_write

    def raced(fn, **kwargs):
        monkeypatch.setattr(db, '_execute_write', write)
        messages.append_message(db, 'history', 'assistant', 'answer')
        return write(fn, **kwargs)

    monkeypatch.setattr(db, '_execute_write', raced)
    assert messages.archive_and_compact(db, 'history', [{'role': 'user', 'content': 'summary'}],
                                        watermark=rows[-1]['_row_id'], covered_ids=[], unresolved_held=rows) == 2
    assert [m['content'] for m in get_messages_as_conversation(db, 'history')] == ['summary', 'answer']


def test_unaddressed_coverage_walks_live_history_once(backend, scope_a):
    db = backend.open(scope_a).holder()
    create_session(db, "history", "cli")
    messages = [
        {"role": "tool", "content": f"result {i}: " + "line\n" * 100, "tool_call_id": str(i)}
        for i in range(256)
    ]
    append_messages_batch(db, "history", messages)
    held = get_messages_as_conversation(db, "history", include_row_ids=False)
    assert len(held) == len(messages)
    steps = 0

    def progress():
        nonlocal steps
        steps += 100
        return 0

    def prove(conn):
        conn.set_progress_handler(progress, 100)
        try:
            return _proved_coverage(db, conn, "history", [], held)
        finally:
            conn.set_progress_handler(None, 0)

    assert db._execute_write(prove) == ([m["_row_id"] for m in messages], set())
    # Bound the work under BEGIN IMMEDIATE, independent of scheduler and disk speed.
    assert steps < 20_000, steps


def test_coverage_keeps_role_text_and_ambiguity_rules(backend, scope_a):
    db = backend.open(scope_a).holder()
    create_session(db, "history", "cli")
    create_session(db, "other", "cli")
    messages = [
        {"role": "assistant", "content": "same"},
        {"role": "tool", "content": "same"},
        {"role": "tool", "content": "\x00json:literal"},
        {"role": "assistant", "content": " same "},
    ]
    append_messages_batch(db, "history", messages)
    append_messages_batch(db, "other", [{"role": "tool", "content": "same"}])
    watermark = messages[-1]["_row_id"]
    held = [
        {"role": "assistant", "content": " same ", "_db_persisted": True},
        {"role": "tool", "content": "same", "_db_persisted": True},
        {"role": "tool", "content": "\x00json:literal", "_db_persisted": True},
        {"role": "tool", "content": "not yet written"},
    ]

    def prove(conn):
        return _proved_coverage(db, conn, "history", [], held, watermark)

    # Normalize held assistant text only; do not strip stored text or merge different roles.
    assert db._execute_write(prove) == ([m["_row_id"] for m in messages[:3]], set())
    held[-1]["_db_persisted"] = True
    assert db._execute_write(prove) is None
    held.pop()
    # Another surface appended after capture. Even a late duplicate invalidates the proof.
    append_messages_batch(db, "history", [{"role": "tool", "content": "same"}])
    assert db._execute_write(prove) is None
