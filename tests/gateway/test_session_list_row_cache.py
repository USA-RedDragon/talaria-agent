"""A repeated ``session.list`` picker poll of an unchanged list reuses each row's facts under its own revision
token: no per-row SQL, and a changed session refreshes only its own row."""
from contextlib import contextmanager

import pytest

from persistence.sqlite._holder import StoreHolder
from persistence.sqlite.conversation._store import stored_reads
from persistence.sqlite.conversation._store.messages import append_message
from persistence.sqlite.conversation._store.sessions import create_session

COUNT = 100


def _ids():
    return [f"s{i:04d}" for i in range(COUNT)]


@pytest.fixture
def holder(tmp_path):
    db = StoreHolder(tmp_path / "state.db")
    for i, sid in enumerate(_ids()):
        create_session(db, sid, source="cli")
        append_message(db, session_id=sid, role="user", content=f"question {i}")
        append_message(db, session_id=sid, role="assistant", content=f"answer {i}")
    yield db
    db.close()


@contextmanager
def _traced(db):
    statements = []
    borrow = db._read_ctx

    @contextmanager
    def traced_read(*args, **kwargs):
        with borrow(*args, **kwargs) as conn:
            conn.set_trace_callback(statements.append)
            try:
                yield conn
            finally:
                conn.set_trace_callback(None)

    db._read_ctx = traced_read
    try:
        yield statements
    finally:
        del db._read_ctx


def _poll(db):
    ids = _ids()
    return stored_reads.picker_session_facts(db, ids, ids, ids)


def _uncached(db):
    ids = _ids()
    with db._read_ctx() as conn:
        return stored_reads._picker_session_facts_read(conn, stored_reads._MessageReads(), ids, ids, set(ids))


def _update(db, sql):
    db._execute_write(lambda conn: conn.execute(sql))


def _named(statements, ids):
    return {sid for sql in statements for sid in ids if f"'{sid}'" in sql or f'"{sid}"' in sql}


def test_repeat_poll_of_an_unchanged_list_issues_no_per_row_sql(holder):
    _poll(holder)
    with _traced(holder) as statements:
        _poll(holder)
    assert len(statements) == 1, statements
    assert "_act_m" not in statements[0] and "_LAST_REPLIES" not in statements[0]
    assert "role = 'assistant'" not in statements[0]


def test_a_changed_session_refreshes_only_its_row(holder):
    _poll(holder)
    append_message(holder, session_id="s0042", role="assistant", content="a newer answer")
    _update(holder, "UPDATE sessions SET pinned = 1, git_branch = 'feature' WHERE id = 's0007'")
    with _traced(holder) as statements:
        _roots, unlisted, last = _poll(holder)
    reads = statements[1:]
    assert reads and _named(reads, _ids()) == {"s0042"}, reads
    assert last["s0042"] == "a newer answer"
    assert (unlisted["s0007"]["pinned"], unlisted["s0007"]["git_branch"]) == (1, "feature")


def test_cached_facts_match_the_uncached_read(holder):
    first = _poll(holder)
    assert _poll(holder) == first == _uncached(holder)
    append_message(holder, session_id="s0003", role="user", content="ignored follow-up")
    append_message(holder, session_id="s0003", role="assistant", content="changed answer")
    _update(holder, "UPDATE sessions SET cwd = '/elsewhere', git_repo_root = '/elsewhere' WHERE id = 's0011'")
    cached = _poll(holder)
    assert cached == _uncached(holder)
    assert cached[2]["s0003"] == "changed answer"
    assert cached[0]["s0011"]["cwd"] == "/elsewhere"
    cached[1]["s0005"]["_preview_raw"] = "mutated by a caller"
    assert _poll(holder)[1]["s0005"]["_preview_raw"] == "question 5"
