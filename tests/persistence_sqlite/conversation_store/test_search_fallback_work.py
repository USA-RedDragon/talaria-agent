import pytest

from persistence.sqlite._holder import StoreHolder
from persistence.sqlite.conversation._store.search import search_messages


@pytest.fixture
def search_store(tmp_path):
    with StoreHolder(db_path=tmp_path / "state.db") as db:
        db._write_sql(
            "INSERT INTO sessions(id, source, model, started_at) VALUES (?, ?, ?, ?)",
            [("visible", "cli", "test-model", 100), ("excluded", "cron", None, 100),
             ("trashed", "cli", None, 100)],
            many=True,
        )
        db._write_sql("INSERT INTO state_meta(key, value) VALUES ('gateway.trash.v1.trashed', '1')")
        yield db


def test_recent_tool_matches_stop_after_the_requested_page(search_store, monkeypatch):
    from contextlib import contextmanager

    db = search_store
    db._write_sql(
        "INSERT INTO messages(session_id, role, content, timestamp) VALUES ('visible', 'tool', ?, ?)",
        [('unrelated', i) for i in range(1000)] + [('needle', 1000)] * 3, many=True)
    with db._read_ctx() as conn:
        conn.execute('SELECT id FROM messages LIMIT 1').fetchone()
    steps = 0
    read = db._read_ctx

    def count():
        nonlocal steps
        steps += 10
        return 0

    @contextmanager
    def traced(**kwargs):
        with read(**kwargs) as conn:
            conn.set_progress_handler(count, 10)
            try:
                yield conn
            finally:
                conn.set_progress_handler(None, 0)

    monkeypatch.setattr(db, '_read_ctx', traced)
    hits = search_messages(db, 'needle', role_filter=['tool'], fields=('id',), limit=2, offset=1)
    assert hits == [{'id': 1002}, {'id': 1001}]
    assert 0 < steps < 1000, steps


def test_tool_search_skips_payloads_outside_the_session_scope(search_store, monkeypatch):
    import sqlite3
    from contextlib import closing, contextmanager

    db = search_store
    db._write_sql("INSERT INTO sessions(id, source, started_at) VALUES ('old', 'cli', 10)")
    db._write_sql(
        "INSERT INTO messages(session_id, role, content, timestamp) VALUES (?, 'tool', ?, ?)",
        [(sid, sid * 4096, i) for sid in ('old', 'excluded', 'trashed') for i in range(100)]
        + [('visible', 'needle', 200)], many=True,
    )
    searched = []
    read = db._read_ctx

    @contextmanager
    def traced(**kwargs):
        with read(**kwargs) as conn, closing(sqlite3.connect(":memory:")) as reference:
            def like(pattern, text, escape):
                searched.append(len(text))
                return reference.execute("SELECT like(?, ?, ?)", (pattern, text, escape)).fetchone()[0]

            conn.create_function("like", 3, like)
            try:
                yield conn
            finally:
                conn.create_function("like", 3, None)

    monkeypatch.setattr(db, "_read_ctx", traced)
    hits = search_messages(db, "needle", role_filter=["tool"], exclude_sources=["cron"],
                           after_ts=99, fields=("session_id",))
    assert hits == [{"session_id": "visible"}]
    assert searched and max(searched) == len("needle")


def test_tool_substring_search_skips_ineligible_payloads(search_store):
    db = search_store
    noise = "unrelated " * 512
    tail = "padding " * 1100 + "a%_\\b matched past the indexed prefix"
    db._write_sql(
        "INSERT INTO messages(id, session_id, role, content, tool_name, tool_calls, timestamp, "
        "active, compacted, display_kind) VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?)",
        [(i, "visible", "user", noise, None, None, 100, 1, 0, None) for i in range(1, 1501)] + [
            (1501, "visible", "tool", tail, None, None, 110, 1, 0, None),
            (1502, "visible", "tool", None, "xxneedlexx", None, 120, 0, 1, None),
            (1503, "visible", "tool", "prefix", None, '[{"name":"needle"}]', 120, 1, 0, None),
            (1504, "visible", "tool", "a%_\\b obsolete", None, None, 160, 1, 0, None),
            (1505, "visible", "tool", "A12Z\\B not an escaped match", None, None, 160, 1, 0, None),
            (1506, "visible", "tool", "needle", None, None, 160, 1, 0, "hidden"),
            (1507, "visible", "tool", "needle", None, None, 160, 0, 0, None),
            (1508, "excluded", "tool", "needle", None, None, 160, 1, 0, None),
            (1509, "trashed", "tool", "needle", None, None, 160, 1, 0, None),
        ],
        many=True,
    )
    fields = ("id", "session_id", "role", "snippet", "timestamp", "tool_name", "source", "model", "session_started")
    vm_steps = 0

    def count_steps():
        nonlocal vm_steps
        vm_steps += 100
        return 0

    with db._read_ctx() as conn:
        conn.set_progress_handler(count_steps, 100)
    try:
        rows = search_messages(
            db, r'"A%_\B" NOT obsolete OR needle*', role_filter=["tool"], exclude_sources=["cron"],
            fields=fields, limit=2, offset=1, sort="newest",
        )
    finally:
        with db._read_ctx() as conn:
            conn.set_progress_handler(None, 0)

    common = {"session_id": "visible", "role": "tool", "source": "cli", "model": "test-model", "session_started": 100}
    assert rows == [
        dict(common, id=1502, snippet=None, timestamp=120, tool_name="xxneedlexx"),
        dict(common, id=1501, snippet=tail[:120], timestamp=110, tool_name=None),
    ]
    print(f"tool substring search: {vm_steps} SQLite VM steps (rounded to 100)")
    assert 0 < vm_steps < 12_000


def test_interrupted_tool_scan_returns_completed_rows_and_releases_reader(search_store):
    import time
    from persistence.conversation.search_budget import SearchBudget, current_search

    db = search_store
    db._write_sql(
        "INSERT INTO messages(session_id, role, content, timestamp) VALUES ('visible', 'tool', ?, ?)",
        [("unrelated", i) for i in range(1000)] + [("needle", 1000)] * 3, many=True)
    with db._read_ctx() as conn:
        conn.execute("SELECT id FROM messages LIMIT 1").fetchone()
    ticks = 0

    def cancel():
        nonlocal ticks
        ticks += 1
        return ticks >= 12

    budget = SearchBudget(time.monotonic() + 30, 30, cancel)
    token = current_search.set(budget)
    try:
        hits = search_messages(db, "needle", role_filter=["tool"], fields=("id",))
    finally:
        current_search.reset(token)
    assert budget.partial and hits == [{"id": 1003}, {"id": 1002}]
    assert len(search_messages(db, "unrelated", role_filter=["tool"], fields=("id",))) == 20
