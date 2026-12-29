"""``history_mentions`` reads only the rows that can name a candidate, and answers as the full messages scan does."""

from __future__ import annotations

import contextlib
import json
import sqlite3

import pytest

from persistence.sqlite.authority import _admission_media as media

ROOT = "/media/native-inputs"
SESSIONS = 1800
ROWS_PER_SESSION = 20
MENTIONED = 300


def _digest(index: int) -> str:
    return f"{index:064x}"


def _ref(index: int, name: str = "pic.png") -> dict[str, str]:
    digest = _digest(index)
    return {"path": f"{ROOT}/{digest}/{name}", "sha256": digest, "size": 1}


def _insert(holder, rows):
    def write(conn):
        conn.executemany("INSERT OR IGNORE INTO sessions (id, source, started_at) VALUES (?, 'cli', 1)",
                         sorted({(session,) for session, _ in rows}))
        conn.executemany("INSERT INTO messages (session_id, role, content, timestamp, active) "
                         "VALUES (?, 'user', ?, 1, 1)", rows)
        return conn.execute("SELECT max(id) FROM messages").fetchone()[0]
    return holder._execute_write(write)


def _set_content(holder, row_id, content):
    holder._execute_write(lambda conn: conn.execute("UPDATE messages SET content=? WHERE id=?", (content, row_id)))


def _full_scan(holder, references):
    with holder._read_ctx() as conn:
        return frozenset(media._history_mentions(conn, references))


def _mentions(holder, references):
    return frozenset(media.history_mentions(holder, references)[1])


@contextlib.contextmanager
def _counting_reads(holder):
    """Counts the SQLite VM steps and content bytes every read on *holder* runs: work, not wall time."""
    counted = {"steps": 0}
    original = holder._read_ctx

    @contextlib.contextmanager
    def counting(*args, **kwargs):
        with original(*args, **kwargs) as conn:
            def tick():
                counted["steps"] += 1
                return 0
            conn.set_progress_handler(tick, 100)
            try:
                yield conn
            finally:
                conn.set_progress_handler(None, 0)

    holder._read_ctx = counting
    try:
        yield counted
    finally:
        del holder._read_ctx


def _filler(session: int, row: int) -> str:
    return f"session {session} turn {row}: " + "the quick brown fox jumps over the lazy dog / " * 6


def _history(holder):
    rows = []
    for session in range(SESSIONS):
        for row in range(ROWS_PER_SESSION):
            text = _filler(session, row)
            index = session * ROWS_PER_SESSION + row
            if index % (SESSIONS * ROWS_PER_SESSION // MENTIONED) == 0:
                text += f" see {ROOT}/{_digest(index)}/pic.png"
            rows.append((f"s{session}", text))
    _insert(holder, rows)


def test_a_release_reads_no_more_than_the_rows_that_can_name_its_media(store):
    holder = store.holder()
    _history(holder)
    references = [_ref(0), _ref(10**9), _ref(10**9 + 1)]
    assert _mentions(holder, references) == {references[0]["path"]}
    with _counting_reads(holder) as full:
        _full_scan(holder, references)
    for release in range(5):
        _insert(holder, [("s1", f"new turn {release} names {ROOT}/{_digest(10**9 + release)}/pic.png")])
        _set_content(holder, 7 + release, _filler(0, 7) + f" steer {ROOT}/{_digest(2 * 10**9)}/pic.png")
        fresh = [_ref(10**9 + release), _ref(2 * 10**9), _ref(3 * 10**9 + release)]
        with _counting_reads(holder) as one:
            seen = _mentions(holder, fresh)
        assert seen == {fresh[0]["path"], fresh[1]["path"]}
        assert one["steps"] * 50 < full["steps"], (one, full)


def _cases(holder, conn_factory):
    old = _ref(1)
    escaped = _ref(2, "two words.png")
    backslash = _ref(3)
    json_backslash = _ref(4)
    late = _ref(5)
    updated = _ref(6)
    deleted = _ref(7)
    branch = _ref(8)
    foreign = _ref(9)
    unicode_name = _ref(10, "photo é.png")
    never = _ref(11)
    upper = {"path": f"{ROOT}/{'A' * 64}/x.png", "sha256": "A" * 64, "size": 1}
    everything = [old, escaped, backslash, json_backslash, late, updated, deleted, branch, foreign, unicode_name,
                  never, upper]
    first = _insert(holder, [
        ("a", f"look at {old['path']}"),
        ("a", json.dumps({"text": f"{escaped['sha256']}/two words.png"})),
        ("a", f"C:\\cache\\{backslash['sha256']}\\pic.png"),
        ("a", json.dumps({"p": f"C:\\cache\\{json_backslash['sha256']}\\pic.png"})),
        ("a", json.dumps({"p": f"{unicode_name['sha256']}/photo é.png"})),
        ("a", f"stale {deleted['path']}"),
        ("a", "plain text"),
        ("a", f"{'f' * 10}{upper['sha256']}/x.png"),
        ("a", f"{foreign['sha256']}/other.png and {foreign['sha256']}"),
    ])
    yield everything
    _insert(holder, [("a", f"added {late['path']}")])
    yield everything
    _set_content(holder, first - 2, f"merged steer {updated['path']}")
    yield everything
    holder._execute_write(lambda conn: conn.execute("DELETE FROM messages WHERE id=?", (first - 3,)))
    yield everything
    _insert(holder, [("branch", f"copied {branch['path']}")])
    yield everything
    other = conn_factory()
    try:
        other.execute("UPDATE messages SET content=? WHERE id=?", (f"by another writer {never['path']}", first - 2))
        other.commit()
    finally:
        other.close()
    yield everything
    _set_content(holder, first - 2, "steer withdrawn")
    yield everything


def test_mentions_match_the_full_scan_at_every_step(store):
    holder = store.holder()
    _insert(holder, [("a", _filler(0, row)) for row in range(50)])
    for references in _cases(holder, lambda: sqlite3.connect(holder.db_path)):
        assert _mentions(holder, references) == _full_scan(holder, references)


def test_an_update_from_another_connection_between_releases_is_seen(store):
    holder = store.holder()
    image = _ref(42)
    row = _insert(holder, [("a", "nothing yet"), ("a", "still nothing")])
    assert _mentions(holder, [image]) == frozenset()
    other = sqlite3.connect(holder.db_path)
    try:
        other.execute("UPDATE messages SET content=? WHERE id=?", (f"now {image['path']}", row - 1))
        other.commit()
    finally:
        other.close()
    assert _mentions(holder, [image]) == {image["path"]}


def test_many_updates_between_releases_still_match(store):
    holder = store.holder()
    image = _ref(43)
    row = _insert(holder, [("a", f"row {index}") for index in range(20)])
    assert _mentions(holder, [image]) == frozenset()
    _set_content(holder, row - 10, f"named {image['path']}")
    for index in range(5):
        _set_content(holder, row, f"churn {index}")
    holder._execute_write(lambda conn: conn.execute(
        "DELETE FROM messages_content_changes WHERE seq < (SELECT max(seq) FROM messages_content_changes)"))
    assert _mentions(holder, [image]) == {image["path"]}


@pytest.mark.parametrize("statement", [
    "DROP TRIGGER messages_media_content_update",
    "DROP TRIGGER messages_media_content_insert",
])
def test_a_missing_change_log_falls_back_to_the_full_scan(store, statement):
    holder = store.holder()
    image = _ref(44)
    row = _insert(holder, [("a", "x"), ("a", "y")])
    assert _mentions(holder, [image]) == frozenset()
    holder._execute_write(lambda conn: conn.execute(statement))
    _set_content(holder, row - 1, f"named {image['path']}")
    assert _mentions(holder, [image]) == {image["path"]}


def test_a_change_log_dropped_and_restored_between_releases_rebuilds(store):
    from persistence.sqlite._schema import _execute_ddl_skipping_settled_triggers
    from persistence.sqlite._schema_ddl import MESSAGES_CONTENT_CHANGES_SQL
    holder = store.holder()
    image = _ref(46)
    row = _insert(holder, [("a", "x"), ("a", "y")])
    assert _mentions(holder, [image]) == frozenset()
    holder._execute_write(lambda conn: conn.execute("DROP TRIGGER messages_media_content_update"))
    _set_content(holder, row - 1, f"named {image['path']}")
    holder._execute_write(lambda conn: _execute_ddl_skipping_settled_triggers(conn.cursor(), MESSAGES_CONTENT_CHANGES_SQL))
    assert _mentions(holder, [image]) == {image["path"]}


def test_an_out_of_order_row_id_is_seen(store):
    holder = store.holder()
    image = _ref(45)
    row = _insert(holder, [("a", "x"), ("a", "y"), ("a", "z")])
    holder._execute_write(lambda conn: conn.execute("DELETE FROM messages WHERE id=?", (row - 1,)))
    assert _mentions(holder, [image]) == frozenset()
    holder._execute_write(lambda conn: conn.execute(
        "INSERT INTO messages (id, session_id, role, content, timestamp, active) VALUES (?, 'a', 'user', ?, 1, 1)",
        (row - 1, f"restored {image['path']}")))
    assert _mentions(holder, [image]) == {image["path"]}


def test_recent_hit_and_repeated_miss_skip_history_across_restart(store, backend, monkeypatch):
    holder = store.holder()
    old, latest, missing = _ref(0), _ref(50_000), _ref(60_000)
    last = _insert(holder, [("archive", _ref(i)["path"] if i % 500 == 0 else _filler(0, i))
                            for i in range(50_000)] + [("current", latest["path"])])
    indexed = []
    add = media._MentionIndex.add

    def count(index, rows, *args):
        batch = list(rows)
        indexed.extend(i for i, _ in batch)
        return add(index, batch, *args)

    monkeypatch.setattr(media._MentionIndex, "add", count)
    for restart in (False, True):
        if restart:
            backend.reopen()
            assert store.holder() is not holder
            holder = store.holder()
            indexed.clear()
        with _counting_reads(holder) as cold:
            assert media.history_mentions(holder, [latest]) == (last, {latest["path"]})
        assert cold["steps"] < 100, cold
        with _counting_reads(holder) as hit:
            assert _mentions(holder, [latest]) == {latest["path"]}
        assert hit["steps"] * 2 < cold["steps"], (hit, cold)
        assert _mentions(holder, [old, latest, missing]) == {old["path"], latest["path"]}
        assert len(indexed) == len(set(indexed)) == 101
        with _counting_reads(holder) as repeated:
            assert _mentions(holder, [missing, _ref(60_001)]) == set()
        assert repeated["steps"] < 100, repeated
    _set_content(holder, last, missing["path"])
    with _counting_reads(holder) as changed:
        assert _mentions(holder, [old, latest, missing]) == {old["path"], missing["path"]}
    assert changed["steps"] < 100, changed
    assert indexed.count(last) == 2


def test_empty_candidates_only_read_the_watermark(store, monkeypatch):
    holder = store.holder()
    last = _insert(holder, [("a", _ref(1)["path"])])
    monkeypatch.setattr(media, "_indexed_mentions", lambda *_: pytest.fail("unexpected index work"))
    assert media.history_mentions(holder, []) == (last, set())


def test_many_copies_are_rechecked_only_once_per_snapshot(store, monkeypatch):
    holder = store.holder()
    image, missing = _ref(101), _ref(102)
    _insert(holder, [("a", image["path"])] * 850)
    matched = []
    scan = media._mentions_in

    def count(rows, references):
        batch = list(rows)
        matched.extend(batch)
        return scan(batch, references)

    monkeypatch.setattr(media, "_mentions_in", count)
    assert _mentions(holder, [image, missing]) == {image["path"]}
    assert len(matched) <= 850


def test_compaction_append_during_read_is_held_by_the_writer_and_next_snapshot(store, monkeypatch):
    from persistence.conversation.lineage import CompressionChild
    from persistence.conversation.messages import NewMessage

    holder = store.holder()
    before, after, unused = _ref(801), _ref(802), _ref(803)
    last = _insert(holder, [("origin", before["path"])])
    state = media._change_log_state

    def compress(conn):
        monkeypatch.setattr(media, "_change_log_state", state)
        store.lineage.publish_compression_child(
            "origin", CompressionChild(session_id="child", source="cli"),
            [NewMessage(role="assistant", content=after["path"])], require_compression_lease=False)
        return state(conn)

    refs = [before, after, unused]
    monkeypatch.setattr(media, "_change_log_state", compress)
    watermark, seen = store.admissions.history_mentions(refs)
    assert (watermark, seen) == (last, {before["path"]})
    found = store.admissions.unheld_media([after, unused], after_id=watermark, retain_history=True, media_root=ROOT)
    assert found.held == {after["path"]}
    assert list(found.candidates) == [unused]
    assert _mentions(holder, refs) == {before["path"], after["path"]}


def test_digest_search_covers_binary_nul_and_multiple_spellings(store):
    holder = store.holder()
    refs = [_ref(i) for i in range(6)]
    _insert(holder, [("a", "hidden\0" + refs[0]["path"]),
                     ("a", b"\xff" + refs[1]["path"].encode()),
                     ("a", "π" * 4096 + refs[2]["path"]),
                     ("a", "A" * 70 + refs[3]["sha256"] + "\\pic.png " + refs[4]["path"])])
    expected = {r["path"] for r in refs[:-1]}
    assert _full_scan(holder, refs) == expected
    assert _mentions(holder, refs) == expected


def test_posting_limit_falls_back_without_growing_the_discarded_cache(store, monkeypatch):
    holder = store.holder()
    monkeypatch.setattr(media, "_MAX_POSTINGS", 1)
    a, b = _ref(51), _ref(52)
    last = _insert(holder, [("a", a["path"])])
    assert _mentions(holder, [a, b]) == {a["path"]}
    _insert(holder, [("b", b["path"])])
    assert _mentions(holder, [a, b]) == {a["path"], b["path"]}
    monkeypatch.setattr(media, "_digest_rows", lambda *_: pytest.fail("postings already discarded"))
    _set_content(holder, last, b["path"])
    assert _mentions(holder, [a, b]) == {b["path"]}
    assert not media._index_for(holder).postings
