"""session_search recall: a chat finds its own finished subagents' work, and a long query whose
words are spread across messages is not empty."""
import json
import time

import pytest

from tools.session_search_tool import session_search
from tests.fixtures.storage_holder import raw_holder
from tests.fixtures.legacy_seed import append_message, create_session, end_session, owner_store


@pytest.fixture
def db(tmp_path):
    return owner_store(tmp_path)


def _search(db, query, current="parent", **kw):
    return json.loads(session_search(query=query, db=db, persistence=db, current_session_id=current, **kw))


def _child(db, sid, parent, text, *, end=None, source="subagent"):
    create_session(db, sid, source=source, parent_session_id=parent)
    append_message(db, sid, role="user", content=f"task for {sid}")
    append_message(db, sid, role="assistant", content=text)
    if end:
        end_session(db, sid, end)


def _parent_with_compacted_history(db):
    create_session(db, "parent", source="local")
    append_message(db, "parent", role="user", content="old plan: adrenotools driver zebra notes")
    append_message(db, "parent", role="assistant", content="old answer about adrenotools driver zebra")
    from persistence.conversation.messages import NewMessage
    db.messages.compact("parent", [NewMessage.from_live(m) for m in (
        {"role": "user", "content": "Summary of earlier work"},
        {"role": "assistant", "content": "Acknowledged"},
    )])
    append_message(db, "parent", role="user", content="live message about quokka routing")


class TestFinishedSubagents:
    def test_finished_child_found_from_parent(self, db):
        _parent_with_compacted_history(db)
        _child(db, "kid", "parent", "turnip findings: the vulkan icd needs patching", end="agent_close")
        res = _search(db, "turnip vulkan")
        assert [r["session_id"] for r in res["results"]] == ["kid"]
        assert res["results"][0]["parent_session_id"] == "parent"
        assert res["results"][0]["subagent"] is True

    def test_grandchild_and_sibling_see_finished_child(self, db):
        create_session(db, "parent", source="local")
        append_message(db, "parent", role="user", content="hello")
        _child(db, "kid", "parent", "ibuprofen cadence analysis", end="agent_close")
        _child(db, "grand", "kid", "grandchild found mandrake ledger", end="agent_close")
        create_session(db, "sib", source="subagent", parent_session_id="parent")
        append_message(db, "sib", role="user", content="sibling task")
        assert [r["session_id"] for r in _search(db, "mandrake ledger", current="sib")["results"]] == ["grand"]
        assert [r["session_id"] for r in _search(db, "ibuprofen cadence", current="sib")["results"]] == ["kid"]

    @pytest.mark.parametrize("reason", ["agent_close", "gateway_restart", "shutdown", "session_reset"])
    def test_any_end_reason_means_finished(self, db, reason):
        create_session(db, "parent", source="local")
        append_message(db, "parent", role="user", content="hello")
        _child(db, "kid", "parent", "pelican manifest results", end=reason)
        assert [r["session_id"] for r in _search(db, "pelican manifest")["results"]] == ["kid"]

    def test_running_child_stays_hidden(self, db):
        create_session(db, "parent", source="local")
        append_message(db, "parent", role="user", content="hello")
        _child(db, "kid", "parent", "walrus telemetry draft")
        res = _search(db, "walrus telemetry")
        assert res["count"] == 0
        assert res["skipped_live_context"] == 1
        assert "live context" in res["message"]

    def test_unended_child_with_no_recent_writes_is_finished(self, db):
        create_session(db, "parent", source="local")
        append_message(db, "parent", role="user", content="hello")
        _child(db, "kid", "parent", "heron schema review")
        old = time.time() - 7200
        raw_holder(db)._execute_write(lambda c: c.execute("UPDATE messages SET timestamp = ? WHERE session_id = 'kid'", (old,)))
        assert [r["session_id"] for r in _search(db, "heron schema")["results"]] == ["kid"]

    def test_current_active_rows_stay_hidden_with_a_reason(self, db):
        _parent_with_compacted_history(db)
        res = _search(db, "quokka routing")
        assert res["count"] == 0
        assert res["skipped_live_context"] == 1
        assert "live context" in res["message"]

    def test_other_chats_subagents_stay_hidden(self, db):
        create_session(db, "parent", source="local")
        append_message(db, "parent", role="user", content="hello")
        create_session(db, "other", source="local")
        append_message(db, "other", role="user", content="hi")
        _child(db, "okid", "other", "falcon dossier contents", end="agent_close")
        assert _search(db, "falcon dossier")["count"] == 0

    def test_no_current_session_hides_subagents(self, db):
        create_session(db, "parent", source="local")
        _child(db, "kid", "parent", "badger registry notes", end="agent_close")
        assert json.loads(session_search(query="badger registry", db=db, persistence=db))["count"] == 0

    def test_compacted_rows_of_current_chat_found(self, db):
        _parent_with_compacted_history(db)
        res = _search(db, "adrenotools zebra")
        assert [r["session_id"] for r in res["results"]] == ["parent"]


class TestLongQueries:
    def _seed(self, db):
        create_session(db, "a", source="local")
        append_message(db, "a", role="user", content="Thor save editor and Turnip drivers")
        create_session(db, "b", source="local")
        append_message(db, "b", role="user", content="adrenotools gpu_driver packaging for the zebra title screen")
        create_session(db, "c", source="local")
        append_message(db, "c", role="user", content="Re:Zero walkthrough")
        create_session(db, "cur", source="local")
        append_message(db, "cur", role="user", content="unrelated")

    def test_words_spread_across_messages_fall_back_to_any_word(self, db):
        self._seed(db)
        res = _search(db, "Thor Re:Zero title screen Turnip adrenotools gpu_driver", current="cur")
        assert res["count"] >= 2
        assert {r["session_id"] for r in res["results"]} >= {"a", "b"}
        assert res["match_mode"] == "all_terms_then_any_terms" or res["match_mode"] == "any_terms"
        assert all(r["match"] == "any_terms" for r in res["results"])
        assert "ANY of its words" in res["match_note"]

    def test_exact_hits_come_first_and_are_labeled(self, db):
        self._seed(db)
        create_session(db, "full", source="local")
        append_message(db, "full", role="user", content="Turnip adrenotools driver walkthrough")
        res = _search(db, "Turnip adrenotools", current="cur")
        modes = [r["match"] for r in res["results"]]
        assert modes[0] == "all_terms"
        res = _search(db, "Turnip adrenotools walkthrough", current="cur")
        assert res["results"][0]["session_id"] == "full"
        assert res["results"][0]["match"] == "all_terms"
        assert res["match_mode"] == "all_terms_then_any_terms"

    def test_all_terms_mode_reported_when_enough_match(self, db):
        create_session(db, "one", source="local")
        append_message(db, "one", role="user", content="solo gryphon query")
        res = _search(db, "gryphon query", current="cur")
        assert res["match_mode"] == "all_terms"
        assert "match_note" not in res

    def test_explicit_operators_are_not_relaxed(self, db):
        self._seed(db)
        res = _search(db, "Thor AND adrenotools", current="cur")
        assert res["count"] == 0


@pytest.mark.parametrize("sort,expected", [("oldest", ["one", "two"]), ("newest", ["two", "one"])])
def test_tool_scan_expiry_keeps_verified_index_hits(db, monkeypatch, sort, expected):
    import tools.session_search_tool as tool

    query = "SEV-1 tracker 12/22 - 12/28 filter_ok Start Date"
    for sid in ("one", "two", "wrong"):
        create_session(db, sid, source="local")
        text = query.replace("filter_ok", "filter ok") if sid == "wrong" else query
        append_message(db, sid, role="tool", content=text, tool_name="terminal")
    monkeypatch.setattr(tool, "_TOOL_SCAN_SECONDS", 0, raising=False)
    res = _search(db, query, role_filter="tool", sort=sort, limit=2)
    assert [r["session_id"] for r in res["results"]] == expected
    assert res["partial"] and "tool" in res["note"]


def test_scoped_full_search_work_is_independent_of_other_sessions(db, monkeypatch):
    import tools.session_search_tool as tool

    create_session(db, "target", source="local")
    create_session(db, "noise", source="local")
    first = append_message(db, "target", role="user", content="rare marble notebook")
    raw_holder(db)._execute_write(lambda conn: conn.executemany(
        "INSERT INTO messages(session_id, role, content, timestamp) "
        "VALUES ('noise', 'assistant', 'marble marble marble notebook', ?)",
        ((i,) for i in range(20_000))))
    best = append_message(db, "target", role="assistant", content="marble marble marble notebook")
    tool_hit = append_message(db, "target", role="tool", content="marble", tool_name="terminal")
    raw_holder(db)._execute_write(lambda conn: conn.execute(
        "UPDATE messages SET active = 0, compacted = 1 WHERE id = ?", (best,)))
    polls = 0

    def cancelled(thread_id):
        nonlocal polls
        polls += 1
        return polls > 100

    monkeypatch.setattr(tool, "is_thread_interrupted", cancelled)
    for query, current, sort, expected in (
        ("marble", "parent", None, [best, first]),
        ("marble OR rare", "parent", None, [best, first]),
        ("marble", "target", None, [best]),
        ("arbl", "parent", "oldest", [first, best]),
    ):
        polls = 0
        result = _search(db, query, session_id="target", current=current, sort=sort, detail="full")
        assert not result.get("partial"), (query, current, polls)
        assert [hit["match_message_id"] for hit in result["results"]] == expected
        assert all(hit["detail"] == "full" for hit in result["results"])
        assert 0 < polls <= 100

    polls = 0
    monkeypatch.setattr(tool, "_TOOL_SCAN_SECONDS", 0)
    result = _search(db, "marble", session_id="target", role_filter="tool", detail="full")
    assert result["partial"]
    assert [hit["match_message_id"] for hit in result["results"]] == [tool_hit]
    assert 0 < polls <= 100


def test_long_session_with_interleaved_global_matches_finishes_before_deadline(db):
    create_session(db, "long", source="local")
    create_session(db, "noise", source="local")
    raw_holder(db)._execute_write(lambda conn: conn.executemany(
        "INSERT INTO messages(session_id, role, content, timestamp) VALUES (?, 'assistant', ?, ?)",
        (("long", "unrelated", i) if i % 2 else ("noise", "marble", i) for i in range(60_000))))
    from persistence.sqlite.conversation._store.search import _fts_match_sql
    sql, params = _fts_match_sql("messages_fts", "marble", "ORDER BY m.id", limit=10, offset=0,
                                 session_ids=["long"], role_filter=None, source_filter=None,
                                 exclude_sources=None, include_inactive=False)
    plan = raw_holder(db)._read_all("EXPLAIN QUERY PLAN " + sql, params)
    assert any("VIRTUAL TABLE INDEX" in row[3] and ">" in row[3] and "<" in row[3] for row in plan)
    match = append_message(db, "long", role="assistant", content="marble")
    result = _search(db, "marble", session_id="long", detail="full")
    assert not result.get("partial")
    assert [hit["match_message_id"] for hit in result["results"]] == [match]


def test_cancelled_search_stops_before_reading(db):
    from tools.interrupt import set_interrupt

    set_interrupt(True)
    try:
        result = _search(db, "missing", role_filter="tool")
    finally:
        set_interrupt(False)
    assert not result["success"] and "cancel" in result["error"].lower()


def test_date_range_separator_does_not_break_word_search(db):
    create_session(db, "notes", source="local")
    query = "SEV-1 tracker 12/22 - 12/28 filter_ok Start Date"
    append_message(db, "notes", role="assistant", content=query)
    result = _search(db, query, role_filter="assistant,tool")
    assert [hit["session_id"] for hit in result["results"]] == ["notes"]


def test_hard_deadline_includes_title_lookup(db, monkeypatch):
    import threading
    import tools.session_search_tool as tool

    release = threading.Event()
    done = threading.Event()

    def blocked(*args):
        release.wait(2)
        done.set()

    monkeypatch.setattr(tool, "_title_match_result", blocked)
    monkeypatch.setattr(tool, "_HARD_SECONDS", 0.2, raising=False)
    try:
        result = _search(db, "missing")
        assert not done.is_set()
        assert result["partial"] and not result["results"]
    finally:
        release.set()
        assert done.wait(2)


def test_discovery_omits_oversized_tool_body_before_redaction(db):
    create_session(db, "one", source="local")
    append_message(db, "one", role="tool", content="largeneedle " + "z" * 2_000_000, tool_name="terminal")
    result = _search(db, "largeneedle", role_filter="tool")
    anchor = result["results"][0]["messages"][0]
    assert "omitted" in anchor["content"] and "largeneedle" not in anchor["content"]
