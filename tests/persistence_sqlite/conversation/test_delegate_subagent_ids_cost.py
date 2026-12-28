import sqlite3
from contextlib import contextmanager

from persistence import SessionId
from persistence.conversation.lineage import CompressionChild
from persistence.conversation.messages import NewMessage
from persistence.conversation.sessions import NewSession, SessionLineageKind
from persistence.sqlite._holder import StoreHolder
from persistence.sqlite.conversation._store import sessions as store_sessions


def _rotate(store, old, new):
    store.lineage.publish_compression_child(
        old, CompressionChild(new, "cli"), [NewMessage("assistant", "summary")], require_compression_lease=False)


def _kid(store, sid, parent, agent_id):
    store.sessions.create(NewSession(sid, "subagent", parent_session_id=SessionId(parent),
                                     lineage_kind=SessionLineageKind.DELEGATE,
                                     model_config={"_delegate_from": parent, "_subagent_id": agent_id}))


def _old_seeds(holder, session_id):
    seeds = []
    for sid in reversed(store_sessions._session_lineage_root_to_tip(holder, session_id)):
        row = holder._read_one("SELECT model_config FROM sessions WHERE id = ?", (sid,))
        config = store_sessions._parse_model_config(row[0]) if row is not None else {}
        if config.get("_delegate_from"):
            break
        seeds.append(sid)
        if config.get("_branched_from"):
            break
    return seeds


def _traced(store, call):
    statements = []
    with store.holder()._read_ctx() as conn:
        conn.set_trace_callback(statements.append)
    try:
        return call(), statements
    finally:
        with store.holder()._read_ctx() as conn:
            conn.set_trace_callback(None)


def _lineage(store, segments, kids):
    store.sessions.create(NewSession("root", "cli"))
    prev = "root"
    for i in range(segments):
        _rotate(store, prev, f"seg{i}")
        prev = f"seg{i}"
    for k in range(kids):
        _kid(store, f"kid{k}", "root" if k % 2 else prev, f"sa-{k}")
        if k % 3 == 0:
            store.sessions.end(SessionId(f"kid{k}"), "agent_close")
    return prev


def test_subagent_ids_cost_does_not_grow_with_the_lineage_and_repeat_polls_read_nothing(backend, scope_a):
    store = backend.open(scope_a)
    tip = _lineage(store, 12, 40)
    poll = [SessionId(tip), SessionId(tip)]
    first, statements = _traced(store, lambda: store.lineage.delegate_subagent_ids(poll))
    assert set(first) == {f"sa-{k}" for k in range(40)}
    assert len(statements) <= 3, statements
    again, statements = _traced(store, lambda: store.lineage.delegate_subagent_ids(poll))
    assert again == first
    assert not [s for s in statements if "sessions" in s], statements


def test_other_tree_growth_does_not_rescan_markers(backend, scope_a, monkeypatch):
    store = backend.open(scope_a)
    tip = _lineage(store, 2, 40)
    store.sessions.create(NewSession('other', 'cli'))
    poll = [SessionId(tip)]
    first = store.lineage.delegate_subagent_ids(poll)
    _kid(store, 'sibling', 'other', 'sa-other')
    with _all_traced(monkeypatch) as statements:
        assert store.lineage.delegate_subagent_ids(poll) == first
    assert not [s for s in statements if 'tree(id)' in s or 'count(*)' in s]
    with sqlite3.connect(store.holder().db_path) as other:
        other.execute("UPDATE sessions SET model_config = json_set(model_config, '$._subagent_id', 'new') "
                      "WHERE id = 'kid1'")
    assert set(store.lineage.delegate_subagent_ids(poll)) == (set(first) - {'sa-1'}) | {'new'}


def test_subagent_ids_follow_every_child_change(backend, scope_a):
    store = backend.open(scope_a)
    tip = _lineage(store, 3, 4)
    poll = [SessionId(tip)]
    assert set(store.lineage.delegate_subagent_ids(poll)) == {"sa-0", "sa-1", "sa-2", "sa-3"}
    _kid(store, "late", tip, "sa-late")
    assert "sa-late" in store.lineage.delegate_subagent_ids(poll)
    store.sessions.end(SessionId("late"), "agent_close")
    assert "sa-late" in store.lineage.delegate_subagent_ids(poll)
    with sqlite3.connect(store.holder().db_path) as other:
        other.execute("DELETE FROM sessions WHERE id = 'kid1'")
    assert "sa-1" not in store.lineage.delegate_subagent_ids(poll)


def test_seed_walk_matches_the_segment_by_segment_walk(backend, scope_a):
    store = backend.open(scope_a)
    tip = _lineage(store, 5, 2)
    store.sessions.create(NewSession("branch", "cli", parent_session_id=SessionId("seg1"),
                                     model_config={"_branched_from": "seg1"}))
    _rotate(store, "branch", "branch-tip")
    _kid(store, "nested", "kid0", "sa-nested")
    _rotate(store, "nested", "nested-tip")
    holder = store.holder()
    with sqlite3.connect(holder.db_path) as other:
        other.execute("INSERT INTO sessions (id, source, started_at, parent_session_id, model_config) "
                      "VALUES ('loop-a', 'cli', 1, 'loop-b', 'not json'), ('loop-b', 'cli', 1, 'loop-a', '[]'), "
                      "('orphan', 'cli', 1, 'missing', NULL), ('blank', 'cli', 1, '', '{}')")
    for sid in (tip, "seg2", "root", "branch-tip", "nested-tip", "kid0", "loop-a", "orphan", "blank", "missing", ""):
        with holder._read_ctx() as conn:
            assert store_sessions._delegate_seeds_on(conn, sid) == _old_seeds(holder, sid), sid


def test_repeat_poll_after_unrelated_writes_skips_the_tree_scan_with_a_hundred_children(backend, scope_a, monkeypatch):
    store = backend.open(scope_a)
    tip = _lineage(store, 3, 100)
    poll = [SessionId("root"), SessionId(tip)]
    first = store.lineage.delegate_subagent_ids(poll)
    for round_ in range(3):
        store.messages.append(SessionId(tip), NewMessage("user", f"unrelated {round_}"))
        with sqlite3.connect(store.holder().db_path) as other:
            other.execute("UPDATE sessions SET title = ? WHERE id = 'kid4'", (f"renamed {round_}",))
        with _all_traced(monkeypatch) as statements:
            again = store.lineage.delegate_subagent_ids(poll)
        assert again == first
        assert not [s for s in statements if "json_each" in s], statements
        assert len(statements) <= 5, statements


@contextmanager
def _all_traced(monkeypatch):
    statements = []
    borrow = StoreHolder._read_ctx

    @contextmanager
    def traced(self, *args, **kwargs):
        with borrow(self, *args, **kwargs) as conn:
            conn.set_trace_callback(statements.append)
            try:
                yield conn
            finally:
                conn.set_trace_callback(None)

    with monkeypatch.context() as patch:
        patch.setattr(StoreHolder, "_read_ctx", traced)
        yield statements

def test_cached_subagent_ids_follow_adds_finishes_compressions_and_deletes(backend, scope_a):
    store = backend.open(scope_a)
    tip = _lineage(store, 2, 6)
    poll = [SessionId(tip)]

    def fresh():
        return set(store_sessions._delegate_subagent_ids_scan(store.holder(), [tip]))

    assert set(store.lineage.delegate_subagent_ids(poll)) == fresh()
    _kid(store, "late", tip, "sa-late")
    assert set(store.lineage.delegate_subagent_ids(poll)) == fresh()
    _kid(store, "nested", "late", "sa-nested")
    assert "sa-nested" in store.lineage.delegate_subagent_ids(poll)
    store.sessions.end(SessionId("late"), "agent_close")
    assert set(store.lineage.delegate_subagent_ids(poll)) == fresh()
    _rotate(store, "kid0", "kid0-next")
    assert set(store.lineage.delegate_subagent_ids(poll)) == fresh()
    holder = store.holder()
    with sqlite3.connect(holder.db_path) as other:
        other.execute("DELETE FROM sessions WHERE id = 'nested'")
    assert "sa-nested" not in store.lineage.delegate_subagent_ids(poll)
    _kid(store, "nested", "late", "sa-renested")
    assert "sa-renested" in store.lineage.delegate_subagent_ids(poll)
    assert set(store.lineage.delegate_subagent_ids(poll)) == fresh()
