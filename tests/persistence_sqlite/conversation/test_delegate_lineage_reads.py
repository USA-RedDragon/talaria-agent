import sqlite3
from collections import Counter
from types import SimpleNamespace

import pytest

from persistence.conversation.lineage import CompressionChild
from persistence.conversation.messages import NewMessage
from persistence.conversation.sessions import NewSession
from tools.delegate_tool_registry import _owns_subagent_record, _resolve_session_lineage


def _rotate(store, old, new):
    store.lineage.publish_compression_child(
        old, CompressionChild(new, "cli"), [NewMessage("assistant", "summary")],
        require_compression_lease=False,
    )


def test_durable_ownership_reuses_resume_walks_within_a_generation(backend, scope_a):
    store = backend.open(scope_a)
    store.sessions.create(NewSession("root", "cli"))
    store.sessions.create(NewSession("foreign", "cli"))
    _rotate(store, "root", "tip")
    parent = SimpleNamespace(session_id="tip", persistence=store)
    records = [{"owner_agent_session_id": "root"}, {"owner_agent_session_id": "foreign"}]
    statements = []
    with store.holder()._read_ctx() as conn:
        conn.set_trace_callback(statements.append)
    try:
        for _ in range(10):
            assert [_owns_subagent_record(record, parent) for record in records] == [True, False]
    finally:
        with store.holder()._read_ctx() as conn:
            conn.set_trace_callback(None)

    walked = Counter(sql for sql in statements if sql.startswith("SELECT 1 FROM messages WHERE session_id"))
    assert walked == {
        "SELECT 1 FROM messages WHERE session_id = 'tip' LIMIT 1": 2,
        "SELECT 1 FROM messages WHERE session_id = 'foreign' LIMIT 1": 1,
    }
    guards = sum(sql.upper() == "PRAGMA MAIN.DATA_VERSION" for sql in statements)
    assert len(statements) <= 55, (len(statements), guards)


@pytest.mark.parametrize("single_connection", [False, True])
def test_committed_rotations_refresh_previous_resolution(backend, scope_a, monkeypatch, single_connection):
    store = backend.open(scope_a)
    store.sessions.create(NewSession("root", "cli"))
    if single_connection:
        monkeypatch.setattr(store.holder(), "_wal_active", False)
    agent = SimpleNamespace(persistence=store)
    assert _resolve_session_lineage("root", agent) == "root"
    _rotate(store, "root", "tip")
    assert _resolve_session_lineage("root", agent) == "tip"
    _rotate(store, "tip", "tail")
    assert _resolve_session_lineage("root", agent) == "tail"


def test_pinned_snapshot_does_not_publish_its_tip_after_external_commit(backend, scope_a):
    store = backend.open(scope_a)
    store.sessions.create(NewSession("root", "cli"))
    _rotate(store, "root", "tip")
    agent = SimpleNamespace(persistence=store)
    assert _resolve_session_lineage("root", agent) == "tip"
    holder = store.holder()
    with holder.transcript_read_snapshot() as check:
        assert check.pinned
        assert _resolve_session_lineage("root", agent) == "tip"
        with sqlite3.connect(holder.db_path) as writer:
            writer.execute("UPDATE sessions SET parent_session_id = NULL WHERE id = 'tip'")
        assert _resolve_session_lineage("root", agent) == "tip"
    assert _resolve_session_lineage("root", agent) == "root"


def test_same_session_id_in_another_store_cannot_reuse_the_tip(backend, scope_a, scope_b):
    here, there = backend.open(scope_a), backend.open(scope_b)
    for store in (here, there):
        store.sessions.create(NewSession("root", "cli"))
    _rotate(here, "root", "here")
    _rotate(there, "root", "there")
    here_agent, there_agent = (SimpleNamespace(persistence=store) for store in (here, there))
    assert _resolve_session_lineage("root", here_agent) == "here"
    assert _resolve_session_lineage("root", there_agent) == "there"
    assert _resolve_session_lineage("root", here_agent) == "here"


def test_failed_walk_fallback_is_not_cached_without_a_new_write(backend, scope_a):
    store = backend.open(scope_a)
    store.sessions.create(NewSession("root", "cli"))
    _rotate(store, "root", "tip")
    agent = SimpleNamespace(persistence=store)
    holder = store.holder()
    with holder._read_ctx() as conn:
        conn.set_authorizer(lambda action, *args: sqlite3.SQLITE_DENY if action == sqlite3.SQLITE_READ else sqlite3.SQLITE_OK)
    try:
        assert _resolve_session_lineage("root", agent) == "root"
    finally:
        with holder._read_ctx() as conn:
            conn.set_authorizer(None)
    assert _resolve_session_lineage("root", agent) == "tip"
