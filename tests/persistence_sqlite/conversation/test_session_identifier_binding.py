"""Session identifiers reach the SQLite store without stringifying unsupported values."""

import sqlite3
from threading import Event

import pytest

from persistence import PermanentStoreError
from persistence.conversation.sessions import NewSession, SessionCountQuery
from tests.fixtures.storage_holder import raw_holder


@pytest.mark.parametrize("identifier", [123, True])
def test_numeric_session_create_keeps_the_native_refusal(backend, scope_a, identifier):
    with pytest.raises(TypeError, match="can only concatenate str"):
        backend.open(scope_a).sessions.create(NewSession(identifier, "cli"))


@pytest.mark.parametrize("identifier", [["bad"], {"bad": 1}])
@pytest.mark.parametrize("compact", [False, True], ids=["full", "compact"])
def test_container_session_ids_keep_the_binding_error(backend, scope_a, identifier, compact):
    sessions = backend.open(scope_a).sessions
    with pytest.raises(PermanentStoreError) as refusal:
        sessions.get(identifier, compact=compact)
    assert isinstance(refusal.value.__cause__, sqlite3.ProgrammingError)
    with pytest.raises(PermanentStoreError) as refusal:
        sessions.create(NewSession(identifier, "cli"))
    assert isinstance(refusal.value.__cause__, sqlite3.ProgrammingError)
    assert sessions.count_sessions(SessionCountQuery(include_archived=True)) == 0


def test_container_session_id_keeps_the_binding_error_with_pending_usage(backend, scope_a, monkeypatch):
    store = backend.open(scope_a)
    sid = store.sessions.create(NewSession("valid", "cli"))
    holder = raw_holder(store)
    applying, release = Event(), Event()
    apply = holder._apply_token_batch

    def apply_after_release(batch):
        applying.set()
        assert release.wait(5)
        return apply(batch)

    monkeypatch.setattr(holder, "_apply_token_batch", apply_after_release)
    holder.queue_token_counts(sid, input_tokens=7)
    try:
        assert applying.wait(5)
        with pytest.raises(PermanentStoreError) as refusal:
            store.sessions.get(["valid"])
        assert isinstance(refusal.value.__cause__, sqlite3.ProgrammingError)
    finally:
        release.set()
        assert holder.flush_token_counts(session_id=sid)
    assert store.sessions.get(sid).input_tokens == 7
