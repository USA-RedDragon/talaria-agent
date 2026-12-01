"""A deletion is logged with the ids, the reason and the code that asked for it."""
import logging

import pytest

import session_retention
from persistence import SessionId
from persistence.sqlite.conversation._store.messages import append_message
from persistence.sqlite.conversation._store.sessions import create_session
from tests.contracts._scopes import MEDIA_ROOT


@pytest.fixture()
def store(backend, scope_a):
    return backend.open(scope_a)


def _lines(caplog):
    return [r.getMessage() for r in caplog.records if r.getMessage().startswith("session deleted:")]


def test_delete_logs_who_asked(store, caplog):
    holder = store.holder()
    create_session(holder, "S1", source="cli")
    append_message(holder, "S1", role="user", content="hello")
    removed = store.sessions.delete(SessionId("S1"), media_root=MEDIA_ROOT)
    with caplog.at_level(logging.INFO, logger="hermes_state"):
        session_retention.after_sessions_removed(store, store.scope.profile_dir, removed, reason="delete",
                                                 primary="S1")
    lines = _lines(caplog)
    assert len(lines) == 1
    assert "reason=delete" in lines[0] and "primary=S1" in lines[0] and "ids=S1" in lines[0]
    # The caller skips the retention service itself and names this test.
    assert "caller=" in lines[0] and "test_session_delete_log:test_delete_logs_who_asked" in lines[0]


def test_nothing_removed_logs_nothing(store, caplog):
    with caplog.at_level(logging.INFO, logger="hermes_state"):
        session_retention.emit_session_deleted(store.scope.profile_dir, (), reason="delete", primary="gone")
    assert _lines(caplog) == []
