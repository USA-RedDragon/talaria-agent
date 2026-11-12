"""sessions.reclaim_orphaned_turn_leases: a lease row this process wrote after its turn ended."""
import os

import pytest

import persistence.core.turn_holders as turn_holders
from persistence.sqlite._state.errors import SessionTurnLeaseLostError
from persistence.sqlite.conversation._store.messages import _check_transcript_write_guards
from persistence_assembly import open_persistence, profile_scope
from process_identity import holder_namespace_token
from tests.agent.test_turn_facade_lease import _agent, _Unused
from tests.fixtures.storage_holder import raw_holder
from tests.fixtures.storage_seed import seed_session


@pytest.fixture()
def db():
    store = open_persistence(profile_scope())
    seed_session(store, "s1", "cli")
    yield store
    store.close()


@pytest.fixture(autouse=True)
def _reset_holders():
    yield
    turn_holders.set_enabled(False)
    turn_holders._live.clear()


def _own(turn="s1:t:abcd"):
    return f"pid={os.getpid()}{holder_namespace_token()}:turn={turn}:platform=cli"


def _guard(db):
    holder = raw_holder(db)
    holder._execute_write(lambda conn: _check_transcript_write_guards(
        holder, conn, "s1", None, reject_active_turn_lease=True))


def _lease_holder(db):
    with raw_holder(db)._read_ctx() as conn:
        row = conn.execute("SELECT holder FROM session_turn_leases WHERE conversation_id='s1'").fetchone()
    return row[0] if row else None


def _acquire(db, holder):
    return db.coordination.try_acquire_turn_lease(session_id="s1", holder=holder)


def _orphan(db, holder):
    assert _acquire(db, holder)
    assert _lease_holder(db) == holder


def test_default_keeps_an_orphaned_row_until_expiry(db):
    _orphan(db, _own())
    with pytest.raises(SessionTurnLeaseLostError):
        _guard(db)
    assert not _acquire(db, _own("s1:t:next"))


def test_enabled_guard_reclaims_this_process_orphan(db):
    turn_holders.set_enabled(True)
    _orphan(db, _own())
    _guard(db)
    assert _lease_holder(db) is None


def test_enabled_acquire_reclaims_this_process_orphan(db):
    turn_holders.set_enabled(True)
    _orphan(db, _own())
    assert _acquire(db, _own("s1:t:next"))
    assert _lease_holder(db) == _own("s1:t:next")


def test_enabled_keeps_a_live_turn_of_this_process(db):
    turn_holders.set_enabled(True)
    turn_holders.admitted(_own())
    _orphan(db, _own())
    with pytest.raises(SessionTurnLeaseLostError):
        _guard(db)
    assert not _acquire(db, _own("s1:t:next"))


def test_enabled_keeps_another_process_row(db):
    turn_holders.set_enabled(True)
    other = f"pid=1{holder_namespace_token()}:turn=s1:t:abcd:platform=cli"
    _orphan(db, other)
    turn_holders._live.clear()
    with pytest.raises(SessionTurnLeaseLostError):
        _guard(db)


class _FailingRelease:
    """The release write fails, as when state.db stays locked past the write patience."""

    def __init__(self, coordination):
        self._coordination = coordination

    def __getattr__(self, name):
        return getattr(self._coordination, name)

    def release_turn_lease(self, *, session_id, holder):
        import sqlite3
        raise sqlite3.OperationalError("database is locked")


def _admit(agent):
    from agent.turn_facade_lease import admit_durable_turn_lease
    return admit_durable_turn_lease(
        agent, session_id="s1", relay_turn_id="s1:t:abcd",
        task_context={"session_id": "s1", "task_id": "t", "platform": "cli"}, conversation_history=None)


@pytest.mark.parametrize("enabled", [False, True])
def test_failed_release_leaves_a_row_only_the_setting_reclaims(db, monkeypatch, enabled):
    import agent.turn_facade_lease as facade
    monkeypatch.setattr(facade, "_reclaim_orphaned_leases", lambda: enabled)
    monkeypatch.setattr("agent.turn_liveness.resolve_turn_liveness_settings", lambda cfg: (None, 1.0))
    admission = _admit(_agent(_Unused(), persistence=db))
    lease = admission.lease
    assert lease is not None
    assert lease.holder in turn_holders._live
    with pytest.raises(SessionTurnLeaseLostError):
        _guard(db)
    lease.persistence = type("Failing", (), {"coordination": _FailingRelease(db.coordination)})()
    lease.release()
    assert lease.holder not in turn_holders._live
    assert _lease_holder(db) == lease.holder
    if enabled:
        _guard(db)
        assert _lease_holder(db) is None
    else:
        with pytest.raises(SessionTurnLeaseLostError):
            _guard(db)


def test_refused_acquisition_unregisters(db, monkeypatch):
    import agent.turn_facade_lease as facade
    monkeypatch.setattr(facade, "_reclaim_orphaned_leases", lambda: True)
    monkeypatch.setattr("agent.turn_liveness.resolve_turn_liveness_settings", lambda cfg: (None, 1.0))
    _acquire(db, f"pid=1{holder_namespace_token()}:turn=x:platform=cli")
    agent = _agent(_Unused(), persistence=db)
    agent._interrupt_requested = True
    admission = _admit(agent)
    assert admission.lease is None
    assert not turn_holders._live
