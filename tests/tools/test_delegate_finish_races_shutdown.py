"""A child that finished just before the restart's hard interrupt keeps its outcome and closes its session.

Found live 2026-12-14 (roll t98): sa-0-377cf12b finished at 19:40:26.120 and the handoff's interrupt landed 79 ms
later. Its record read ``completed`` with ``stop_cause=gateway_shutdown`` and its session never got an ``ended_at``.
"""

import time
from types import SimpleNamespace
from unittest.mock import patch

from tests.tools.test_delegate_continue import _parent
from tests.tools.test_delegate_resumable import _db_rows
from tests.tools.test_todo_lane_ends import _run

COMPLETED = {"status": "completed", "exit_reason": "completed"}


def _mark_row(parent, sid):
    from tools import delegate_tool_resumable as r

    for db in r._profile_dbs():
        r._write(
            db,
            lambda ledger: ledger.mark_subagents_gateway_shutdown(
                **r._owner_identity()
            ),
        )


def test_a_child_finishing_just_before_the_interrupt_keeps_its_normal_stop_cause():
    from tools import delegate_tool_resumable as r

    parent = _parent("race-0")
    run = _run(parent, "sa-done")
    with patch.object(r, "_child_cwd", return_value=None):
        r.record_start(run)
        _mark_row(parent, "sa-done")  # the restart stamps every running row it owns
        run.child._delegate_stop_cause = "gateway_shutdown"
        run.child._delegate_restart_handoff = True
        r.record_stop(run, COMPLETED)
    state, pinned, record = _db_rows(parent)["sa-done"]
    assert (state, pinned, record["outcome"]) == ("completed", 0, "completed")
    assert record.get("stop_cause") is None


def test_a_finished_child_closes_its_session_even_when_the_restart_flagged_it():
    from tools.delegate_tool_child_run import _ChildRun

    calls = []
    child = SimpleNamespace(
        _delegate_restart_handoff=True,
        session_id="s-done",
        close=lambda: calls.append("close"),
        release_clients=lambda: calls.append("release"),
        _finalize_owned_session_row=lambda: calls.append("finalize"),
    )
    run = SimpleNamespace(
        child=child,
        final_entry=dict(COMPLETED),
        _close_deferred=False,
        keep_background_processes=lambda: None,
    )
    _ChildRun.close_resources(run)
    assert "close" in calls and "finalize" not in calls, calls
    assert getattr(child, "_end_session_on_close", True) is True


def test_a_child_interrupted_mid_turn_is_still_handed_off_with_gateway_shutdown():
    from tools import delegate_tool_resumable as r
    from tools.delegate_tool_child_run import _ChildRun

    parent = _parent("race-1")
    run = _run(parent, "sa-cut")
    handed = {
        "status": "interrupted",
        "exit_reason": "handed_off",
        "stop_cause": "gateway_shutdown",
    }
    with patch.object(r, "_child_cwd", return_value=None):
        r.record_start(run)
        _mark_row(parent, "sa-cut")
        run.child._delegate_restart_handoff = True
        r.record_stop(run, handed)
    state, _pinned, record = _db_rows(parent)["sa-cut"]
    assert (state, record["resume_mode"], record["stop_cause"]) == (
        "resumable",
        "AUTO_ON_BOOT",
        "gateway_shutdown",
    )

    calls = []
    child = SimpleNamespace(
        _delegate_restart_handoff=True,
        session_id="s-cut",
        close=lambda: calls.append("close"),
        release_clients=lambda: calls.append("release"),
        _finalize_owned_session_row=lambda: calls.append("finalize"),
    )
    _ChildRun.close_resources(
        SimpleNamespace(
            child=child,
            final_entry=handed,
            _close_deferred=False,
            keep_background_processes=lambda: None,
        )
    )
    assert "release" in calls and "close" not in calls, calls
    assert child._end_session_on_close is False


def test_the_migration_repairs_a_completed_record_stamped_gateway_shutdown_and_its_open_session(
    tmp_path,
):
    import json

    from persistence.sqlite._holder import StoreHolder
    from persistence.sqlite._schema_ddl import SCHEMA_VERSION
    from persistence.sqlite.conversation._store.sessions import create_session

    path = tmp_path / "state.db"
    old = StoreHolder(db_path=path)
    for sid in ("child-a", "child-b", "child-live"):
        create_session(old, sid, source="subagent")
    stopped = time.time() - 60

    def row(sid, state, cause, outcome, session):
        old._conn.execute(
            "INSERT INTO resumable_subagents (subagent_id, state, pinned, stop_cause, record_json, created_at, "
            "updated_at) VALUES (?,?,0,?,?,?,?)",
            (
                sid,
                state,
                cause,
                json.dumps(
                    {"outcome": outcome, "session_id": session, "stopped_at": stopped}
                ),
                stopped - 5,
                stopped,
            ),
        )

    row(
        "sa-a", "completed", "gateway_shutdown", "completed", "child-a"
    )  # this incident
    row(
        "sa-b", "completed", None, "completed", "child-b"
    )  # finished, session left open
    row(
        "sa-real", "resumable", "gateway_shutdown", "interrupted", "child-live"
    )  # a real handoff: untouched
    old._conn.commit()
    old._conn.execute("UPDATE schema_version SET version = ?", (SCHEMA_VERSION - 1,))
    old._conn.commit()
    old.close()

    new = StoreHolder(db_path=path)
    try:
        causes = dict(
            new._conn.execute(
                "SELECT subagent_id, stop_cause FROM resumable_subagents"
            ).fetchall()
        )
        assert causes == {"sa-a": None, "sa-b": None, "sa-real": "gateway_shutdown"}
        ended = {
            i: (e, r)
            for i, e, r in new._conn.execute(
                "SELECT id, ended_at, end_reason FROM sessions"
            )
        }
        assert ended["child-a"][0] == stopped and ended["child-a"][1] == "agent_close"
        assert ended["child-b"][0] == stopped
        assert ended["child-live"] == (None, None)
        assert (
            new._conn.execute(
                "SELECT state FROM resumable_subagents WHERE subagent_id='sa-real'"
            ).fetchone()[0]
            == "resumable"
        )
    finally:
        new.close()
