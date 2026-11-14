"""Only a user cancel answers a turn with "not processed, send it again"; every other failed or
interrupted turn keeps the user's message (``agent/turn_failure_copy.py``)."""

from __future__ import annotations

import threading
from types import SimpleNamespace
from unittest.mock import MagicMock

import pytest

from agent.interrupt_control import NEW_MESSAGE_INTERRUPT_REASON, InterruptControlMixin
from tests.fixtures.legacy_seed import append_message, create_session
from agent.turn_failure_copy import (
    AUTOMATION_INTERRUPTED_NOTICE, CANCELLED_PARTIAL_TURN_NOTICE, CANCELLED_TURN_NOTICE,
    FAILED_TURN_DISPLAY_KIND, FAILED_TURN_NOTICE, PARTIAL_FAILED_TURN_NOTICE, failed_turn_notice,
    untyped_failed_turn_display_kind,
)

# What the closers wrote before this change; stored rows still carry these exact strings.
_OLD_FAILED = "Your request was not processed. Send it again if you still want me to carry it out."
_OLD_PARTIAL = ("This turn did not complete. Some actions may already have run; verify their effects "
                "before resending.")


class _Agent(InterruptControlMixin):
    """The attributes ``interrupt()`` touches, without building an AIAgent."""

    def __init__(self):
        self._execution_thread_id = None
        self._active_children_lock = threading.Lock()
        self._active_children = []
        self.quiet_mode = True


@pytest.mark.parametrize("stop, cancelled", [
    (lambda a: a.hard_interrupt(), True),                      # Stop / prompt.cancel / Ctrl-C
    (lambda a: a.interrupt(), True),                           # bare user interrupt
    (lambda a: a.interrupt("deploy it instead"), False),       # a new message interrupts
    (lambda a: a.interrupt(tool_reason=NEW_MESSAGE_INTERRUPT_REASON), False),  # TUI busy queue
    (lambda a: a.hard_interrupt("Gateway restarting", tool_reason="gateway shutdown"), False),
    (lambda a: a.interrupt("watchdog", hard_cancel=True, tool_reason="turn liveness watchdog"), False),
])
def test_only_a_user_cancel_marks_the_turn_cancelled(stop, cancelled):
    agent = _Agent()
    stop(agent)
    agent.clear_interrupt()  # the finalizer clears the interrupt BEFORE the failed-turn closer runs
    assert agent._turn_user_cancelled is cancelled


def _closer_agent(db, cancelled):
    def flush(messages):
        append_message(db, "s1", messages[-1]["role"], messages[-1]["content"],
                          display_kind=messages[-1].get("display_kind"))

    return SimpleNamespace(_session_db=db, persistence=db, session_id="s1", _flush_messages_to_session_db=flush,
                           provider="p", model="m", _turn_user_cancelled=cancelled)


@pytest.mark.parametrize("result, cancelled, notice", [
    ({"failed": True, "failure_reason": "rate_limit"}, False, FAILED_TURN_NOTICE),
    ({"failed": True, "failure_reason": "billing"}, False, FAILED_TURN_NOTICE),
    ({"interrupted": True}, False, FAILED_TURN_NOTICE),       # interrupted by a new message / restart
    ({"interrupted": True}, True, CANCELLED_TURN_NOTICE),     # the user pressed Stop
    ({"failed": True}, True, FAILED_TURN_NOTICE),             # a stale flag never relabels a failure
])
def test_failed_turn_boundary_copy_follows_the_cause(tmp_path, monkeypatch, result, cancelled, notice):
    from agent.conversation_loop import _close_durable_failed_turn
    from tests.fixtures.legacy_seed import owner_store
    from tests.fixtures.storage_read import transcript_rows

    monkeypatch.setenv("HERMES_HOME", str(tmp_path))
    db = owner_store(tmp_path)
    create_session(db, "s1", "tui", model="m")
    append_message(db, "s1", "user", "rename the build job")
    messages = [{"role": "user", "content": "rename the build job"}]
    _close_durable_failed_turn(_closer_agent(db, cancelled), {"completed": False, "messages": messages, **result})
    stored = transcript_rows(db, "s1")
    assert [(r["role"], r["content"], r["display_kind"]) for r in stored] == [
        ("user", "rename the build job", None), ("assistant", notice, FAILED_TURN_DISPLAY_KIND)]
    db.close()


def test_run_conversation_resets_the_cancel_flag_after_closing_the_turn(monkeypatch):
    """A Stop of one turn must not make the next failed turn read as cancelled."""
    import agent.conversation_loop as loop

    agent = SimpleNamespace(_turn_user_cancelled=True, provider="p", model="m")
    monkeypatch.setattr(loop, "_run_conversation_turn", lambda *a, **k: {"completed": True, "messages": []})
    monkeypatch.setattr("agent.turn_finalizer.settle_held_final", lambda *a: None)
    monkeypatch.setattr("agent.turn_context.export_current_turn_boundary", lambda a, r, u: r)
    monkeypatch.setattr("agent.voice_turn_route.end_voice_turn_route", lambda a: None)
    loop.run_conversation(agent, "hi")
    assert agent._turn_user_cancelled is False


def test_notice_copy_never_asks_for_a_resend_unless_cancelled():
    tool_turn = [{"role": "assistant", "tool_calls": [{"id": "t"}]}, {"role": "tool", "content": "ok"}]
    assert failed_turn_notice([]) == FAILED_TURN_NOTICE
    assert failed_turn_notice(tool_turn) == PARTIAL_FAILED_TURN_NOTICE
    assert failed_turn_notice([], cancelled=True) == CANCELLED_TURN_NOTICE == _OLD_FAILED
    assert failed_turn_notice(tool_turn, cancelled=True) == CANCELLED_PARTIAL_TURN_NOTICE == _OLD_PARTIAL
    from gateway.session_settlement_recovery import RESTART_INTERRUPT_NOTICE, SHUTDOWN_INTERRUPT_NOTICE
    for notice in (FAILED_TURN_NOTICE, PARTIAL_FAILED_TURN_NOTICE, RESTART_INTERRUPT_NOTICE,
                   SHUTDOWN_INTERRUPT_NOTICE):
        assert "again" not in notice and "resend" not in notice and "kept" in notice
    assert "Some actions may already have run" in PARTIAL_FAILED_TURN_NOTICE


@pytest.mark.parametrize("content", [
    _OLD_FAILED, _OLD_PARTIAL, FAILED_TURN_NOTICE, PARTIAL_FAILED_TURN_NOTICE, AUTOMATION_INTERRUPTED_NOTICE,
    f"  {_OLD_FAILED}\n",
])
def test_untyped_boundary_rows_are_still_recognized(content):
    assert untyped_failed_turn_display_kind("assistant", content) == FAILED_TURN_DISPLAY_KIND
    assert untyped_failed_turn_display_kind("user", content) is None


def test_untyped_recognition_stays_exact():
    assert untyped_failed_turn_display_kind("assistant", f"Note: {FAILED_TURN_NOTICE}") is None


@pytest.mark.parametrize("cancelled, hard", [(False, False), (True, True)])
def test_backoff_interrupt_keeps_the_steer_unless_the_user_cancelled(cancelled, hard):
    from agent.turn_recovery import abort_turn_on_interrupt

    agent = MagicMock()
    agent._turn_user_cancelled = cancelled
    abort_turn_on_interrupt(agent, [{"role": "user", "content": "x"}], [], 1,
                            abort_message="stopped", interrupt_text="stopped")
    agent.clear_interrupt.assert_called_once_with(hard_cancel=hard)


@pytest.mark.parametrize("messages, notice", [
    ([{"role": "user", "content": "rename the build job"}], FAILED_TURN_NOTICE),
    ([{"role": "user", "content": "x"}, {"role": "assistant", "tool_calls": [{"id": "t"}]},
      {"role": "tool", "content": "ok"}], PARTIAL_FAILED_TURN_NOTICE),
])
def test_gateway_failed_turn_boundary_keeps_the_message(messages, notice):
    """The messaging gateway (Telegram etc.) closes failed turns itself; its copy follows the same rule."""
    from gateway.run_turn_persistence import GatewayTurnPersistenceMixin

    got = GatewayTurnPersistenceMixin._hmwa_failed_turn_notice(None, {"messages": messages, "history_offset": 0})
    assert got == notice and "again" not in got


def test_steer_stays_buffered_after_a_user_stop(monkeypatch):
    from agent.conversation_loop import _hand_back_leftover_steer

    agent = SimpleNamespace(_turn_user_cancelled=True, _drain_leftover_steer=lambda: "late steer")
    result = {"completed": False, "interrupted": True}
    _hand_back_leftover_steer(agent, result)
    assert "pending_steer" not in result
    agent._turn_user_cancelled = False
    _hand_back_leftover_steer(agent, result)
    assert result["pending_steer"] == "late steer"
