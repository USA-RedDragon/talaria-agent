"""The leftovers gate reads nothing while the agent still waits on its own work."""

from __future__ import annotations

from types import SimpleNamespace

import agent.turn_stop_gates as gates
from tools import created_paths as cp


def _agent():
    return SimpleNamespace(
        session_id="S-1", _inherited_conversation_id="chat-1", _subagent_id=None, _parent_subagent_id=None,
        _current_task_id="t-left", _current_turn_id="turn-1",
        _interim_content_was_streamed=lambda _text: False, _emit_interim_assistant_message=lambda _msg: None,
        _flush_messages_to_session_db=lambda *_a: None)


def test_pending_work_is_checked_before_the_ledger(monkeypatch):
    monkeypatch.setenv("HERMES_LEFTOVERS_ON_STOP", "1")
    monkeypatch.setattr(cp, "pending_work", lambda _agent: ["subagent sa-1"])

    calls: list = []
    monkeypatch.setattr(cp, "pending", lambda *a, **k: calls.append(a) or [{"path": "/x"}])
    assert gates._leftovers_notice(_agent()) is None
    assert calls == []
