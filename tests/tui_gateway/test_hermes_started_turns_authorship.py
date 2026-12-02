"""A turn the TUI gateway starts by itself stores a row that says Hermes wrote it.

Sanitized from a real chat: the goal continuation prompt showed as the user's own message because the turn's row
was stamped from its display kind, and a goal turn carries none. Each Hermes-started turn names its author.
"""

from __future__ import annotations

import pytest

from tests.tui_gateway.test_tui_gateway_server import _session
from tui_gateway import server

GOAL = "[Continuing toward your standing goal]\nGoal: make the loader faster\nContinue working toward this goal."


@pytest.fixture
def submitted(monkeypatch):
    calls = []
    monkeypatch.setattr(server, "_emit", lambda *a, **kw: None)
    monkeypatch.setattr(server, "_run_prompt_submit", lambda *a, **kw: calls.append((a, kw)) or True)
    return calls


def test_the_goal_continuation_turn_is_hermes_goal(submitted):
    session = _session(running=False)
    server._run_post_turn_followups("r", "sid_goal_author", session, {}, GOAL)
    ((args, kwargs),) = submitted
    assert args[3] == GOAL
    assert kwargs["user_authorship"] == {"by": "hermes", "kind": "goal"}


def test_a_notification_turn_is_hermes_whatever_its_display_kind(submitted):
    session = _session(running=True)
    server._notif_submit("r", "sid_note", session, "finished", "dispatch failed")
    server._notif_submit("r", "sid_note", session, "done", "dispatch failed", display_kind="process_complete")
    server._notif_submit("r", "sid_note", session, "card", "dispatch failed", user_authorship={"by": "hermes", "kind": "kanban"})
    authors = [kwargs["user_authorship"] for _args, kwargs in submitted]
    assert authors == [{"by": "hermes", "kind": "note"}, {"by": "hermes", "kind": "process_notice"},
                       {"by": "hermes", "kind": "kanban"}]

