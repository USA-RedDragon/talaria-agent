"""A goal paused for a decision only the user can give resumes when the user answers, and the
answer's turn is judged and continued; a pause the user made by hand stays paused."""

from __future__ import annotations

from unittest.mock import patch

import pytest

from tests.gateway.test_goal_verdict_send import (
    _drain_until,
    _make_runner_with_adapter,
    hermes_home,
)


@pytest.mark.asyncio
async def test_answer_resumes_goal_paused_for_a_question_and_continues(hermes_home):
    runner, adapter, session_entry, src = _make_runner_with_adapter()
    from hermes_cli.goals import GoalManager

    mgr = GoalManager(session_entry.session_id)
    mgr.set("ship it")
    mgr.state.awaiting_user = "Approve the deploy?"
    mgr.pause("waiting for your decision: Approve the deploy?")
    mgr.state.awaiting_user = "Approve the deploy?"
    mgr._save()

    assert await runner._post_turn_resume_on_answer(session_entry=session_entry) is True
    with patch("hermes_cli.goals.judge_goal", return_value=("continue", "approved, deploying", False, None, False)):
        await runner._post_turn_goal_continuation(
            session_entry=session_entry, source=src, final_response="Deploying now.")
        await _drain_until(lambda: adapter.sends and adapter._pending_messages)
    assert "Continuing toward goal" in adapter.sends[0]["content"]
    assert adapter._pending_messages


@pytest.mark.asyncio
async def test_hand_paused_goal_is_not_resumed_by_a_message(hermes_home):
    runner, _adapter, session_entry, _src = _make_runner_with_adapter()
    from hermes_cli.goals import GoalManager

    mgr = GoalManager(session_entry.session_id)
    mgr.set("ship it")
    mgr.pause("user-paused")
    assert await runner._post_turn_resume_on_answer(session_entry=session_entry) is False
    assert GoalManager(session_entry.session_id).state.status == "paused"
