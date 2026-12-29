"""A goal paused for a decision only the user can give resumes when the user answers, and the
answer's turn is judged and continued; a pause the user made by hand stays paused."""

from __future__ import annotations

import asyncio
import threading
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


@pytest.mark.asyncio
@pytest.mark.parametrize('awaiting_user', [True, False])
async def test_goal_answer_only_submits_resume_when_awaiting_the_user(hermes_home, monkeypatch, awaiting_user):
    from hermes_cli.goals import GoalManager

    runner, _, session_entry, _ = _make_runner_with_adapter()
    goal = GoalManager(session_entry.session_id)
    goal.set('wait for a decision')
    goal.pause('waiting for decision')
    goal.state.awaiting_user = 'Proceed?' if awaiting_user else ''
    goal._save()
    loop_thread = threading.get_ident()
    resumed = []
    original = GoalManager.resume_if_answered

    def resume(manager):
        assert threading.get_ident() != loop_thread
        resumed.append(manager.session_id)
        return original(manager)

    submissions = []
    to_thread = asyncio.to_thread

    async def offload(fn, *args, **kwargs):
        submissions.append(fn)
        return await to_thread(fn, *args, **kwargs)

    monkeypatch.setattr(GoalManager, 'resume_if_answered', resume)
    monkeypatch.setattr(asyncio, 'to_thread', offload)
    assert await runner._post_turn_resume_on_answer(session_entry=session_entry) is awaiting_user
    assert GoalManager(session_entry.session_id).state.status == ('active' if awaiting_user else 'paused')
    assert resumed == ([session_entry.session_id] if awaiting_user else [])
    assert len(submissions) == 1 + awaiting_user


@pytest.mark.asyncio
async def test_post_turn_manager_bootstraps_its_cold_profile_in_the_load_job(hermes_home, monkeypatch):
    from hermes_cli import goals

    runner, _, session_entry, _ = _make_runner_with_adapter()
    goal = goals.GoalManager(session_entry.session_id)
    goal.set('read the right profile')
    assert goals._DB_CACHE.pop(str(hermes_home)) is not None
    loop_thread = threading.get_ident()
    dedicated = []
    execute = runner._run_in_executor_with_context

    async def run(fn, *args):
        dedicated.append(fn)
        return await execute(fn, *args)

    def load():
        def factory(sid):
            assert threading.get_ident() != loop_thread
            return goals.GoalManager(sid)
        return factory

    monkeypatch.setattr(runner, '_run_in_executor_with_context', run)
    loaded = await runner._post_turn_manager(session_entry, 'test goal', 'goals', load)
    assert loaded.state.goal == 'read the right profile'
    assert dedicated == []
