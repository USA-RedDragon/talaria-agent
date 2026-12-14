"""A plan step's ``done_when`` stat on a slow device never holds the gateway event loop.

``GoalManager.check_step_artifacts`` makes one blocking stat per open step, which for a device chat is a remote
exec with a 15 s timeout. Every gateway caller (the ``/goal step list`` slash command, the post-turn judge)
reaches it through an executor; this holds that with a device whose stat takes 2 s.
"""
import asyncio
import threading
import time
from types import SimpleNamespace
from unittest.mock import AsyncMock, MagicMock, patch

import pytest

from hermes_cli import goals
from hermes_cli.goals import GoalManager
from tests.gateway.test_resume_tail_cold import _LoopSteps
from tests.hermes_cli.test_goal_device_gates import FakeDevice, device, hermes_home

BOUND = 0.03
SLOW = 2.0


@pytest.fixture
def slow_device(device, monkeypatch):
    real = FakeDevice.execute

    def slow(self, command, *args, **kwargs):
        if "stat " in command:
            threading.Event().wait(SLOW)
        return real(self, command, *args, **kwargs)
    monkeypatch.setattr(FakeDevice, "execute", slow)
    return device


def _runner(mgr):
    from gateway.run import GatewayRunner

    runner = object.__new__(GatewayRunner)
    runner._get_executor = lambda: None
    runner._get_goal_manager_for_event = AsyncMock(return_value=(mgr, SimpleNamespace(session_id=mgr.session_id)))
    runner._warm_goals_session_db = AsyncMock()
    runner._goal_max_turns_from_config = lambda: 20
    runner._goal_stuck_turns_from_config = lambda: 3
    runner._defer_goal_status_notice_after_delivery = AsyncMock()
    runner._enqueue_goal_continuation = AsyncMock()
    return runner


def _goal(sid):
    mgr = GoalManager(sid)
    mgr.set("ship it")
    mgr.add_step("Measure the baseline", done_when="out/base.txt", newer_than=1.0)
    return mgr


async def _ticks(task, steps):
    """Run ``task`` while a ticker proves the loop is still turning; return (result, ticks)."""
    ticks = 0

    async def ticker():
        nonlocal ticks
        while True:
            await asyncio.sleep(0)
            ticks += 1
    tick = asyncio.ensure_future(ticker())
    try:
        result = await task
    finally:
        tick.cancel()
    return result, ticks


@pytest.mark.asyncio
async def test_goal_step_list_on_a_slow_device_leaves_the_loop_free(slow_device, monkeypatch):
    from gateway.run import GatewayRunner

    steps = _LoopSteps(monkeypatch)
    mgr = _goal("slow-step-list")
    runner = _runner(mgr)
    event = MagicMock()
    event.source = None
    event.get_command_args.return_value = "step list"
    started = time.monotonic()
    out, ticks = await _ticks(GatewayRunner._handle_goal_command(runner, event), steps)
    assert time.monotonic() - started >= SLOW  # the stat really ran, and was awaited
    assert "Measure the baseline" in out.output if hasattr(out, "output") else "Measure the baseline" in out
    assert ticks > 100, ticks  # the loop kept turning while the stat ran
    assert steps.longest < BOUND, steps.longest


@pytest.mark.asyncio
async def test_post_turn_evaluation_checks_once_and_leaves_the_loop_free(slow_device, monkeypatch):
    from gateway.run import GatewayRunner

    steps = _LoopSteps(monkeypatch)
    mgr = _goal("slow-post-turn")
    runner = _runner(mgr)
    (slow_device.root / "out").mkdir()
    (slow_device.root / "out" / "base.txt").write_text("data")
    with patch("hermes_cli.goals.judge_goal", return_value=("continue", "more", False, None, False)):
        _, ticks = await _ticks(GatewayRunner._post_turn_goal_continuation(
            runner, session_entry=SimpleNamespace(session_id="slow-post-turn"), source=None,
            final_response="measured"), steps)
    stats = [c for c in slow_device.calls if "stat " in c["command"]]
    assert len(stats) == 1, stats  # exactly one check per evaluation
    assert ticks > 100, ticks
    assert steps.longest < BOUND, steps.longest
    fresh = goals.GoalManager("slow-post-turn")
    assert fresh.state.plan[0].status == "done" and "out/base.txt" in fresh.state.plan[0].done_evidence
