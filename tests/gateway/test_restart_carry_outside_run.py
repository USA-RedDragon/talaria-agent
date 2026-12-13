"""gateway.restart_turn_handoff_per_turn with a running turn that has no canonical session (a chat whose
session the authority does not hold live, so its agent was never adopted): the restart used to read it as
"a turn runs outside a canonical session" and fall back to the single handover. That fallback cannot hand
such a turn over (it is not among the boundary turns), so the stop drained for 30 s, interrupted it and only
then released the profile: the next gateway took over 91 s after the SIGTERM. The turn is carried to its end
on the old gateway like a cron run, while the profile goes to the next gateway at once."""
import asyncio
import os
import time
from types import SimpleNamespace

import pytest

from gateway import turn_boundary, turn_carry, turn_handoff
from tests.gateway.test_restart_turn_carry import _claimed_turn, _old_runner, _reserve_profile, _until


@pytest.fixture(autouse=True)
def _clean(monkeypatch, tmp_path):
    monkeypatch.setenv("HERMES_HOME", str(tmp_path))
    monkeypatch.setattr(turn_handoff, "_handing_off", False)
    monkeypatch.setattr(turn_boundary, "_resuming", set())
    monkeypatch.setattr(turn_boundary, "_handed_off", set())
    monkeypatch.setattr(turn_carry, "_released", False)
    monkeypatch.setattr(turn_carry, "_api_target", None)
    monkeypatch.setattr(turn_carry, "_carrying", False)

    async def noop(*_a, **_k):
        return None
    for name in ("_stop_cron", "_hand_off_background", "_disconnect_messaging"):
        monkeypatch.setattr(turn_carry, name, noop)


def _runner_with_outside(owner, outside):
    runner = _old_runner(owner)
    runner._running_agent_items = lambda: [("agent:main:local:dm:other", agent) for agent in outside]
    return runner


@pytest.mark.asyncio
async def test_a_turn_with_no_canonical_session_is_carried_not_a_reason_to_fall_back(owner, tmp_path):
    _reserve_profile(tmp_path)
    outside = [SimpleNamespace(_executing_tools=False)]
    runner = _runner_with_outside(owner, outside)
    carry = asyncio.ensure_future(turn_carry.carry_restart(runner))
    await asyncio.wait_for(_until(lambda: turn_carry.released() or carry.done()), 5.0)
    assert not carry.done(), "the restart fell back to the single handover for the non-canonical turn"
    assert turn_carry.released()
    await asyncio.sleep(0.4)
    assert not carry.done(), "the carry ended while the turn still runs here"
    outside.clear()  # the turn ends
    await asyncio.wait_for(carry, 5.0)
    assert carry.result() is True
    os.close(runner._turn_carry.lock_fd)


@pytest.mark.asyncio
async def test_the_ceiling_still_ends_a_non_canonical_turn_that_never_ends(owner, tmp_path):
    _reserve_profile(tmp_path)
    runner = _runner_with_outside(owner, [SimpleNamespace(_executing_tools=False)])
    runner.config.restart_turn_carry_ceiling_seconds = 0.3
    started = time.monotonic()
    assert await asyncio.wait_for(turn_carry.carry_restart(runner), 5.0) is True
    assert time.monotonic() - started < 3.0
    os.close(runner._turn_carry.lock_fd)
