"""A restart that comes while the previous carrier still runs its turns must not carry.

The previous carrier holds ``.turn-carry.lock`` until it exits. ``carry_restart`` used to take the same lock with
a blocking ``flock`` on the event loop: the gateway froze, the shutdown watchdog killed it (exit 75) minutes
later, and the turn it had just resumed (a goal continuation) was lost as ``unknown``. It now hands its turns
over at their boundaries the 0131 way, never waiting on the lock.
"""
import asyncio
import fcntl
import os
import threading

import pytest

from gateway import turn_boundary, turn_carry, turn_handoff
from tests.gateway.test_restart_turn_carry import _claimed_turn, _old_runner, _reserve_profile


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


def test_a_restart_during_a_previous_carry_does_not_block_on_its_lock(owner, tmp_path):
    _reserve_profile(tmp_path)
    _claimed_turn(owner, "chat")
    runner = _old_runner(owner)
    holder = os.open(turn_carry.lock_path(tmp_path), os.O_RDWR | os.O_CREAT, 0o600)
    fcntl.flock(holder, fcntl.LOCK_EX)  # the previous carrier, still running its own turns
    outcome = []
    thread = threading.Thread(target=lambda: outcome.append(asyncio.run(turn_carry.carry_restart(runner))),
                              daemon=True)
    try:
        thread.start()
        thread.join(5.0)
        assert not thread.is_alive(), "carry_restart blocked on the previous carrier's lock (event loop frozen)"
        assert outcome == [False]
    finally:
        os.close(holder)  # lets a blocked flock end, so a red run does not leak its thread
        thread.join(5.0)
