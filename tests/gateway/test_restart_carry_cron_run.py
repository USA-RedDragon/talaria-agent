"""gateway.restart_turn_handoff_per_turn with a cron run in the old gateway at the restart: the run is carried like a
turn. It goes on to its end on the carrier, which keeps the device connections (and the background processes'
handoff that closes them) until it ended, while the next gateway takes the profile at once. Before, the restart fell
back to the single handover (0131): every new turn of the profile waited until the stop's cron drain had waited for
the run and then interrupted it.

The next gateway also leaves the carrier's cron execution alone: the carrier may run in another pod, whose pids the
next gateway cannot see, so its dead-owner sweep marked the execution of the still running run ``unknown``.
"""

import asyncio
import os
import time

import pytest

from gateway import turn_boundary, turn_carry, turn_handoff
from tests.gateway.test_restart_turn_carry import _claimed_turn, _old_runner, _reserve_profile, _until

from tests.cron._sqlite_fixtures import execution_transaction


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


def _cron_runner(owner, runs):
    runner = _old_runner(owner)
    runner._active_cron_job_count = lambda: runs[0]
    runner._restart_safe_cron_count = lambda: 0
    return runner


def _handed(monkeypatch):
    handed = []
    from gateway.run_shutdown import GatewayShutdownMixin

    async def hand_off(runner):
        handed.append(time.monotonic())
    monkeypatch.setattr(GatewayShutdownMixin, "_stop_hand_off_processes", staticmethod(hand_off))
    return handed


@pytest.mark.asyncio
async def test_a_cron_run_is_carried_to_its_end_and_holds_the_device_connections(owner, tmp_path, monkeypatch):
    _reserve_profile(tmp_path)
    row, _live, agent = _claimed_turn(owner, "chat")
    agent._executing_tools = False  # in a model call
    handed = _handed(monkeypatch)
    runs = [1]  # a cron job runs in this process
    runner = _cron_runner(owner, runs)
    carry = asyncio.ensure_future(turn_carry.carry_restart(runner))
    # The next gateway takes the profile at once instead of the 0131 fallback (carry_restart returned False).
    await asyncio.wait_for(_until(lambda: turn_carry.released() or carry.done()), 5.0)
    assert not carry.done(), "the restart fell back to the single handover for the cron run"
    assert turn_carry.released()
    # The chat turn ends; the cron run still runs here: the device connections (the process handoff) stay.
    from tests.fixtures.legacy_seed import settle_session_input
    settle_session_input(owner.persistence, epoch=owner.epoch, admission_id=row["admission_id"],
                         generation=row["generation"], outcome="completed")
    await asyncio.sleep(0.5)
    assert handed == []
    assert not carry.done()
    # The cron run ends: the processes go over and the carry ends.
    ended = time.monotonic()
    runs[0] = 0
    await asyncio.wait_for(carry, 5.0)
    assert len(handed) == 1 and handed[0] - ended < 1.0
    assert carry.result() is True
    os.close(runner._turn_carry.lock_fd)


@pytest.mark.asyncio
async def test_a_cron_run_alone_is_carried(owner, tmp_path, monkeypatch):
    _reserve_profile(tmp_path)
    handed = _handed(monkeypatch)
    runs = [1]
    runner = _cron_runner(owner, runs)
    carry = asyncio.ensure_future(turn_carry.carry_restart(runner))
    await asyncio.wait_for(_until(lambda: turn_carry.released() or carry.done()), 5.0)
    assert not carry.done()
    await asyncio.sleep(0.3)
    assert handed == []
    runs[0] = 0
    assert await asyncio.wait_for(carry, 5.0) is True
    assert len(handed) == 1
    os.close(runner._turn_carry.lock_fd)


@pytest.mark.asyncio
async def test_a_cron_run_past_the_ceiling_goes_to_the_stop(owner, tmp_path, monkeypatch):
    _reserve_profile(tmp_path)
    handed = _handed(monkeypatch)
    runner = _cron_runner(owner, [1])
    runner.config.restart_turn_carry_ceiling_seconds = 1.0
    started = time.monotonic()
    assert await asyncio.wait_for(turn_carry.carry_restart(runner), 10.0) is True
    assert time.monotonic() - started < 5.0
    assert len(handed) == 1  # at the ceiling the processes go over; the stop's cron drain interrupts the run
    os.close(runner._turn_carry.lock_fd)


def test_the_next_gateway_leaves_the_carriers_cron_execution_alone(tmp_path, monkeypatch):
    from cron import executions
    monkeypatch.setattr(executions, "EXECUTIONS_FILE", None, raising=False)
    execution = executions.create_execution("job1", source="scheduler")
    executions.mark_execution_running(execution["id"])
    # The carrier wrote the row: its pid, as its own pod sees it, is no live process here.
    carrier_pid = 2 ** 22 + 17
    with execution_transaction() as conn:
        conn.execute("UPDATE executions SET process_id=?, pid=?, process_started_at=? WHERE id=?",
                     ("carrier-process", carrier_pid, 12345, execution["id"]))
    monkeypatch.setattr(turn_carry, "live_carrier_pid", lambda home: carrier_pid)
    assert executions.recover_interrupted_executions() == 0
    assert executions.get_execution(execution["id"])["status"] == "running"
    # Once the carrier exited, a row it left is recovered as before.
    monkeypatch.setattr(turn_carry, "live_carrier_pid", lambda home: None)
    assert executions.recover_interrupted_executions() == 1
    assert executions.get_execution(execution["id"])["status"] != "running"
