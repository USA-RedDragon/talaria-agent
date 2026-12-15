"""gateway.restart_turn_handoff_boundary keeps admission open during the boundary wait: a message sent after the
restart began starts its turn on the old owner at once, instead of waiting queued until the next gateway takes
the profile over. Admission closes once the turns that were running reached their boundaries; the turns that
started meanwhile are then asked to hand off at their next one. A turn handed off here is never claimed again
here: it waits queued for the next owner."""
import asyncio
from types import SimpleNamespace

import pytest

from gateway import turn_boundary, turn_handoff
from gateway.config import GatewayConfig, Platform
from gateway.drain_control import RESTART_WAIT_REASON, restart_wait_open
from gateway.run_shutdown import GatewayShutdownMixin
from gateway.session_events import SessionEvents
from gateway.session_pending_controls import PendingControls
from persistence.core.errors import AuthorityRefusal


@pytest.fixture(autouse=True)
def _clean(monkeypatch):
    monkeypatch.setattr(turn_handoff, "_handing_off", False)
    monkeypatch.setattr(turn_boundary, "_resuming", set())
    monkeypatch.setattr(turn_boundary, "_handed_off", set())


class _Authority:
    def __init__(self):
        self.sessions, self.adopted, self.executing = {}, {}, {}
        self.pending_results, self.pending_deliveries, self.steer_transfers = {}, {}, {}

    def start(self, session_id, admission_id, generation):
        """A claimed turn running in this process."""
        events = SessionEvents()
        events.execution = {"authority_epoch": 1, "execution_generation": generation, "admission_id": admission_id}
        self.sessions[session_id] = SimpleNamespace(event_stream=events, controls=PendingControls(events), route=session_id)
        agent = SimpleNamespace()
        self.adopted[session_id] = (generation, agent)
        self.executing[session_id] = generation
        return agent

    def hand_off(self, session_id):
        """The turn reached its boundary and the drain requeued it for the next owner."""
        admission_id = self.sessions[session_id].event_stream.execution["admission_id"]
        turn_boundary._handed_off.add(admission_id)
        self.sessions[session_id].event_stream.execution = {}
        self.adopted.pop(session_id, None)


class _Runner:
    """Just what request_restart and the boundary wait touch."""
    def __init__(self, authority, cap=30.0):
        self.config = GatewayConfig(restart_turn_handoff=True, restart_turn_handoff_boundary=True,
                                    restart_turn_handoff_wait_seconds=cap)
        self.session_authority, self.session_authorities = authority, None
        self._restart_task_started = self._restart_requested = self._draining = False
        self._running = True
        self.session_runtime_descriptor = {"state": "ready"}
        self.marked_api_runs = 0
        self.stopped = asyncio.Event()

    def _mark_api_runs_shutdown_requested(self):
        self.marked_api_runs += 1

    async def _await_active_work_before_drain_restart(self):
        await turn_boundary.hand_off_at_boundaries(self, turn_handoff.wait_seconds(self))

    async def stop(self, **kwargs):
        self.stopped.set()


async def _until(predicate, timeout=5.0):
    loop = asyncio.get_running_loop()
    end = loop.time() + timeout
    while not predicate():
        assert loop.time() < end, "timed out"
        await asyncio.sleep(0.01)


@pytest.mark.asyncio
async def test_wedged_restart_wait_logs_waiters_then_stops(monkeypatch, caplog):
    from gateway import run_shutdown
    runner = _Runner(_Authority())
    runner.config.restart_turn_handoff_per_turn = True
    monkeypatch.setattr(run_shutdown, 'PROFILE_RELEASE_TIMEOUT_S', 0.05, raising=False)

    async def wedged_record():
        await asyncio.Event().wait()

    runner._await_active_work_before_drain_restart = wedged_record
    assert GatewayShutdownMixin.request_drain_restart(runner)
    try:
        await asyncio.wait_for(runner.stopped.wait(), 1)
        assert 'wedged_record' in caplog.text
        assert 'restart deadline' in caplog.text
    finally:
        runner._restart_task.cancel()
        await asyncio.gather(runner._restart_task, return_exceptions=True)


@pytest.mark.asyncio
async def test_new_turns_start_on_the_old_owner_until_running_turns_reach_their_boundary():
    authority = _Authority()
    old = authority.start("busy", "a-old", 1)  # a turn in a long foreground command
    runner = _Runner(authority)
    assert GatewayShutdownMixin.request_drain_restart(runner) is True
    await _until(lambda: getattr(old, "_handoff_boundary", False))

    # The restart began; a message to an idle chat is admitted and claimed here, with no wait.
    assert runner._draining is False and not restart_wait_open(runner)
    assert runner.session_runtime_descriptor.get("drain_reason") is None and runner.marked_api_runs == 0
    new = authority.start("idle", "a-new", 7)
    await asyncio.sleep(0.2)
    assert getattr(new, "_handoff_boundary", False) is False  # it runs normally while admission is open
    assert runner._draining is False

    # The running turn reaches its boundary: admission closes, the new turn is asked at its next boundary.
    authority.hand_off("busy")
    await _until(lambda: getattr(new, "_handoff_boundary", False))
    assert runner._draining is True and restart_wait_open(runner)
    assert runner.session_runtime_descriptor["drain_reason"] == RESTART_WAIT_REASON and runner.marked_api_runs == 1
    authority.hand_off("idle")
    await asyncio.wait_for(runner.stopped.wait(), 5.0)


@pytest.mark.asyncio
async def test_without_the_boundary_key_a_restart_still_refuses_new_turns_at_once():
    runner = _Runner(_Authority())
    runner.config = GatewayConfig(restart_turn_handoff=True)
    assert GatewayShutdownMixin.request_drain_restart(runner) is True
    assert runner._draining is True and restart_wait_open(runner) and runner.marked_api_runs == 1
    await asyncio.wait_for(runner.stopped.wait(), 5.0)


@pytest.mark.asyncio
async def test_with_nothing_running_admission_closes_before_the_stop():
    runner = _Runner(_Authority())
    assert GatewayShutdownMixin.request_drain_restart(runner) is True
    await asyncio.wait_for(runner.stopped.wait(), 5.0)
    assert runner._draining is True and runner.marked_api_runs == 1


@pytest.mark.asyncio
async def test_a_turn_handed_off_here_is_not_claimed_again_here(owner):
    from gateway.session_authority import LiveSession
    from gateway.session_contract import SessionRef
    from gateway.session import SessionSource
    from tests.fixtures.legacy_seed import (admit_session_input, claim_session_input, create_session,
                                            get_session_admission, hand_off_session_input)
    create_session(owner.persistence, "s1", "telegram")
    admit_session_input(owner.persistence, epoch=owner.epoch, principal_id="p", session_id="s1", request_id="r1",
                        payload={"text": "do the thing"})
    claimed = claim_session_input(owner.persistence, epoch=owner.epoch, session_id="s1")
    hand_off_session_input(owner.persistence, epoch=owner.epoch, admission_id=claimed["admission_id"],
                           generation=claimed["generation"], record={"prompts": []})
    turn_boundary._handed_off.add(claimed["admission_id"])
    live = LiveSession(SessionSource(platform=Platform.TELEGRAM, chat_id="c1"), "route-1")
    owner.sessions["s1"] = live
    assert owner.runner._draining is False  # admission is open (the boundary wait)
    with pytest.raises(AuthorityRefusal) as refused:
        await owner._claim_next(SessionRef(owner.profile_id, "s1"), live)
    assert refused.value.reason == "runtime_draining"
    assert get_session_admission(owner.persistence, admission_id=claimed["admission_id"])["status"] == "queued"
