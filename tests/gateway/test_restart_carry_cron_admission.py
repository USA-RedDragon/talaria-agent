"""gateway.restart_turn_handoff_per_turn with an agent cron run in flight (a scheduled fire or a manual
``cronjob(action='run')``): the run is a canonical admission of its own cron session, executed by
``session_cron.execute`` in a worker thread. Its agent is never adopted by the authority, so the restart read the
claim as "a turn is still starting", waited the 5 s for it, then fell back to the single handover: the old gateway
kept the profile through the 60 s boundary wait and the stop's 30 s cron drain, interrupted the run and its
result was discarded as stale ("Fire claim ownership lost"). Jacob's restart of 2026-12-13 19:49Z took 102 s to
hand over and lost a manual run of an agent job this way.

The run is carried like a no_agent cron run: the profile goes to the next gateway at once, and the run finishes
on the old gateway with its fire claim still its own."""
import asyncio
import json
import os
import threading
import time
from types import SimpleNamespace

import pytest

from gateway import session_cron, turn_boundary, turn_carry, turn_handoff
from gateway.config import Platform
from gateway.session import SessionSource
from gateway.session_authority import LiveSession
from tests.fixtures.legacy_seed import admit_session_input, claim_session_input, create_session
from tests.gateway.test_restart_turn_carry import _old_runner, _reserve_profile, _until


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


def _cron_admission(owner, job_id, request_id):
    """A cron fire the owner admitted and claimed: its own cron session, frozen policy and claimed row."""
    from persistence.authority.bindings import cron_request_id
    sid = "cron-session-" + job_id
    create_session(owner.persistence, sid, "local")
    full_request = cron_request_id(job_id, request_id)
    admit_session_input(owner.persistence, epoch=owner.epoch, principal_id="cron", session_id=sid,
                        request_id=full_request, payload={"text": ""})
    row = claim_session_input(owner.persistence, epoch=owner.epoch, session_id=sid)
    live = LiveSession(SessionSource(platform=Platform.LOCAL, chat_id=sid, user_id="cron"), "route-" + sid)
    live.event_stream.execution = {"authority_epoch": owner.epoch, "execution_generation": row["generation"],
                                   "admission_id": row["admission_id"]}
    owner.sessions[sid] = live
    owner.executing[sid] = row["generation"]
    policy = SimpleNamespace(request_json=json.dumps({"cron_job": {"id": job_id, "name": job_id},
                                                      "extra_prompt": None, "request_id": full_request}))
    return sid, row, policy


def _blocking_run_job(monkeypatch):
    """``cron.scheduler.run_job`` as an agent run that goes on until ``release`` is set."""
    started, release, ran = threading.Event(), threading.Event(), []
    import cron.scheduler as scheduler

    def run_job(job, *, execution_id=None, extra_prompt=None, cancel_event=None):
        ran.append(execution_id)
        started.set()
        while not release.wait(0.02):
            if cancel_event is not None and cancel_event.is_set():
                return False, "", "", "cancelled"
        return True, "# output", "probe ok", None
    monkeypatch.setattr(scheduler, "run_job", run_job)
    return started, release, ran


def _cron_runner(owner, runs):
    runner = _old_runner(owner)
    runner._active_cron_job_count = lambda: runs[0]
    runner._restart_safe_cron_count = lambda: 0
    return runner


@pytest.mark.asyncio
@pytest.mark.parametrize("request_id", ["scheduledfire1", "manualrun1"], ids=["scheduled", "manual"])
async def test_an_agent_cron_run_in_its_cron_session_is_carried_not_a_starting_turn(owner, tmp_path, monkeypatch,
                                                                                     request_id):
    _reserve_profile(tmp_path)
    started, release, ran = _blocking_run_job(monkeypatch)
    sid, row, policy = _cron_admission(owner, "job1", request_id)
    from gateway.session_contract import SessionRef
    execution = asyncio.ensure_future(session_cron.execute(owner, SessionRef(owner.profile_id, sid), row, policy))
    runner = None
    try:
        assert await asyncio.wait_for(asyncio.to_thread(started.wait, 5.0), 6.0), execution
        runs = [1]  # the firing scheduler thread counts it as an in-flight cron job
        runner = _cron_runner(owner, runs)
        begun = time.monotonic()
        carry = asyncio.ensure_future(turn_carry.carry_restart(runner))
        await asyncio.wait_for(_until(lambda: turn_carry.released() or carry.done(), timeout=8.0), 9.0)
        assert not carry.done(), "the restart fell back to the single handover for the agent cron run"
        assert turn_carry.released()
        assert time.monotonic() - begun < 1.0, "the release waited on the cron run as on a starting turn"
        # The run is still going on the carrier, not cancelled; the carry waits for it.
        await asyncio.sleep(0.3)
        assert not execution.done() and not carry.done()
        release.set()
        assert await asyncio.wait_for(execution, 5.0) == "probe ok"
        runs[0] = 0
        assert await asyncio.wait_for(carry, 5.0) is True
        assert ran == [request_id]  # ran once, on the carrier
    finally:
        release.set()  # never leave the worker thread blocking the loop's shutdown
        fd = getattr(getattr(runner, "_turn_carry", None), "lock_fd", None)
        if fd is not None:
            os.close(fd)
