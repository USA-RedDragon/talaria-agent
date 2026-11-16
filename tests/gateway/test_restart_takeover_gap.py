"""The takeover gap of a restart: a standby takes the profile within a few tens of milliseconds of its release
(it used to poll every 200 ms), and an API run is still refused once a restart is requested while
gateway.restart_turn_handoff_boundary keeps canonical admission open (an API run is not handed off and would
hold the stop)."""
import asyncio
import time
from types import SimpleNamespace

import pytest

from gateway import run_bootstrap
from gateway.platforms.api_server_fire_startup import runner_is_draining
from gateway.runtime_ownership import ProfileOwnership, process_ownership


@pytest.fixture
def home(tmp_path, monkeypatch):
    home = tmp_path / "home"
    home.mkdir()
    monkeypatch.setenv("HERMES_HOME", str(home))
    monkeypatch.setattr("gateway.run.get_hermes_home", lambda: home)
    monkeypatch.setattr(run_bootstrap, "_prewarm_before_runtime_lock", lambda config=None: None)
    monkeypatch.setattr(run_bootstrap, "_host_lock_held_by_predecessor", lambda _home: False)
    yield home
    process_ownership.close()


def test_standby_polls_the_lock_often():
    assert run_bootstrap.RUNTIME_LOCK_POLL_S <= 0.025


@pytest.mark.platforms("linux")
@pytest.mark.asyncio
async def test_standby_takes_over_within_tens_of_milliseconds_of_the_release(home):
    worst = 0.0
    for attempt in range(6):
        owner = ProfileOwnership()
        owner.reserve([home])
        waiter = asyncio.create_task(run_bootstrap._start_gateway_wait_for_runtime_lock([], 30))
        await asyncio.sleep(0.25 + attempt * 0.033)  # the release lands at a different point of the poll each time
        assert not waiter.done()
        released = time.monotonic()
        owner.close()
        await asyncio.wait_for(waiter, 5)
        worst = max(worst, time.monotonic() - released)
        process_ownership.close()
    assert worst < 0.1, worst


@pytest.mark.parametrize("state, refused", [
    ({}, False),
    ({"_draining": True}, True),
    ({"_external_drain_active": True}, True),
    ({"_restart_requested": True}, True),  # boundary wait: canonical admission open, API runs refused
])
def test_api_runs_are_refused_from_the_restart_request(state, refused):
    runner = SimpleNamespace(**{"_draining": False, "_external_drain_active": False, "_restart_requested": False,
                                **state})
    assert runner_is_draining(runner) is refused
