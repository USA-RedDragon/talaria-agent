"""A quiet sandbox process nobody waits on is polled less often; anyone waiting still sees its exit promptly.

The poller ran one backend exec every ENV_POLL_INTERVAL_SECONDS for every background process on a
non-local backend, for the process's whole life, even a ``sleep 3600`` that prints nothing and
that nobody watches. After a few quiet ticks the gap now grows (up to ENV_POLL_MAX_INTERVAL_SECONDS)
and goes back to the base interval on output. It never grows for a process that sends a
completion notice, watches patterns or beats a heartbeat, and a waiter (``process_manage wait``,
a turn-end wait, any ``_completion_event.wait``) or a ``poll`` / ``log`` read wakes a backed-off
poller at once and holds it at the base interval while it waits.
"""

import threading
import time
from unittest.mock import patch

import pytest

import tools.process_registry as pr
from tools.process_registry import ProcessRegistry, ProcessSession

SLICE = pr.ENV_POLL_INTERVAL_SECONDS / 10
BASE_SLICES = 10
MAX_SLICES = round(pr.ENV_POLL_MAX_INTERVAL_SECONDS / SLICE) if hasattr(pr, "ENV_POLL_MAX_INTERVAL_SECONDS") else 10


@pytest.fixture()
def registry(monkeypatch):
    monkeypatch.setattr("hermes_cli.process_identity._update_supervised_pgids", lambda verb, pgids: None)
    return ProcessRegistry()


def _session(**kw):
    return ProcessSession(id="proc_backoff", command="sleep 3600", task_id="t1", started_at=time.time(), **kw)


def _drive(registry, session, replies, on_sleep=None):
    """Run the poller over *replies*; return the number of sleep slices before each exec."""
    gaps, count = [], [0]
    replies = iter(replies)

    class FakeEnv:
        def execute(self, command, **kwargs):
            gaps.append(count[0])
            count[0] = 0
            return {"output": next(replies)}

    def fake_wait(seconds):
        for _ in range(round(seconds / SLICE)):
            count[0] += 1
            if on_sleep is not None:
                on_sleep(len(gaps), count[0])
            if session._poll_kick.is_set():
                break

    with patch.object(session._poll_kick, 'wait', side_effect=fake_wait), \
            patch.object(registry, "_move_to_finished"):
        registry._env_poller_loop(session, FakeEnv(), "/tmp/bg.log", "/tmp/bg.pid", "/tmp/bg.exit")
    return gaps


def test_poller_parks_once_until_handoff(registry):
    session = _session()
    waits = []

    def stop(seconds):
        waits.append(seconds)
        session.handed_off = True

    with patch.object(session._poll_kick, 'wait', stop):
        registry._env_poller_loop(session, None, 'log', 'pid', 'exit')
    assert waits == [pr.ENV_POLL_INTERVAL_SECONDS]


def _quiet(n, size=5):
    return [f"{size} {size} run\n"] * n


def test_a_quiet_unwatched_process_backs_off_and_output_resets_it(registry):
    replies = ["5 0 run\nhello"] + _quiet(12) + ["9 5 run\nmore"] + _quiet(3, 9) + ["9 9 exit:0\n"]
    gaps = _drive(registry, _session(), replies)
    assert gaps[:4] == [BASE_SLICES] * 4  # the first quiet ticks keep the base interval
    assert max(gaps[:14]) > 2 * BASE_SLICES  # then the gap grows
    assert max(gaps) <= MAX_SLICES  # but never past the cap
    assert gaps[14:16] == [BASE_SLICES, BASE_SLICES]  # output put it back to the base interval


@pytest.mark.parametrize("kw", [{"notify_on_complete": True}, {"watch_patterns": ["ERR"]}, {"heartbeat_seconds": 60}])
def test_a_process_someone_is_told_about_never_backs_off(registry, kw):
    gaps = _drive(registry, _session(**kw), _quiet(15) + ["5 5 exit:0\n"])
    assert gaps == [BASE_SLICES] * 16


def test_a_waiter_wakes_a_backed_off_poller_and_holds_the_base_interval(registry):
    session = _session()
    waiter_started = {}

    def on_sleep(execs, slices):
        # Deep in a backed-off gap, a turn starts waiting on the process.
        if execs == 12 and slices == 3 and not waiter_started:
            waiter_started["at"] = execs
            threading.Thread(target=session._completion_event.wait, args=(30,), daemon=True).start()
            pause, deadline = threading.Event(), time.monotonic() + 10  # time.sleep is patched
            while not getattr(session._completion_event, "waiting", 0) and time.monotonic() < deadline:
                pause.wait(0.001)

    gaps = _drive(registry, session, _quiet(16) + ["5 5 exit:0\n"], on_sleep=on_sleep)
    assert gaps[11] > 2 * BASE_SLICES or max(gaps[:12]) > 2 * BASE_SLICES  # it had backed off
    assert gaps[12] <= 4  # the waiter's kick ran the next poll within a few slices, not the backed-off gap
    assert all(g <= BASE_SLICES for g in gaps[13:])  # base interval while the waiter waits
    session._completion_event.set()


def test_a_poll_read_kicks_a_backed_off_poller(registry):
    session = _session()
    with registry._lock:
        registry._running[session.id] = session

    def on_sleep(execs, slices):
        if execs == 12 and slices == 2:
            registry.poll(session.id)

    gaps = _drive(registry, session, _quiet(14) + ["5 5 exit:0\n"], on_sleep=on_sleep)
    assert gaps[12] <= 3
