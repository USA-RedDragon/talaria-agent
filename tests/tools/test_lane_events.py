from concurrent.futures import ThreadPoolExecutor
from contextvars import ContextVar
import os
import subprocess
import sys
import threading
from textwrap import dedent
from types import SimpleNamespace

import pytest

from agent import chat_completion_helpers, lane_events
from agent.periodic_scheduler import ScheduledHandle
from agent.turn_facade_lease import DurableTurnLease
from agent.turn_liveness import TurnLivenessWatchdog
from tools import delegate_tool_child_run as delegate


@pytest.fixture
def lane_events_default(monkeypatch):
    monkeypatch.setattr(lane_events, "_default", None)
    yield
    if lane_events._default is not None:
        lane_events._default.close()


@pytest.mark.parametrize("value", [None, "off", "true"])
def test_delegate_heartbeat_default_uses_legacy_timer(
    monkeypatch, lane_events_default, value
):
    if value is None:
        monkeypatch.delenv("TALARIA_LANE_EVENTS", raising=False)
    else:
        monkeypatch.setenv("TALARIA_LANE_EVENTS", value)
    beat = delegate._Heartbeat(SimpleNamespace(), None, 0)
    try:
        beat.start()
        assert isinstance(beat.handle, ScheduledHandle)
        assert lane_events._default is None
    finally:
        beat.stop()


def test_delegate_heartbeat_uses_bounded_reused_workers_when_enabled(
    monkeypatch, lane_events_default
):
    monkeypatch.setenv("TALARIA_LANE_EVENTS", "on")
    monkeypatch.setattr(delegate, "_HEARTBEAT_INTERVAL", 0.02)
    lane_scope = ContextVar("heartbeat_lane")
    outcomes = {}
    lock = threading.Lock()
    done = threading.Event()
    parent = SimpleNamespace(_touch_activity=lambda _: None)
    beats = []

    def checkpoint(lane):
        with lock:
            outcomes[lane] = (lane_scope.get(), threading.current_thread())
            if len(outcomes) == 40:
                done.set()

    try:
        for lane in range(40):
            child = SimpleNamespace(get_activity_summary=lambda: {"api_call_count": 1})
            beat = delegate._Heartbeat(child, parent, lane)
            beat.checkpoint = lambda lane=lane: checkpoint(lane)
            token = lane_scope.set(lane)
            try:
                beat.start()
                beats.append(beat)
            finally:
                lane_scope.reset(token)
        assert done.wait(5)
    finally:
        for beat in beats:
            beat.stop()

    assert {lane: scope for lane, (scope, _) in outcomes.items()} == {
        lane: lane for lane in range(40)
    }
    assert 1 <= len({worker for _, worker in outcomes.values()}) <= 4


def test_turn_lease_and_watchdog_use_separate_reserved_workers_when_enabled(
    monkeypatch, lane_events_default
):
    monkeypatch.setenv("TALARIA_LANE_EVENTS", "on")
    release_renewals = threading.Event()
    enough_renewals = threading.Event()
    all_renewals = threading.Event()
    sampled_all = threading.Event()
    renewals, samples, leases = {}, {}, []
    lock = threading.Lock()

    def renew(session_id, holder, *, ttl_seconds, patience_s):
        with lock:
            renewals.setdefault(
                session_id,
                (holder, ttl_seconds, patience_s, threading.current_thread()),
            )
            if len(renewals) >= 8:
                enough_renewals.set()
            if len(renewals) == 40:
                all_renewals.set()
        assert release_renewals.wait(10)
        return True

    def sample(lane, read):
        result = read()
        with lock:
            samples.setdefault(lane, (result, threading.current_thread()))
            if len(samples) == 40:
                sampled_all.set()
        return result

    try:
        for lane in range(40):
            session_id, holder = f"lane-{lane}", f"holder-{lane}"
            agent = SimpleNamespace(
                session_id=session_id,
                _touch_activity=lambda _: None,
                _session_turn_lease_refresh_interval=0.02,
            )
            lease = DurableTurnLease(
                agent,
                SimpleNamespace(refresh_session_turn_lease=renew),
                session_id,
                holder,
            )
            lease.watchdog = watchdog = TurnLivenessWatchdog(
                agent,
                session_id=session_id,
                timeout_s=600,
                poll_s=0.03,
                stop_event=lease.stop,
                activity_lock=threading.Lock(),
                is_turn_active=lease.is_turn_active,
                commit_abort=lambda *_: False,
                deactivate_turn=lease.stop_refresher,
            )
            read = watchdog._sample
            watchdog._sample = lambda lane=lane, read=read: sample(lane, read)
            leases.append(lease)
            lease.start()
        assert enough_renewals.wait(5)
        assert sampled_all.wait(5)
        with lock:
            assert len(renewals) == 8
        release_renewals.set()
        assert all_renewals.wait(5)
    finally:
        for lease in leases:
            lease.stop_refresher()
        release_renewals.set()
        for lease in leases:
            lease.join_threads()

    lease_workers = {worker for _, _, _, worker in renewals.values()}
    liveness_workers = {worker for _, worker in samples.values()}
    assert all(
        holder == session_id.replace("lane-", "holder-")
        and ttl == 300
        and 0 < patience <= 20
        for session_id, (holder, ttl, patience, _) in renewals.items()
    )
    assert all(
        result is not None and result.idle_seconds == 0
        for result, _ in samples.values()
    )
    assert len(lease_workers) == 8
    assert 1 <= len(liveness_workers) <= 4
    assert not lease_workers & liveness_workers


@pytest.mark.skipif(not hasattr(os, "fork"), reason="requires fork")
def test_fork_discards_parent_timers_and_fds_but_keeps_parent_running(monkeypatch):
    monkeypatch.setenv("TALARIA_LANE_EVENTS", "on")
    program = dedent("""
        import os
        import signal
        import threading
        import traceback

        from agent import lane_events

        inherited = lane_events.schedule(lambda: None, 3600)
        parent = lane_events._default
        with parent._lock:
            pid = os.fork()
            if pid == 0:
                signal.alarm(4)
                try:
                    assert parent._reader.fileno() == parent._writer.fileno() == -1
                    inherited.cancel(wait=1)
                    called = threading.Event()
                    fresh = lane_events.schedule(lambda: (called.set(), False)[1], 0)
                    assert lane_events._default is not parent
                    assert called.wait(2)
                    fresh.cancel(wait=1)
                except BaseException:
                    traceback.print_exc()
                    os._exit(1)
                os._exit(0)
        assert os.waitstatus_to_exitcode(os.waitpid(pid, 0)[1]) == 0
        assert not inherited.cancelled
        called = threading.Event()
        fresh = lane_events.schedule(lambda: (called.set(), False)[1], 0)
        assert lane_events._default is parent and called.wait(2)
        fresh.cancel(wait=1)
        inherited.cancel()
        parent.close()
    """)
    result = subprocess.run(
        [sys.executable, "-B", "-c", program],
        capture_output=True,
        text=True,
        timeout=8,
        check=False,
    )
    assert result.returncode == 0, result.stderr


def test_distant_deadline_does_not_stop_reactor_or_lose_cancellation(monkeypatch):
    scheduler = lane_events.LaneEvents()
    ready_to_select = threading.Event()
    selecting_without_deadline = threading.Event()
    begin_select = threading.Event()
    called = threading.Event()
    distant_called = threading.Event()
    select = scheduler._selector.select

    def observe_select(timeout):
        if timeout is not None and timeout > 3600:
            ready_to_select.set()
            assert begin_select.wait(3)
        elif timeout is None and ready_to_select.is_set():
            selecting_without_deadline.set()
        return select(timeout)

    monkeypatch.setattr(scheduler._selector, "select", observe_select)
    try:
        distant = scheduler.schedule(distant_called.set, 365 * 86400)
        assert ready_to_select.wait(3)
        distant.cancel()
        begin_select.set()
        assert selecting_without_deadline.wait(3)
        scheduler.schedule(lambda: (called.set(), False)[1], 0)
        assert called.wait(3)
        assert not distant_called.is_set()
    finally:
        begin_select.set()
        scheduler.close()


def test_cancel_ready_lane_does_not_run_when_workers_free():
    scheduler = lane_events.LaneEvents()
    all_running = threading.Barrier(5)
    release_one = threading.Event()
    release_others = threading.Event()
    promoted = threading.Event()
    finished = threading.Event()
    unwanted = threading.Event()

    def hold(release):
        all_running.wait(3)
        assert release.wait(5)
        return False

    try:
        scheduler.schedule(lambda: hold(release_one), 0)
        for _ in range(3):
            scheduler.schedule(lambda: hold(release_others), 0)
        all_running.wait(3)
        ready = scheduler.schedule(lambda: (unwanted.set(), False)[1], 0)
        scheduler.schedule(lambda: (promoted.set(), False)[1], 0, kind="liveness")
        assert promoted.wait(2)
        ready.cancel(wait=1)
        scheduler.schedule(lambda: (finished.set(), False)[1], 0)
        release_one.set()
        assert finished.wait(2)
        assert ready.cancelled and not unwanted.is_set()
    finally:
        release_one.set()
        release_others.set()
        scheduler.close()


def test_cancel_wait_joins_only_the_inflight_callback():
    scheduler = lane_events.LaneEvents()
    entered = threading.Event()
    release = threading.Event()
    waiting = threading.Event()
    finished = threading.Event()

    class ObservedJoin(threading.Event):
        def wait(self, timeout=None):
            waiting.set()
            return super().wait(timeout)

    def hold():
        entered.set()
        assert release.wait(3)
        finished.set()

    cancelled = threading.Event()

    def cancel(handle):
        handle.cancel(wait=3)
        cancelled.set()

    thread = None
    try:
        handle = scheduler.schedule(hold, 0)
        assert entered.wait(2)
        with scheduler._lock:
            handle._join = ObservedJoin()
        thread = threading.Thread(target=cancel, args=(handle,), daemon=True)
        thread.start()
        assert waiting.wait(2)
        assert handle.cancelled and not cancelled.is_set()
        release.set()
        assert cancelled.wait(2) and finished.is_set()
    finally:
        release.set()
        if thread is not None:
            thread.join(timeout=4)
        scheduler.close()


def test_failed_worker_start_keeps_ready_work(monkeypatch):
    scheduler = lane_events.LaneEvents()
    attempted = threading.Event()
    ran = threading.Event()
    start = threading.Thread.start

    def fail_once(worker):
        if worker.name.startswith("talaria-lane-heartbeat-") and not attempted.is_set():
            attempted.set()
            raise RuntimeError("synthetic worker start failure")
        return start(worker)

    monkeypatch.setattr(threading.Thread, "start", fail_once)
    try:
        scheduler.schedule(lambda: (ran.set(), False)[1], 0)
        assert attempted.wait(2)
        assert ran.wait(2)
    finally:
        scheduler.close()


def test_direct_provider_activity_is_pooled_but_dispatch_stays_inline(
    monkeypatch, lane_events_default
):
    monkeypatch.setenv("TALARIA_LANE_EVENTS", "on")
    monkeypatch.setattr(
        chat_completion_helpers, "_DIRECT_API_ACTIVITY_HEARTBEAT_SECONDS", 0.02
    )
    release_calls = threading.Event()
    all_ticked = threading.Event()
    owners, ticks = {}, {}
    lock = threading.Lock()

    def dispatch(agent, request, *, make_client):
        assert threading.current_thread() is owners[agent.session_id]
        assert release_calls.wait(5)
        return request["model"]

    monkeypatch.setattr(
        chat_completion_helpers, "_dispatch_nonstreaming_api_request", dispatch
    )

    def touch(lane, text):
        assert text == "waiting for non-streaming API response"
        worker = threading.current_thread()
        if worker is not owners[lane]:
            with lock:
                ticks.setdefault(lane, worker)
                if len(ticks) == 40:
                    all_ticked.set()

    def call(lane):
        owners[lane] = threading.current_thread()
        agent = SimpleNamespace(
            session_id=lane,
            platform="subagent",
            api_mode="chat_completions",
            _touch_activity=lambda text: touch(lane, text),
        )
        return chat_completion_helpers.interruptible_api_call(agent, {"model": lane})

    with ThreadPoolExecutor(40) as turn_workers:
        try:
            results = [turn_workers.submit(call, str(lane)) for lane in range(40)]
            assert all_ticked.wait(4)
        finally:
            release_calls.set()
        assert [result.result(3) for result in results] == [
            str(lane) for lane in range(40)
        ]

    assert len(set(owners.values())) == 40
    assert 1 <= len(set(ticks.values())) <= 4


def test_failed_reactor_construction_releases_descriptor_pair(monkeypatch):
    sockets = []
    socketpair = lane_events.socket.socketpair

    def observe_pair():
        pair = socketpair()
        sockets.extend(pair)
        return pair

    def fail_selector():
        raise OSError("synthetic selector allocation failure")

    monkeypatch.setattr(lane_events.socket, "socketpair", observe_pair)
    monkeypatch.setattr(lane_events.selectors, "DefaultSelector", fail_selector)
    try:
        with pytest.raises(OSError, match="synthetic selector allocation failure"):
            lane_events.LaneEvents()
        assert [sock.fileno() for sock in sockets] == [-1, -1]
    finally:
        for sock in sockets:
            sock.close()
