import threading
import time
from concurrent.futures import ThreadPoolExecutor
from contextlib import contextmanager
from types import SimpleNamespace

import pytest

from agent import chat_completion_helpers as h
from agent import interrupt_control, turn_boundary_handoff as boundary
from agent.chat_completion_nonstream import _NonStreamRequest
from agent.interrupt_control import InterruptControlMixin


class _Lane(InterruptControlMixin):
    api_mode = "chat_completions"
    base_url = "https://provider.invalid"
    provider = "openai"
    _interrupt_requested = False
    _execution_thread_id = None
    quiet_mode = True

    def __init__(self):
        self._active_children = []
        self._active_children_lock = threading.Lock()
        self.interrupt_checks = 0

    def __getattribute__(self, name):
        if name == "_interrupt_requested":
            self.interrupt_checks += 1
        return super().__getattribute__(name)

    def _compute_non_stream_stale_timeout(self, api_kwargs):
        return 120.0

    def _touch_activity(self, *_):
        pass


def test_eighteen_nonstream_lanes_park_without_polling(monkeypatch):
    lanes = [_Lane() for _ in range(18)]
    ready = threading.Barrier(len(lanes) + 1)
    release = threading.Event()
    response = object()

    def dispatch(*args, **kwargs):
        ready.wait(5)
        assert release.wait(10)
        return response

    monkeypatch.setattr(h, "_dispatch_nonstreaming_api_request", dispatch)
    with ThreadPoolExecutor(len(lanes)) as pool:
        tasks = [pool.submit(_NonStreamRequest(lane, {}).run) for lane in lanes]
        try:
            ready.wait(5)
            cpu_start, start = time.process_time(), time.monotonic()
            assert not release.wait(3)
            wall, cpu = time.monotonic() - start, time.process_time() - cpu_start
            checks = sum(lane.interrupt_checks for lane in lanes)
            print(f"18 quiet nonstream lanes: {wall:.3f}s, {cpu / wall * 1000:.2f}m, {checks} interrupt checks")
            assert not any(task.done() for task in tasks)
            assert checks <= len(lanes)
        finally:
            release.set()
        assert all(task.result(2) is response for task in tasks)
    assert not any(lane._interrupt_waiters for lane in lanes)


@pytest.fixture
def provider_request(monkeypatch):
    lane = _Lane()
    request = _NonStreamRequest(lane, {})
    parked, entered, release, cleaning, settle = (threading.Event() for _ in range(5))
    client, response = object(), object()
    aborted = []
    register = interrupt_control.interrupt_wakeup
    carrying_child = boundary.carrying_child
    controller, carry_checked = threading.get_ident(), threading.Event()

    def observe_carry(agent):
        carrying = carrying_child(agent)
        if carrying and threading.get_ident() != controller:
            carry_checked.set()
        return carrying

    @contextmanager
    def capture_park(owner):
        with register(owner) as wake:
            actual_wait = wake.wait

            def wait(timeout):
                parked.set()
                return actual_wait(timeout)

            wake.wait = wait
            yield wake

    def dispatch(agent, api_kwargs, *, make_client):
        assert make_client("test") is client
        entered.set()
        assert release.wait(5)
        if aborted:
            raise ConnectionError("request client was aborted")
        return response

    def abort(actual, *, reason):
        assert actual is client
        aborted.append(reason)
        release.set()

    def close(actual, *, reason):
        assert actual is client
        cleaning.set()
        assert settle.wait(5)

    monkeypatch.setattr(interrupt_control, "interrupt_wakeup", capture_park)
    monkeypatch.setattr(h, "_dispatch_nonstreaming_api_request", dispatch)
    monkeypatch.setattr(boundary, "carrying_child", observe_carry)
    lane._create_request_openai_client = lambda **_: client
    lane._abort_request_openai_client = abort
    lane._close_request_openai_client = close
    with ThreadPoolExecutor(1) as pool:
        task = pool.submit(request.run)
        try:
            assert entered.wait(3)
            assert parked.wait(3)
            yield SimpleNamespace(lane=lane, task=task, release=release, cleaning=cleaning, settle=settle,
                                  aborted=aborted, response=response, carry_checked=carry_checked)
        finally:
            release.set()
            settle.set()
    assert not lane._interrupt_waiters


@pytest.mark.parametrize("control", ["soft-stop", "hard-stop", "request-first", "mark-first"])
def test_parked_nonstream_wakes_for_interrupt_or_carry(provider_request, control):
    provider = provider_request
    lane = provider.lane
    provider.settle.set()
    if control in ("soft-stop", "hard-stop"):
        if control == "soft-stop":
            lane.interrupt()
        else:
            lane.hard_interrupt()
        reason, message = "interrupt_abort", "Agent interrupted during API call"
    else:
        if control == "request-first":
            boundary.request(lane, tool_round=False)
            boundary.mark_restarting_child(lane)
        else:
            boundary.mark_restarting_child(lane)
            boundary.request(lane, tool_round=False)
        reason, message = "restart_handoff", "Model call handed off for restart"
    with pytest.raises(InterruptedError, match=message):
        provider.task.result(2)
    assert provider.aborted == [reason]


def test_nonstream_carry_keeps_response_published_before_worker_cleanup(provider_request):
    provider = provider_request
    provider.release.set()
    assert provider.cleaning.wait(2)
    boundary.request(provider.lane, tool_round=False)
    boundary.mark_restarting_child(provider.lane)
    assert provider.carry_checked.wait(2)
    provider.settle.set()
    assert provider.task.result(2) is provider.response
    assert not provider.aborted
