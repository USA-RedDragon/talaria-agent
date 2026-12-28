import asyncio
import time
from threading import Thread, get_ident
from types import SimpleNamespace

import pytest

from agent.phase_cpu import snapshot


def _count(totals, label):
    return totals.get(label, {}).get("count", 0)


def test_leftovers_refresh_and_disk_footprint_are_charged_on_their_workers(monkeypatch):
    from tools import created_paths, disk_footprint

    agent = object()
    key = "synthetic-phase-background"
    run = object()
    threads = []
    called = []
    start = Thread.start

    def track_start(thread):
        threads.append(thread)
        start(thread)

    monkeypatch.setattr(Thread, "start", track_start)
    monkeypatch.setattr(created_paths, "chat_key", lambda _: key)
    monkeypatch.setattr(created_paths, "agent_run", lambda _: run)
    monkeypatch.setattr(created_paths, "refresh_now", lambda owner: called.append((owner, get_ident())))
    monkeypatch.setattr(disk_footprint, "refresh", lambda owner, _, **kw: called.append((owner, get_ident())))
    monkeypatch.setattr(created_paths, "_REFRESHING", {})
    before = snapshot()
    created_paths.refresh_soon(agent)
    disk_footprint._kick(agent, time.monotonic())
    for thread in threads:
        thread.join(timeout=5)
        assert not thread.is_alive()
    assert len(threads) == len(called) == 2
    assert all(owner is agent and ident != get_ident() for owner, ident in called)
    after = snapshot()
    assert _count(after, "gateway.background.leftovers_refresh") - _count(before, "gateway.background.leftovers_refresh") == 1
    assert _count(after, "gateway.background.disk_footprint") - _count(before, "gateway.background.disk_footprint") == 1


def test_change_watcher_phase_covers_the_signature_scan(monkeypatch):
    from tui_gateway import server

    change = iter((0, 1))
    broadcasts = []
    monkeypatch.setattr(server, "_CHANGE_WATCHES", {"cron.changed": (1.0, lambda: next(change), dict)})
    for name in ("_change_sigs", "_change_checked_at", "_change_broadcast_at"):
        monkeypatch.setattr(server, name, {})
    monkeypatch.setattr(server, "_broadcast_global_event", lambda event, payload: broadcasts.append((event, payload)))
    before = snapshot()
    server._broadcast_watched_changes(now=1.0)
    server._broadcast_watched_changes(now=2.0)
    assert broadcasts == [("cron.changed", {})]
    label = "gateway.background.change_watcher"
    assert _count(snapshot(), label) - _count(before, label) == 2


@pytest.mark.asyncio
async def test_dashboard_cron_listing_measures_the_worker(monkeypatch):
    from hermes_cli.web_routers import cron

    loop_thread = get_ident()

    def list_jobs(profile, operation, include_disabled):
        assert (profile, operation, include_disabled) == ("default", "list_jobs", True)
        return [{"id": "synthetic", "worker": get_ident()}]

    monkeypatch.setattr(cron, "_call_cron_for_profile", list_jobs)
    before = snapshot()
    jobs = await asyncio.wait_for(cron.list_cron_jobs("default"), 10)
    assert len(jobs) == 1 and jobs[0]["id"] == "synthetic"
    assert jobs[0]["worker"] != loop_thread
    label = "gateway.cron.list"
    assert _count(snapshot(), label) - _count(before, label) == 1


def test_turn_publication_counts_lifecycle_frames_not_token_deltas():
    from gateway.session_events import SessionEvents

    stream = SessionEvents()
    observed = []
    stream.observers.add(lambda frame: observed.append(frame["params"]["type"]))
    before = snapshot()
    for event_type in ("message.delta", "reasoning.delta", "tool.complete", "message.complete"):
        assert stream.publish("synthetic", {"text": "content"}, event_type=event_type)
    assert observed == ["message.delta", "reasoning.delta", "tool.complete", "message.complete"]
    label = "turn.post.hub_publish"
    assert _count(snapshot(), label) - _count(before, label) == 2
    assert _count(snapshot(), "gateway.events.fanout") - _count(before, "gateway.events.fanout") == 2


def test_deadline_workers_charge_the_job_before_notifying_the_caller():
    from agent.deadline import run_bounded_sync, start_pooled

    caller = get_ident()
    before = snapshot()
    for name in ("terminal.wait:private-value", "private-value", "terminal.pre-exec-guard"):
        assert run_bounded_sync(get_ident, 10, label=name).value != caller
    call = start_pooled(get_ident, "terminal-drain")
    call.join(10)
    assert not call.is_alive()
    after = snapshot()
    for label in ("tool.terminal.wait", "tool.terminal.drain", "tool.terminal.guard", "gateway.deadline.worker"):
        assert _count(after, label) - _count(before, label) == 1
    assert 'private-value' not in repr(after)


def test_sampler_and_process_poller_account_for_each_pass():
    from gateway.cpu_sampler import CpuSampler
    from tools.process_registry import ProcessRegistry
    from contextvars import copy_context

    before = snapshot()
    CpuSampler().sample()
    registry = ProcessRegistry()
    member = SimpleNamespace(ctx=copy_context())
    registry._read_env_group = lambda env, due: []
    assert registry._poll_env_members(SimpleNamespace(env=None), [member]) == []
    after = snapshot()
    for label in ('gateway.background.cpu_sampler', 'gateway.process.poll'):
        assert _count(after, label) > _count(before, label)


def test_gateway_turn_worker_charges_setup_and_completion():
    from gateway.turn_executor import _UnboundedThreadExecutor

    before = snapshot()
    with _UnboundedThreadExecutor() as workers:
        assert workers.submit(get_ident).result(timeout=10) != get_ident()
    label = 'gateway.turn.worker'
    assert _count(snapshot(), label) - _count(before, label) == 1


def test_provider_watchdog_and_request_worker_have_separate_clocks(monkeypatch):
    from agent import chat_completion_helpers as helpers
    from agent.chat_completion_nonstream import _NonStreamRequest

    agent = SimpleNamespace(
        api_mode="chat_completions", provider="moa", platform="desktop",
        _consecutive_stale_streams=0, _interrupt_requested=False,
        _compute_non_stream_stale_timeout=lambda kwargs: 10,
        _touch_activity=lambda message: None,
    )
    monkeypatch.setattr(helpers, '_dispatch_nonstreaming_api_request', lambda *args, **kwargs: get_ident())
    before = snapshot()
    assert _NonStreamRequest(agent, {'model': 'local'}).run() != get_ident()
    after = snapshot()
    for label in ('model.request.worker', 'model.request.watchdog'):
        assert _count(after, label) - _count(before, label) == 1


@pytest.mark.asyncio
async def test_runtime_records_live_socket_steps_and_cancel_without_recording_paths():
    from gateway.run_api import GatewayRuntimeAPI

    started = asyncio.Event()

    async def blocked(scope, receive, send):
        started.set()
        await asyncio.Future()

    runtime = GatewayRuntimeAPI(blocked, SimpleNamespace(), None)
    runtime._call = blocked
    label = 'gateway.asgi.websocket'
    before = _count(snapshot(), label)
    task = asyncio.create_task(runtime({'type': 'websocket', 'path': '/private-path'}, None, None))
    try:
        await asyncio.wait_for(started.wait(), 5)
        assert _count(snapshot(), label) == before + 1
    finally:
        task.cancel()
        with pytest.raises(asyncio.CancelledError):
            await task
    assert _count(snapshot(), label) == before + 2
    assert 'private-path' not in repr(snapshot())
    assert not runtime.inflight


@pytest.mark.asyncio
async def test_pre_command_and_status_background_jobs(tmp_path):
    from gateway.session_commands import _on_own_thread
    from gateway.status import _get_runtime_status_writer

    threads = []
    writer = _get_runtime_status_writer()
    before = snapshot()
    await _on_own_thread(lambda: threads.append(get_ident()))
    path = tmp_path / 'status.json'
    writer.submit(path, {'status': 'ready'})
    assert writer.flush(5) and path.is_file()
    assert len(threads) == 1 and threads[0] != get_ident()
    after = snapshot()
    for label in ('gateway.background.pre_command', 'gateway.background.status'):
        assert _count(after, label) > _count(before, label)


def test_background_delegation_worker_and_child_account_separately(monkeypatch):
    from concurrent.futures import ThreadPoolExecutor
    from tools import async_delegation as ad, delegate_tool_dispatch as dispatch

    seen = []
    monkeypatch.setattr(ad, '_finalize', lambda key, result, status: seen.append(status))

    def fail_child(*args):
        raise RuntimeError("child failed")

    def run():
        batch = SimpleNamespace(children=[(0, {}, None)], run_child=fail_child)
        with pytest.raises(RuntimeError, match="child failed"):
            dispatch._execute_and_aggregate(batch)
        return {}

    before = snapshot()
    with ThreadPoolExecutor(max_workers=1) as pool:
        ad._submit_worker(pool, 'fixture', run, lambda _: 'ok', lambda *args: {}, '', time.time())
    assert seen == ['ok']
    after = snapshot()
    for label in ('gateway.delegation.worker', 'gateway.delegation.aggregate'):
        assert _count(after, label) > _count(before, label)
