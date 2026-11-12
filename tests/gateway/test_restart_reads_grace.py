"""gateway.restart_reads_grace_seconds: a long poll in a worker thread no longer holds a restart stop."""
import asyncio
import threading
import time
from types import SimpleNamespace
from unittest.mock import AsyncMock

import anyio
import pytest

from gateway.config import GatewayConfig
from gateway.drain_control import HANDOVER_READS
from gateway.run_api import end_gateway_api_reads
from gateway.run_shutdown import GatewayShutdownMixin


def test_off_by_default():
    assert GatewayConfig().restart_reads_grace_seconds == 0.0
    assert GatewayConfig.from_dict({"restart_reads_grace_seconds": 0.5}).restart_reads_grace_seconds == 0.5


def _long_poll(release: threading.Event):
    """A sync FastAPI endpoint under Starlette's middleware task group (the device bus's long poll): a
    cancel waits for its worker thread to return."""
    async def request():
        async with anyio.create_task_group() as group:
            group.start_soon(anyio.to_thread.run_sync, release.wait, 3.0)
    return asyncio.ensure_future(request())


def _handle(task):
    return SimpleNamespace(api=SimpleNamespace(inflight={task}, sealed=True), app=SimpleNamespace(close=AsyncMock()))


def _runner():
    return SimpleNamespace(_listener_handover=HANDOVER_READS, config=SimpleNamespace())


@pytest.mark.asyncio
async def test_without_an_unwind_bound_the_stop_waits_for_the_thread():
    release = threading.Event()
    task = _long_poll(release)
    await asyncio.sleep(0.05)
    threading.Timer(0.6, release.set).start()
    started = time.monotonic()
    await end_gateway_api_reads(_runner(), _handle(task), 0.05)
    assert time.monotonic() - started >= 0.5  # upstream: until the worker thread returned


@pytest.mark.asyncio
async def test_with_an_unwind_bound_the_stop_leaves_the_thread_behind():
    release = threading.Event()
    task = _long_poll(release)
    await asyncio.sleep(0.05)
    handle = _handle(task)
    started = time.monotonic()
    try:
        await end_gateway_api_reads(_runner(), handle, 0.05, unwind_timeout=0.1)
        assert time.monotonic() - started < 0.5
        handle.app.close.assert_awaited_once()
    finally:
        release.set()
        await asyncio.gather(task, return_exceptions=True)


@pytest.mark.asyncio
@pytest.mark.parametrize("grace, budget, unwind", [(0.0, 5.0, None), (0.5, 0.5, 0.5), (9.0, 5.0, 9.0)])
async def test_the_stop_passes_the_key_on(monkeypatch, grace, budget, unwind):
    seen = []

    async def end_reads(runner, handle, timeout, **kwargs):
        seen.append((timeout, kwargs.get("unwind_timeout")))

    monkeypatch.setattr("gateway.run_api.end_gateway_api_reads", end_reads)
    monkeypatch.setattr("gateway.run_shutdown._effective_watchdog_leash", lambda runner: 600.0)
    runner = SimpleNamespace(_listener_handover=HANDOVER_READS, session_api=object(),
                             config=SimpleNamespace(restart_reads_grace_seconds=grace))
    ctx = GatewayShutdownMixin._StopContext(deferred_count=lambda: 0)
    ctx.started_at = time.monotonic()
    await GatewayShutdownMixin._stop_end_listener_reads(runner, ctx)
    assert seen == [(budget, unwind)]
