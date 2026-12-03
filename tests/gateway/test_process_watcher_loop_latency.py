"""The process watcher runs on the gateway's event loop and must never block it.

``process_registry.get`` takes the registry lock and may read completed results from disk. A
watcher that called it on the loop froze the whole gateway (every hub call got a 502) while
another thread held that lock for a minute.
"""

import asyncio
import threading
import time
from types import SimpleNamespace
from unittest.mock import AsyncMock

import pytest

from gateway.config import GatewayConfig, Platform
from gateway.run import GatewayRunner

SLOW_S = 1.0
LOOP_BUDGET_S = 0.1


class _SlowRegistry:
    """``get`` blocks like a reader stuck behind a contended registry lock."""

    def __init__(self, session):
        self.session = session
        self.release = threading.Event()

    def get(self, session_id):
        self.release.wait(SLOW_S)
        return self.session

    def is_completion_consumed(self, session_id):
        return True


@pytest.mark.asyncio
async def test_watcher_keeps_the_loop_responsive_while_the_registry_is_slow(monkeypatch, tmp_path):
    import gateway.run as gateway_run
    import tools.process_registry as pr_module

    (tmp_path / "config.yaml").write_text("display:\n  background_process_notifications: off\n", encoding="utf-8")
    monkeypatch.setattr(gateway_run, "_hermes_home", tmp_path)
    registry = _SlowRegistry(SimpleNamespace(output_buffer="", exited=True, exit_code=0, command="x"))
    monkeypatch.setattr(pr_module, "process_registry", registry)
    runner = GatewayRunner(GatewayConfig())
    runner.adapters[Platform.TELEGRAM] = SimpleNamespace(send=AsyncMock(), handle_message=AsyncMock())

    watcher = {"session_id": "proc_slow", "check_interval": 0, "platform": "telegram", "chat_id": "1"}
    task = asyncio.create_task(runner._run_process_watcher(watcher))
    worst = 0.0
    try:
        deadline = time.monotonic() + SLOW_S
        while time.monotonic() < deadline and not task.done():
            t0 = time.monotonic()
            await asyncio.sleep(0.01)
            worst = max(worst, time.monotonic() - t0 - 0.01)
    finally:
        registry.release.set()
        await asyncio.wait_for(task, SLOW_S * 2)
    assert worst < LOOP_BUDGET_S, f"the event loop stalled {worst:.3f}s behind registry.get"
