"""The process watcher reads its child-notification policy off the event loop.

``should_surface_notification`` reads ``delegation.surface_child_process_notifications`` from config.yaml, which
stats the config files. The watcher called it on the loop for every watched process on every tick; with sixty
watched processes the stats stalled the loop for 1.6 s.
"""

import asyncio
import threading
from types import SimpleNamespace
from unittest.mock import AsyncMock

import pytest

from gateway.config import GatewayConfig, Platform
from gateway.run import GatewayRunner


class _Registry:
    def __init__(self, session, ticks):
        self.session = session
        self.ticks = ticks
        self.calls = 0

    def get(self, session_id):
        self.calls += 1
        if self.calls >= self.ticks:
            self.session.exited = True
        return self.session

    def is_completion_consumed(self, session_id):
        return True


async def _watch(monkeypatch, tmp_path, owner, surface):
    import gateway.run as gateway_run
    import tools.process_registry as pr_module

    (tmp_path / "config.yaml").write_text("display:\n  background_process_notifications: off\n", encoding="utf-8")
    monkeypatch.setattr(gateway_run, "_hermes_home", tmp_path)
    session = SimpleNamespace(output_buffer="", exited=False, exit_code=0, command="x", owner_task_id=owner, task_id="")
    registry = _Registry(session, 3)
    monkeypatch.setattr(pr_module, "process_registry", registry)
    loop_thread = threading.get_ident()
    reads = []

    def policy():
        reads.append(threading.get_ident() == loop_thread)
        return surface
    monkeypatch.setattr(pr_module.ProcessRegistry, "_surface_child_process_notifications", staticmethod(policy))
    runner = GatewayRunner(GatewayConfig())
    runner.adapters[Platform.TELEGRAM] = SimpleNamespace(send=AsyncMock(), handle_message=AsyncMock())
    watcher = {"session_id": "proc_w", "check_interval": 0, "platform": "telegram", "chat_id": "1"}
    await asyncio.wait_for(runner._run_process_watcher(watcher), 5)
    return registry, reads


@pytest.mark.asyncio
@pytest.mark.parametrize("surface", [True, False])
async def test_the_watcher_never_reads_config_on_the_loop(monkeypatch, tmp_path, surface):
    registry, reads = await _watch(monkeypatch, tmp_path, "sa-child", surface)
    assert registry.calls == 3
    assert reads and not any(reads), "the child-notification policy was read on the event loop"


@pytest.mark.asyncio
async def test_a_parent_process_needs_no_policy_read(monkeypatch, tmp_path):
    registry, reads = await _watch(monkeypatch, tmp_path, "parent-task", False)
    assert registry.calls == 3
    assert not any(reads)
