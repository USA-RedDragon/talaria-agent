"""gateway.restart_memory_shutdown_after_release_seconds: idle agents' memory providers shut down outside a
restart stop, after their writes were flushed, and the process waits for them after the release."""
import asyncio
import threading
import time
from types import SimpleNamespace
from unittest.mock import AsyncMock

import pytest

from agent.memory_manager import MemoryManager
from gateway.config import GatewayConfig, load_gateway_config
from gateway.run_shutdown import GatewayShutdownMixin


def test_off_by_default():
    assert GatewayConfig().restart_memory_shutdown_after_release_seconds == 0.0
    assert GatewayConfig.from_dict({"gateway": {"restart_memory_shutdown_after_release_seconds": 30}}) \
        .restart_memory_shutdown_after_release_seconds == 30.0


def test_config_yaml_key_reaches_the_runner_config(tmp_path, monkeypatch):
    monkeypatch.setenv("HERMES_HOME", str(tmp_path))
    (tmp_path / "config.yaml").write_text("gateway:\n  restart_memory_shutdown_after_release_seconds: 30\n",
                                          encoding="utf-8")
    assert load_gateway_config().restart_memory_shutdown_after_release_seconds == 30.0


class _Provider:
    name = "fake"

    def __init__(self, log, seconds=0.0):
        self.log, self.seconds = log, seconds

    def shutdown(self):
        time.sleep(self.seconds)
        self.log.append("provider shutdown")


def _manager(log, seconds=0.0):
    manager = MemoryManager()
    manager._providers = [_Provider(log, seconds)]
    return manager


def test_a_detached_shutdown_runs_once_and_only_where_the_caller_runs_it():
    log = []
    manager = _manager(log)
    shutdown = manager.detach_shutdown()
    manager.shutdown_all()
    assert log == []
    shutdown()
    assert log == ["provider shutdown"]


def test_shutdown_all_is_unchanged_without_a_detach():
    log = []
    _manager(log).shutdown_all()
    assert log == ["provider shutdown"]


def test_the_agent_teardown_skips_a_detached_shutdown():
    from run_agent import AIAgent
    log = []
    agent = object.__new__(AIAgent)
    agent._memory_manager = _manager(log)
    agent._memory_session_ended = True
    agent._memory_provider_shutdown = False
    agent._memory_manager.claim_teardown(session_end=True)
    shutdown = agent._memory_manager.detach_shutdown()
    agent.shutdown_memory_provider([])
    assert log == []
    shutdown()
    assert log == ["provider shutdown"]


def _runner(seconds, cap=5.0):
    calls = []

    async def cleanup(agent, *, context="", session_key=None, timeout=None):
        calls.append(session_key)
        # What the cleanup runs: the provider shutdown, unless it was detached.
        agent._memory_manager.shutdown_all()

    runner = SimpleNamespace(
        _restart_requested=True, _restart_detached=False,
        config=GatewayConfig(restart_agent_cleanup_seconds=cap, restart_memory_shutdown_after_release_seconds=seconds),
        _agent_cache_lock=threading.Lock(), _agent_cache={},
        _finalize_shutdown_agents=AsyncMock(), _cleanup_agent_resources_off_loop=cleanup,
        adapters={}, _profile_adapters={})

    async def housekeeping(fn, *args):
        return await asyncio.to_thread(fn, *args)

    runner._run_housekeeping_in_executor = housekeeping
    runner._run_release_in_profile_scope = lambda target, args, session_key: target(*args)
    return runner, calls


def _agent(log, seconds):
    manager = _manager(log, seconds)
    manager.flush_pending = lambda timeout=None: log.append("flush") or True
    manager.on_session_end = lambda messages: log.append("session end")
    return SimpleNamespace(_memory_manager=manager, _session_messages=[])


@pytest.mark.asyncio
async def test_the_stop_does_not_wait_for_the_provider_shutdown_and_the_release_does():
    log = []
    runner, calls = _runner(seconds=5)
    runner._agent_cache = {"s1": (_agent(log, 0.6), 1)}
    ctx = SimpleNamespace(active_agents={}, elapsed=lambda: 0.0)
    started = time.monotonic()
    await GatewayShutdownMixin._stop_finalize_agents_and_adapters(runner, ctx)
    assert time.monotonic() - started < 0.4
    assert log == ["flush", "session end"]  # the writes and the session end ran inside the stop
    assert calls == ["s1"]
    await GatewayShutdownMixin.finish_deferred_memory_shutdowns(runner)
    assert log == ["flush", "session end", "provider shutdown"]


@pytest.mark.asyncio
async def test_without_the_key_the_stop_shuts_the_providers_down_itself():
    log = []
    runner, _calls = _runner(seconds=0)
    runner._agent_cache = {"s1": (_agent(log, 0.3), 1)}
    ctx = SimpleNamespace(active_agents={}, elapsed=lambda: 0.0)
    started = time.monotonic()
    await GatewayShutdownMixin._stop_finalize_agents_and_adapters(runner, ctx)
    assert time.monotonic() - started >= 0.3
    assert log == ["flush", "session end", "provider shutdown"]
    assert not getattr(runner, "_deferred_memory_shutdowns", None)


@pytest.mark.asyncio
async def test_an_agent_whose_flush_did_not_finish_is_left_to_the_cleanup():
    log = []
    runner, _calls = _runner(seconds=5)
    agent = _agent(log, 0.0)
    agent._memory_manager.claim_teardown = lambda session_end: False  # another owner tears it down
    runner._agent_cache = {"s1": (agent, 1)}
    ctx = SimpleNamespace(active_agents={}, elapsed=lambda: 0.0)
    await GatewayShutdownMixin._stop_finalize_agents_and_adapters(runner, ctx)
    assert not getattr(runner, "_deferred_memory_shutdowns", None)
    assert log == ["provider shutdown"]


@pytest.mark.asyncio
async def test_the_wait_after_the_release_is_bounded():
    log = []
    runner, _calls = _runner(seconds=0.2)
    runner._agent_cache = {"s1": (_agent(log, 1.0), 1)}
    ctx = SimpleNamespace(active_agents={}, elapsed=lambda: 0.0)
    await GatewayShutdownMixin._stop_finalize_agents_and_adapters(runner, ctx)
    started = time.monotonic()
    await GatewayShutdownMixin.finish_deferred_memory_shutdowns(runner)
    assert 0.15 <= time.monotonic() - started < 0.6
    for thread in runner._deferred_memory_shutdowns:
        thread.join(2)
    assert log[-1] == "provider shutdown"


@pytest.mark.asyncio
async def test_nothing_deferred_finishes_at_once():
    runner, _calls = _runner(seconds=5)
    await asyncio.wait_for(GatewayShutdownMixin.finish_deferred_memory_shutdowns(runner), 0.5)
