"""The post-connect settle before lifecycle sends waits only for adapters that push messages."""
import asyncio
from types import SimpleNamespace

import pytest

import gateway.run as gateway_run


class _PushAdapter:
    supports_async_delivery = True


class _RequestResponseAdapter:
    supports_async_delivery = False


def _runner(adapters, profile_adapters=None):
    async def noop(*_args, **_kwargs):
        return None

    runner = SimpleNamespace(
        adapters=adapters, _profile_adapters=profile_adapters or {},
        _start_post_connect_services=noop, _await_startup_boot_sends=noop,
        _schedule_resume_pending_sessions=lambda: None, _finish_startup_restore=noop,
        _send_session_db_warning_notifications=noop, _spawn_supervised=lambda *a, **k: None,
    )
    runner._connected_adapters_push = lambda: gateway_run.GatewayRunner._connected_adapters_push(runner)
    return runner


@pytest.fixture
def settles(monkeypatch):
    monkeypatch.setattr("gateway.shutdown_flush.recover_gateway_pending", lambda runner: 0)
    monkeypatch.setattr(gateway_run, "_restart_notification_pending", lambda: False)
    monkeypatch.setattr(gateway_run, "_planned_restart_notification_pending", lambda: False)
    monkeypatch.setattr("gateway.run_runtime.recover_gateway_native_sessions", lambda runner: asyncio.sleep(0))
    monkeypatch.setattr("gateway.cron_store_notices.install_cron_store_notices", lambda runner, loop: None)
    slept = []
    real_sleep = asyncio.sleep

    async def fake_sleep(delay, *args, **kwargs):
        slept.append(delay)
        await real_sleep(0)

    monkeypatch.setattr(asyncio, "sleep", fake_sleep)
    return slept


def test_api_server_only_gateway_skips_the_settle(settles):
    runner = _runner({"api_server": _RequestResponseAdapter()})
    asyncio.run(gateway_run.GatewayRunner._start_finish_wiring(runner, 1))
    assert 1.0 not in settles


def test_a_pushing_adapter_still_gets_the_settle(settles):
    runner = _runner({"api_server": _RequestResponseAdapter(), "telegram": _PushAdapter()})
    asyncio.run(gateway_run.GatewayRunner._start_finish_wiring(runner, 2))
    assert 1.0 in settles


def test_a_secondary_profile_pushing_adapter_counts(settles):
    runner = _runner({"api_server": _RequestResponseAdapter()}, {"work": {"discord": _PushAdapter()}})
    asyncio.run(gateway_run.GatewayRunner._start_finish_wiring(runner, 2))
    assert 1.0 in settles
