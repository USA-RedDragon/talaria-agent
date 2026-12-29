"""gateway.restart_listener_handover: a restart stop keeps the gateway listener bound until the
profile is released, so a successor's readiness takes over from this one's without a gap."""
import asyncio
import json
from types import SimpleNamespace
from unittest.mock import AsyncMock

import pytest

from gateway.config import GatewayConfig, load_gateway_config
from gateway.drain_control import HANDOVER_HEALTH, HANDOVER_READS, handover_read
from gateway.run_api import GatewayRuntimeAPI, end_gateway_api_reads, seal_gateway_api


def test_off_by_default():
    assert GatewayConfig().restart_listener_handover is False
    assert GatewayConfig.from_dict({}).restart_listener_handover is False
    assert GatewayConfig.from_dict({"gateway": {"restart_listener_handover": True}}).restart_listener_handover


def test_config_yaml_key_reaches_the_runner_config(tmp_path, monkeypatch):
    monkeypatch.setenv("HERMES_HOME", str(tmp_path))
    (tmp_path / "config.yaml").write_text("gateway:\n  restart_listener_handover: true\n", encoding="utf-8")
    assert load_gateway_config().restart_listener_handover is True


def test_handover_stages_serve_reads_then_health_only():
    runner = SimpleNamespace(_listener_handover=HANDOVER_READS)
    assert handover_read(runner, "GET", "/api/health")
    assert handover_read(runner, "GET", "/api/sessions/s1/messages")
    assert not handover_read(runner, "POST", "/api/sessions/s1/messages")
    assert not handover_read(runner, "GET", "/api/config")
    runner._listener_handover = HANDOVER_HEALTH
    assert handover_read(runner, "GET", "/api/health")
    assert not handover_read(runner, "GET", "/api/status")
    runner._listener_handover = None
    assert not handover_read(runner, "GET", "/api/health")


def _stopping_runner(stage=None):
    return SimpleNamespace(_draining=True, _running=False, _listener_handover=stage,
                           session_runtime_descriptor={"state": "draining", "capabilities": []})


async def _get(api, path, method="GET"):
    sent = []

    async def receive():
        return {"type": "http.request", "body": b"", "more_body": False}

    async def send(message):
        sent.append(message)

    scope = {"type": "http", "method": method, "path": path, "query_string": b"", "headers": [],
             "client": ("127.0.0.1", 1), "server": ("127.0.0.1", 9120), "scheme": "http",
             "http_version": "1.1", "root_path": ""}
    await api(scope, receive, send)
    start = next(m for m in sent if m["type"] == "http.response.start")
    body = b"".join(m.get("body", b"") for m in sent if m["type"] == "http.response.body")
    return start["status"], body


async def _upgrade(api, path="/api/ws"):
    sent = []

    async def receive():
        return {"type": "websocket.connect"}

    async def send(message):
        sent.append(message)

    scope = {"type": "websocket", "path": path, "query_string": b"", "headers": [],
             "client": ("127.0.0.1", 1), "server": ("127.0.0.1", 9120), "scheme": "ws", "subprotocols": []}
    await api(scope, receive, send)
    return sent


def _sealed(api):
    seal_gateway_api(SimpleNamespace(api=api, server=SimpleNamespace(server_state=SimpleNamespace(connections=set()))))
    return api


def _api(runner):
    reached = []

    async def dashboard(scope, receive, send):
        reached.append(scope["path"])
        await send({"type": "http.response.start", "status": 200, "headers": []})
        await send({"type": "http.response.body", "body": b"{}"})

    web_app = SimpleNamespace(state=SimpleNamespace(auth_required=True))
    return GatewayRuntimeAPI(dashboard, runner, web_app), reached


@pytest.mark.asyncio
async def test_a_stopping_listener_refuses_health_without_the_handover(monkeypatch):
    monkeypatch.setattr("gateway.run_idle_exit.note_client_activity", lambda runner: None)
    api, reached = _api(_stopping_runner())
    assert (await _get(api, "/api/health"))[0] == 503
    assert reached == []


@pytest.mark.asyncio
@pytest.mark.parametrize("sealed", [False, True])
async def test_handover_serves_health_and_reads_while_the_stores_are_open(monkeypatch, sealed):
    monkeypatch.setattr("gateway.run_idle_exit.note_client_activity", lambda runner: None)
    api, reached = _api(_stopping_runner(HANDOVER_READS))
    if sealed:
        _sealed(api)
    assert (await _get(api, "/api/health"))[0] == 200
    assert (await _get(api, "/api/sessions/s1/messages"))[0] == 200
    assert (await _get(api, "/api/sessions/s1/messages", method="POST"))[0] == 503
    assert (await _get(api, "/api/config"))[0] == 503
    assert reached == ["/api/health", "/api/sessions/s1/messages"]


@pytest.mark.asyncio
async def test_a_sealed_listener_refuses_every_socket(monkeypatch):
    """Where the stop used to close the listener, no socket gets in any more: a worker's adoption
    socket would otherwise write the store after it closed."""
    api, reached = _api(_stopping_runner(HANDOVER_READS))
    _sealed(api)
    for path in ("/api/ws", "/api/plugins/device/ws"):
        assert await _upgrade(api, path) == [{"type": "websocket.close", "code": 1013}]
    assert reached == []


@pytest.mark.asyncio
async def test_handover_answers_health_itself_once_the_dashboard_closed(monkeypatch):
    monkeypatch.setattr("gateway.run_idle_exit.note_client_activity", lambda runner: None)
    api, reached = _api(_stopping_runner(HANDOVER_HEALTH))
    _sealed(api)
    status, body = await _get(api, "/api/health")
    assert status == 200
    assert json.loads(body)["ok"] is True and json.loads(body)["auth_required"] is True
    assert (await _get(api, "/api/status"))[0] == 503
    assert reached == []


@pytest.mark.asyncio
async def test_end_reads_waits_for_requests_in_progress_then_closes_the_dashboard():
    runner = _stopping_runner(HANDOVER_READS)
    order = []

    async def request():
        await asyncio.sleep(0.1)
        order.append("request done")

    task = asyncio.create_task(request())
    mount = SimpleNamespace(close=AsyncMock(side_effect=lambda: order.append("dashboard closed")))
    handle = SimpleNamespace(api=SimpleNamespace(inflight={task}, sealed=False), app=mount,
                             server=SimpleNamespace(server_state=SimpleNamespace(connections=set())))
    await end_gateway_api_reads(runner, handle, 5.0)
    assert order == ["request done", "dashboard closed"]
    assert runner._listener_handover == HANDOVER_HEALTH
    assert handle.api.sealed


@pytest.mark.asyncio
async def test_end_reads_cancels_a_request_past_the_bound():
    runner = _stopping_runner(HANDOVER_READS)
    task = asyncio.create_task(asyncio.sleep(30))
    handle = SimpleNamespace(api=SimpleNamespace(inflight={task}, sealed=True), app=SimpleNamespace(close=AsyncMock()))
    await asyncio.wait_for(end_gateway_api_reads(runner, handle, 0.05), 2)
    assert task.cancelled()
    handle.app.close.assert_awaited_once()


@pytest.mark.asyncio
async def test_uvicorn_only_skips_expected_read_cancellation(monkeypatch):
    import logging
    from unittest.mock import Mock

    from starlette.middleware.base import BaseHTTPMiddleware
    from uvicorn.protocols.http.h11_impl import RequestResponseCycle

    monkeypatch.setattr("gateway.run_idle_exit.note_client_activity", lambda runner: None)
    runner = _stopping_runner(HANDOVER_READS)
    started = asyncio.Event()

    async def dashboard(scope, receive, send):
        started.set()
        await asyncio.Event().wait()

    async def dispatch(request, call_next):
        return await call_next(request)

    monkeypatch.setattr("agent.phase_cpu._ENABLED", True)
    api = GatewayRuntimeAPI(BaseHTTPMiddleware(dashboard, dispatch), runner, None)
    handle = SimpleNamespace(api=api, app=SimpleNamespace(close=AsyncMock()), server=None)
    logger = logging.getLogger("uvicorn.error")
    records = []
    handler = logging.Handler()
    handler.emit = records.append
    monkeypatch.setattr(logger, "handlers", [handler])
    monkeypatch.setattr(logger, "propagate", False)
    monkeypatch.setattr(logger, "filters", list(logger.filters))
    cycle = SimpleNamespace(scope={"type": "http", "method": "GET", "path": "/api/status"},
                            receive=AsyncMock(), send=AsyncMock(), logger=logger,
                            response_started=True, response_complete=False, disconnected=False, transport=Mock())
    request = asyncio.create_task(RequestResponseCycle.run_asgi(cycle, api))
    await asyncio.wait_for(started.wait(), 2)
    await asyncio.wait_for(end_gateway_api_reads(runner, handle, 0, unwind_timeout=0.2), 1)
    await asyncio.wait_for(request, 1)
    assert not api.inflight
    cycle.transport.close.assert_called_once()
    assert not [rec.msg for rec in records if rec.levelno > logging.DEBUG]
    started.clear()
    request = asyncio.create_task(RequestResponseCycle.run_asgi(cycle, dashboard))
    await asyncio.wait_for(started.wait(), 2)
    request.cancel()
    await request
    assert sum(rec.levelno == logging.ERROR for rec in records) == 1


def _runner_with_listener(restart, enabled):
    task = asyncio.get_running_loop().create_future()
    return SimpleNamespace(_restart_requested=restart, config=GatewayConfig(restart_listener_handover=enabled),
                           session_api=SimpleNamespace(task=task), _listener_handover=None)


@pytest.mark.asyncio
@pytest.mark.parametrize("restart, enabled, expected", [
    (True, True, HANDOVER_READS), (True, False, None), (False, True, None)])
async def test_handover_begins_only_on_a_restart_stop_with_the_key(restart, enabled, expected):
    from gateway.run_shutdown import GatewayShutdownMixin
    runner = _runner_with_listener(restart, enabled)
    GatewayShutdownMixin._begin_listener_handover(runner)
    assert runner._listener_handover == expected


@pytest.mark.asyncio
@pytest.mark.parametrize("stage", [None, HANDOVER_READS])
async def test_settle_keeps_a_handover_listener_bound(monkeypatch, stage):
    from gateway import run_runtime
    calls = []
    monkeypatch.setattr(run_runtime, "_authorities", lambda runner: [])
    monkeypatch.setattr(run_runtime, "stop_managed_turns", lambda runner, reason=None: None)
    monkeypatch.setattr("gateway.run_api.stop_gateway_api", AsyncMock(side_effect=lambda h: calls.append("stop")))
    monkeypatch.setattr("gateway.run_api.seal_gateway_api", lambda h: calls.append("sealed"))
    runner = SimpleNamespace(session_api=object(), session_ticket_store=None, _listener_handover=stage)
    await run_runtime.settle_gateway_runtime(runner, budget=1.0)
    assert calls == (["sealed"] if stage else ["stop"])


@pytest.mark.asyncio
async def test_stop_handover_listener_closes_it_once_answering_health_until_then(monkeypatch):
    from gateway.run_shutdown import GatewayShutdownMixin
    stages = []
    runner = SimpleNamespace(session_api=object(), _listener_handover=HANDOVER_HEALTH)
    stop = AsyncMock(side_effect=lambda handle: stages.append(runner._listener_handover))
    monkeypatch.setattr("gateway.run_api.stop_gateway_api", stop)
    await GatewayShutdownMixin.stop_handover_listener(runner)
    await GatewayShutdownMixin.stop_handover_listener(runner)
    stop.assert_awaited_once()
    assert stages == [HANDOVER_HEALTH]
    assert runner._listener_handover is None


@pytest.mark.asyncio
@pytest.mark.parametrize("outlives", [False, True])
async def test_a_failed_stop_still_ends_the_reads_before_returning(monkeypatch, outlives):
    from gateway.run import GatewayRunner
    from gateway.run_shutdown import GatewayShutdownMixin
    calls = []

    async def ok(*_args, **_kwargs):
        return None

    async def fail(*_args, **_kwargs):
        raise RuntimeError("finalize failed")

    async def begin(runner, ctx):
        import time
        ctx.started_at = time.monotonic()

    monkeypatch.setattr(GatewayRunner, "_stop_begin_teardown", begin)
    for name in ("_stop_hand_off_delegations", "_stop_drain_active_work"):
        monkeypatch.setattr(GatewayRunner, name, ok)
    monkeypatch.setattr(GatewayRunner, "_shutdown_interrupt_reason", lambda runner: "restart")
    monkeypatch.setattr(GatewayRunner, "_stop_hand_off_processes", ok)
    monkeypatch.setattr("gateway.run_runtime.settle_gateway_runtime", ok)
    monkeypatch.setattr(GatewayRunner, "_stop_finalize_agents_and_adapters", fail)
    monkeypatch.setattr("gateway.run_shutdown.effective_stop_drain_timeout", lambda runner: 30.0)

    async def end_reads(runner, handle, timeout):
        calls.append("reads ended")
        runner._listener_handover = HANDOVER_HEALTH

    monkeypatch.setattr("gateway.run_api.end_gateway_api_reads", end_reads)
    monkeypatch.setattr("gateway.run_api.stop_gateway_api", AsyncMock(side_effect=lambda h: calls.append("closed")))
    runner = SimpleNamespace(_listener_handover=HANDOVER_READS, session_api=object(), _restart_drain_timeout=30.0,
                             _listener_outlives_stop=outlives)
    with pytest.raises(RuntimeError):
        await GatewayShutdownMixin._stop_impl(runner)
    assert calls == (["reads ended"] if outlives else ["reads ended", "closed"])


@pytest.mark.asyncio
async def test_bootstrap_gives_up_the_host_role_before_closing_the_listener(monkeypatch):
    from gateway import host_rendezvous as hr
    from gateway.run_bootstrap import _release_profile_then_close_listener
    order = []
    monkeypatch.setattr(hr, "_cleanup_roles", [hr.ROLE_GATEWAY])
    monkeypatch.setattr(hr, "clear_record", lambda role: order.append(("record", role)))
    monkeypatch.setattr(hr, "release_host_lock", lambda role: order.append(("lock", role)))
    runner = SimpleNamespace(stop_handover_listener=AsyncMock(side_effect=lambda relay_to=None: order.append("listener")))
    await _release_profile_then_close_listener(runner)
    assert order == [("record", hr.ROLE_GATEWAY), ("lock", hr.ROLE_GATEWAY), "listener"]
    # The exit cleanup is disarmed: a successor's record (often under the same PID number, in its
    # own PID namespace) is never removed when this process exits.
    hr._cleanup_role_on_exit(hr.ROLE_GATEWAY)
    assert order == [("record", hr.ROLE_GATEWAY), ("lock", hr.ROLE_GATEWAY), "listener"]
