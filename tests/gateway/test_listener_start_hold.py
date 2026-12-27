"""gateway.listener_start_hold_seconds: a request that reaches a starting gateway waits for READY
instead of the 503 ``gateway_not_ready`` answer."""
import asyncio
import time
from types import SimpleNamespace

import pytest

from gateway.config import GatewayConfig, load_gateway_config
from gateway.run_api import GatewayRuntimeAPI


def test_off_by_default():
    assert GatewayConfig().listener_start_hold_seconds == 0.0
    assert GatewayConfig.from_dict({}).listener_start_hold_seconds == 0.0
    assert GatewayConfig.from_dict({"gateway": {"listener_start_hold_seconds": 30}}).listener_start_hold_seconds == 30.0
    assert GatewayConfig.from_dict({"gateway": {"listener_start_hold_seconds": -1}}).listener_start_hold_seconds == 0.0
    assert GatewayConfig.from_dict({"gateway": {"listener_start_hold_seconds": "x"}}).listener_start_hold_seconds == 0.0


def test_config_yaml_key_reaches_the_runner_config(tmp_path, monkeypatch):
    monkeypatch.setenv("HERMES_HOME", str(tmp_path))
    (tmp_path / "config.yaml").write_text("gateway:\n  listener_start_hold_seconds: 20\n", encoding="utf-8")
    assert load_gateway_config().listener_start_hold_seconds == 20.0


def _starting_runner(hold):
    return SimpleNamespace(_draining=False, _running=False,
                           config=GatewayConfig(listener_start_hold_seconds=hold),
                           session_runtime_descriptor={"state": "starting", "capabilities": []})


def _api(runner):
    reached = []

    async def dashboard(scope, receive, send):
        reached.append(scope["path"])
        if scope["type"] == "websocket":
            await send({"type": "websocket.accept"})
            return
        await send({"type": "http.response.start", "status": 200, "headers": []})
        await send({"type": "http.response.body", "body": b"{}"})

    web_app = SimpleNamespace(state=SimpleNamespace(auth_required=False))
    return GatewayRuntimeAPI(dashboard, runner, web_app), reached


async def _get(api, path="/api/health"):
    sent = []

    async def receive():
        return {"type": "http.request", "body": b"", "more_body": False}

    async def send(message):
        sent.append(message)

    scope = {"type": "http", "method": "GET", "path": path, "query_string": b"", "headers": [],
             "client": ("127.0.0.1", 1), "server": ("127.0.0.1", 9120), "scheme": "http",
             "http_version": "1.1", "root_path": ""}
    await api(scope, receive, send)
    return next(m for m in sent if m["type"] == "http.response.start")["status"]


async def _upgrade(api, path="/api/plugins/device/ws"):
    sent = []

    async def receive():
        return {"type": "websocket.connect"}

    async def send(message):
        sent.append(message)

    scope = {"type": "websocket", "path": path, "query_string": b"", "headers": [],
             "client": ("127.0.0.1", 1), "server": ("127.0.0.1", 9120), "scheme": "ws", "subprotocols": []}
    await api(scope, receive, send)
    return sent


@pytest.fixture(autouse=True)
def _no_activity_note(monkeypatch):
    monkeypatch.setattr("gateway.run_idle_exit.note_client_activity", lambda runner: None)


@pytest.mark.asyncio
async def test_carry_successor_serves_exec_and_ticket_through_dashboard_before_general_readiness():
    import httpx

    runner = _starting_runner(0.05)
    runner.config.restart_turn_handoff = True
    runner.config.restart_turn_handoff_boundary = True
    runner.config.restart_turn_handoff_per_turn = True
    runner.config.restart_wait_plugin_sockets = ['device']
    api, reached = _api(runner)
    assert await _get(api) == 200
    async with httpx.AsyncClient(transport=httpx.ASGITransport(app=api), base_url='http://localhost') as client:
        ticket = await client.post('/api/webapp/socket-ticket?socket=gateway')
        info = await client.get('/api/plugins/device/info')
        login = await client.post('/auth/password-login')
        leg = await _upgrade(api)
        assert (ticket.status_code, info.status_code, login.status_code, leg) == (
            200, 200, 200, [{'type': 'websocket.accept'}])
        assert (await client.post('/api/webapp/socket-ticket?socket=host-terminal')).status_code == 503
        assert (await client.get('/api/plugins/device/devices')).status_code == 503
        assert await _upgrade(api, '/api/plugins/other/ws') == [{'type': 'websocket.close', 'code': 1013}]
        assert runner.session_runtime_descriptor['state'] == 'starting'
        runner._draining = True
        assert await _upgrade(api) == [{'type': 'websocket.close', 'code': 1013}]
    assert reached == ['/api/health', '/api/webapp/socket-ticket', '/api/plugins/device/info',
                       '/auth/password-login', '/api/plugins/device/ws']


@pytest.mark.asyncio
async def test_without_the_hold_a_starting_gateway_answers_503_at_once():
    api, reached = _api(_starting_runner(0))
    started = time.monotonic()
    assert await _get(api) == 503
    assert await _upgrade(api) == [{"type": "websocket.close", "code": 1013}]
    assert time.monotonic() - started < 0.5
    assert reached == []


@pytest.mark.asyncio
async def test_a_held_request_is_served_once_the_gateway_is_ready():
    runner = _starting_runner(10)
    api, reached = _api(runner)
    request = asyncio.ensure_future(_get(api, "/api/sessions"))
    socket = asyncio.ensure_future(_upgrade(api))
    await asyncio.sleep(0.1)
    assert not request.done() and not socket.done()
    runner.session_runtime_descriptor["state"] = "ready"
    assert await asyncio.wait_for(request, 2) == 200
    assert await asyncio.wait_for(socket, 2) == [{"type": "websocket.accept"}]
    assert reached == ["/api/sessions", "/api/plugins/device/ws"]


@pytest.mark.asyncio
async def test_the_hold_ends_with_the_not_ready_answer_after_its_bound():
    api, reached = _api(_starting_runner(0.2))
    started = time.monotonic()
    assert await _get(api, "/api/sessions") == 503
    assert 0.15 <= time.monotonic() - started < 2
    assert reached == []


@pytest.mark.asyncio
async def test_a_stop_during_the_hold_answers_at_once():
    runner = _starting_runner(30)
    api, reached = _api(runner)
    request = asyncio.ensure_future(_get(api, "/api/sessions"))
    await asyncio.sleep(0.05)
    runner._draining = True
    runner.session_runtime_descriptor["state"] = "draining"
    assert await asyncio.wait_for(request, 2) == 503
    assert reached == []


@pytest.mark.asyncio
async def test_a_ready_gateway_never_holds():
    runner = _starting_runner(30)
    runner.session_runtime_descriptor["state"] = "ready"
    api, reached = _api(runner)
    assert await asyncio.wait_for(_get(api), 1) == 200
    assert reached == ["/api/health"]


@pytest.mark.asyncio
@pytest.mark.parametrize("path", ["/api/health", "/health"])
async def test_health_answers_at_once_while_a_held_start_runs(path, monkeypatch):
    """A gateway that holds requests while it starts (it took over from a predecessor whose pod is going away)
    answered nothing for its whole start, so the readiness probe (1 s) failed and the pod left the Service for a
    moment. Health is answered at once; every other request still waits for READY."""
    import httpx
    from hermes_cli.web_server import app

    # A stub that returns 200 for every path misses the dashboard's redirect to
    # /login, which is itself held until READY. Exercise the real sign-in gate.
    monkeypatch.setattr(app.state, "auth_required", True, raising=False)
    monkeypatch.setattr(app.state, "bound_host", "localhost", raising=False)
    monkeypatch.setattr(app.state, "bound_port", 9120, raising=False)
    runner = _starting_runner(30)
    api = GatewayRuntimeAPI(app, runner, app)
    async with httpx.AsyncClient(transport=httpx.ASGITransport(app=api),
                                 base_url="http://localhost:9120", follow_redirects=False) as client:
        started = time.monotonic()
        response = await asyncio.wait_for(client.get(path), 1)
        assert response.status_code == 200
        assert time.monotonic() - started < 0.2
        assert response.json()["ok"] is True
        assert response.json()["auth_required"] is True
        other = asyncio.create_task(client.get("/health/private"))
        await asyncio.sleep(0.1)
        assert not other.done()
        runner.session_runtime_descriptor["state"] = "ready"
        assert (await asyncio.wait_for(other, 2)).status_code == 302
        assert (await client.get(path)).json() == response.json()
