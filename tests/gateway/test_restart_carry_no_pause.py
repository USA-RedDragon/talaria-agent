"""gateway.restart_turn_handoff_per_turn without a pause at the takeover:

- a carried turn's foreground command finishes on the old gateway (it is not moved to the background at SIGTERM),
  and the background processes go to the next gateway once no carried turn is in a tool round;
- the hub's socket on the old gateway keeps its session past the seal, so the carried turns' frames reach it without
  a gap, and it ends once the next gateway is ready and the socket is idle (or the client sends a request, or a turn
  moved over);
- a relayed device leg ends with 1001 (the device parks and resumes its commands) instead of 1012 (it kills them),
  and a relayed session socket is closed only when idle;
- the standby opens its API port early and publishes it, so API connections relayed by the old pod wait in the
  backlog instead of being refused or dropped;
- a prompt listed again under the same id is announced once.
"""
import asyncio
import json
import socket
import time
from types import SimpleNamespace

import pytest

from gateway import turn_boundary, turn_carry, turn_handoff
from gateway.config import GatewayConfig
from gateway.listener_relay import relay_listener, successor_api_target, successor_target

from tests.gateway.test_restart_turn_carry import _claimed_turn, _old_runner, _reserve_profile, _until


@pytest.fixture(autouse=True)
def _clean(monkeypatch, tmp_path):
    monkeypatch.setenv("HERMES_HOME", str(tmp_path))
    monkeypatch.setattr(turn_handoff, "_handing_off", False)
    monkeypatch.setattr(turn_boundary, "_resuming", set())
    monkeypatch.setattr(turn_boundary, "_handed_off", set())
    monkeypatch.setattr(turn_carry, "_released", False)
    monkeypatch.setattr(turn_carry, "_api_target", None)
    monkeypatch.setattr(turn_carry, "_carrying", False)

    async def noop(*_a, **_k):
        return None
    for name in ("_stop_cron", "_hand_off_background", "_disconnect_messaging"):
        monkeypatch.setattr(turn_carry, name, noop)


# --- the foreground command of a carried turn ------------------------------------------------------------------


@pytest.mark.asyncio
async def test_a_foreground_command_finishes_on_the_carrier_and_processes_move_after_it(owner, tmp_path, monkeypatch):
    _reserve_profile(tmp_path)
    row, _live, agent = _claimed_turn(owner, "cmd")
    agent._executing_tools = True  # a 40 s foreground command runs
    yields = []
    agent.request_tool_yield = lambda *a, **k: yields.append(a) or 1
    handed = []
    from gateway.run_shutdown import GatewayShutdownMixin

    async def hand_off(runner):
        handed.append(time.monotonic())
    monkeypatch.setattr(GatewayShutdownMixin, "_stop_hand_off_processes", staticmethod(hand_off))
    runner = _old_runner(owner)
    carry = asyncio.ensure_future(turn_carry.carry_restart(runner))
    await _until(turn_carry.released)
    await asyncio.sleep(0.3)
    # Not moved to the background (its result would be a lie and its device leg would move under it), and the
    # background processes stay until the command ends: handing them over closes the device's legs.
    assert yields == []
    assert handed == []
    assert turn_carry.keeps_socket(runner, {"type": "websocket", "path": "/api/plugins/device/ws"}) is False  # no key
    runner.config.restart_wait_plugin_sockets = ["device"]
    assert turn_carry.keeps_socket(runner, {"type": "websocket", "path": "/api/plugins/device/ws"}) is True
    assert turn_carry.keeps_socket(runner, {"type": "websocket", "path": "/api/ws"}) is False
    ended = time.monotonic()
    agent._executing_tools = False  # the command ends; its real result goes to the model
    await _until(lambda: handed)
    assert handed[0] - ended < 1.0
    assert turn_carry.keeps_socket(runner, {"type": "websocket", "path": "/api/plugins/device/ws"}) is False
    # The next gateway learns at once that it can reattach them.
    frames = [json.loads(line) for line in turn_carry.events_path(tmp_path, owner.epoch).read_text().splitlines()]
    assert any(f.get("type") == turn_carry.PROCESSES_HANDED for f in frames)
    from tests.fixtures.legacy_seed import settle_session_input
    settle_session_input(owner.persistence, epoch=owner.epoch, admission_id=row["admission_id"],
                         generation=row["generation"], outcome="completed")
    await asyncio.wait_for(carry, 5.0)
    assert len(handed) == 1
    import os
    os.close(runner._turn_carry.lock_fd)


@pytest.mark.asyncio
async def test_with_no_tool_round_the_processes_move_before_the_release(owner, tmp_path, monkeypatch):
    _reserve_profile(tmp_path)
    row, _live, agent = _claimed_turn(owner, "model")
    agent._executing_tools = False  # in a model call
    order = []
    from gateway.run_shutdown import GatewayShutdownMixin

    async def hand_off(runner):
        order.append(("processes", turn_carry.released()))
    monkeypatch.setattr(GatewayShutdownMixin, "_stop_hand_off_processes", staticmethod(hand_off))
    runner = _old_runner(owner)
    carry = asyncio.ensure_future(turn_carry.carry_restart(runner))
    await _until(turn_carry.released)
    assert order == [("processes", False)]
    from tests.fixtures.legacy_seed import settle_session_input
    settle_session_input(owner.persistence, epoch=owner.epoch, admission_id=row["admission_id"],
                         generation=row["generation"], outcome="completed")
    await asyncio.wait_for(carry, 5.0)
    import os
    os.close(runner._turn_carry.lock_fd)


# --- the hub's socket on the carrier ---------------------------------------------------------------------------


def _carrier_runner():
    from tests.gateway.test_restart_socket_close_delay import _config, _runner
    config = _config(delay=0.2)
    config.restart_listener_relay_seconds = 5
    runner = _runner(config)
    runner._turn_carry = SimpleNamespace(processes_handed=asyncio.Event())
    return runner


async def _open(monkeypatch, runner):
    """test_restart_socket_close_delay._open, with the app's send kept (``app_send``) to send frames later."""
    from gateway.run_api import GatewayRuntimeAPI
    monkeypatch.setattr("hermes_cli.web_server_boundary._gateway_ws_ticket_from_subprotocol",
                        lambda ws: ("abc", "ok"))
    monkeypatch.setattr("hermes_cli.web_server_surface.policy", lambda state: SimpleNamespace(gateway_ticket=True))
    got, opened, ended, app_send = [], asyncio.Event(), asyncio.Event(), []

    async def dashboard(scope, receive, send):
        app_send.append(send)
        await send({"type": "websocket.accept"})
        opened.set()
        while True:
            message = await receive()
            got.append(message)
            if message["type"] == "websocket.disconnect":
                ended.set()
                await send({"type": "websocket.close", "code": 1000})
                return

    api = GatewayRuntimeAPI(dashboard, runner, SimpleNamespace(state=SimpleNamespace()))
    to_app: asyncio.Queue = asyncio.Queue()
    from_app: asyncio.Queue = asyncio.Queue()
    scope = {"type": "websocket", "path": "/api/ws", "raw_path": b"/api/ws", "query_string": b"native_dial=browser",
             "headers": [(b"host", b"hermes:9120"), (b"origin", b"http://hermes:9120"),
                         (b"sec-websocket-protocol", b"hermes.v1, ticket.abc"), (b"sec-websocket-key", b"x")],
             "subprotocols": ["hermes.v1", "ticket.abc"], "client": ("10.0.0.9", 1),
             "server": ("10.0.0.1", 9120), "scheme": "ws"}
    task = asyncio.ensure_future(api(scope, to_app.get, from_app.put))  # (the app's accept took the connect)
    await asyncio.wait_for(opened.wait(), 2)
    assert from_app.get_nowait() == {"type": "websocket.accept"}
    return SimpleNamespace(api=api, task=task, scope=scope, to_app=to_app, from_app=from_app, got=got, ended=ended,
                           app_send=app_send)


async def _kept_socket(monkeypatch):
    from tests.gateway.test_restart_socket_close_delay import _seal, _wait
    runner = _carrier_runner()
    s = await _open(monkeypatch, runner)
    _wait(runner)
    runner._running = False  # the stop begins (the carrier released the profile)
    assert _seal(s.api, s.scope) == []
    return runner, s


@pytest.mark.asyncio
async def test_the_hub_socket_keeps_streaming_the_carried_turn_past_the_seal(monkeypatch):
    from gateway.run_api import KEPT_SCOPE_KEY
    from tests.gateway.test_restart_socket_close_delay import _successor
    _runner, s = await _kept_socket(monkeypatch)
    assert s.scope[KEPT_SCOPE_KEY].is_set()
    await asyncio.sleep(0.3)
    assert not s.ended.is_set()  # its session (and its subscriptions) live on: no close, no reconnect
    successor, target, _asked = await _successor(ready_after=0.2)
    try:
        loop = asyncio.get_running_loop()
        s.api.forward_to(target, 10)
        # The carried turn streams: a frame every 0.3 s for 3 s. The socket stays while it streams.
        started = loop.time()
        while loop.time() - started < 3.0:
            await _send_through(s, {"type": "websocket.send", "text": "delta"})
            last = loop.time()
            await asyncio.sleep(0.3)
            assert not s.ended.is_set()
        await asyncio.wait_for(s.ended.wait(), 5)
        from gateway.run_api import KEPT_IDLE_S
        assert loop.time() - last >= KEPT_IDLE_S - 0.1  # it ended once idle
        assert s.got[-1] == {"type": "websocket.disconnect", "code": 1012}
    finally:
        await successor.cleanup()


async def _send_through(s, message):
    """A frame the session socket's handler sends (a carried turn's event), through the parked send."""
    await s.app_send[0](message)
    assert await asyncio.wait_for(s.from_app.get(), 2) == message  # it reaches the client


@pytest.mark.asyncio
async def test_a_request_on_the_kept_socket_ends_it_once_the_next_gateway_is_ready(monkeypatch):
    from tests.gateway.test_restart_socket_close_delay import _successor
    _runner, s = await _kept_socket(monkeypatch)
    await s.to_app.put({"type": "websocket.receive", "text": '{"method": "prompt.submit"}'})
    await asyncio.sleep(0.3)
    # Not served here, and the next gateway is not ready: the carried turn's frames still reach the client.
    assert not s.ended.is_set()
    await _send_through(s, {"type": "websocket.send", "text": "delta"})
    successor, target, _asked = await _successor(ready_after=0.3)
    try:
        loop = asyncio.get_running_loop()
        released = loop.time()
        s.api.forward_to(target, 10)
        await asyncio.wait_for(s.ended.wait(), 3)
        # Ended as soon as the next gateway was ready, though the socket was not idle; the client resends there.
        assert 0.3 - 0.05 <= loop.time() - released < 1.2
        assert all(m.get("text") != '{"method": "prompt.submit"}' for m in s.got)
        assert await asyncio.wait_for(s.from_app.get(), 2) == {"type": "websocket.close", "code": 1012}
    finally:
        await successor.cleanup()


@pytest.mark.asyncio
async def test_a_turn_moving_over_ends_the_kept_socket_once_the_next_gateway_is_ready(monkeypatch):
    from tests.gateway.test_restart_socket_close_delay import _successor
    runner, s = await _kept_socket(monkeypatch)
    successor, target, _asked = await _successor()
    try:
        s.api.forward_to(target, 10)
        # It streams on, so it is not idle; a turn handed over at its boundary streams from the next gateway only.
        for _ in range(3):
            await _send_through(s, {"type": "websocket.send", "text": "delta"})
            await asyncio.sleep(0.2)
        assert not s.ended.is_set()
        runner.session_api = SimpleNamespace(api=s.api)
        turn_carry._end_kept_sockets(runner)
        await asyncio.wait_for(s.ended.wait(), 2)
    finally:
        await successor.cleanup()


# --- the relay of the old pod's listener ---------------------------------------------------------------------


async def _ws_upstream(stream_for=0.0):
    """The next gateway: answers a WebSocket upgrade with 101, then sends a text frame every 0.2 s for *stream_for*."""
    async def handle(reader, writer):
        await reader.readuntil(b"\r\n\r\n")
        writer.write(b"HTTP/1.1 101 Switching Protocols\r\nUpgrade: websocket\r\nConnection: Upgrade\r\n\r\n")
        await writer.drain()
        loop = asyncio.get_running_loop()
        end = loop.time() + stream_for
        try:
            while loop.time() < end:
                writer.write(b"\x81\x05delta")
                await writer.drain()
                await asyncio.sleep(0.2)
            await reader.read()  # idle until the relay goes
        except (OSError, asyncio.CancelledError):
            pass
        finally:
            writer.close()
    server = await asyncio.start_server(handle, "127.0.0.1", 0)
    return server, server.sockets[0].getsockname()[:2]


async def _relayed_client(port, path):
    reader, writer = await asyncio.open_connection("127.0.0.1", port)
    writer.write(f"GET {path} HTTP/1.1\r\nHost: x\r\nUpgrade: websocket\r\nConnection: Upgrade\r\n\r\n".encode())
    await writer.drain()
    await reader.readuntil(b"\r\n\r\n")
    return reader, writer


async def _until_close(reader, timeout=10.0):
    """Read frames until a close frame; returns ``(close code, loop time)``."""
    loop = asyncio.get_running_loop()
    buf = b""
    end = loop.time() + timeout
    while loop.time() < end:
        data = await asyncio.wait_for(reader.read(65536), end - loop.time())
        if not data:
            return None, loop.time()
        buf += data
        while len(buf) >= 2:
            size = buf[1] & 0x7F
            if len(buf) < 2 + size:
                break
            if buf[0] & 0x0F == 0x8:
                return int.from_bytes(buf[2:4], "big"), loop.time()
            buf = buf[2 + size:]
    raise AssertionError("no close frame")


def _listening():
    sock = socket.socket()
    sock.bind(("127.0.0.1", 0))
    sock.listen(16)
    sock.setblocking(False)
    return sock


@pytest.mark.asyncio
async def test_a_relayed_device_leg_ends_with_going_away_and_the_session_socket_with_service_restart():
    upstream, target = await _ws_upstream()
    sock = _listening()
    port = sock.getsockname()[1]
    relay = asyncio.ensure_future(relay_listener(sock, target, 0.5, close_sockets=True))
    try:
        device_reader, _dw = await _relayed_client(port, "/api/plugins/device/ws?device=x")
        hub_reader, _hw = await _relayed_client(port, "/api/ws?native_dial=browser")
        (device_code, _), (hub_code, _) = await asyncio.gather(_until_close(device_reader), _until_close(hub_reader))
        assert device_code == 1001  # the device parks its commands and resumes them on the next gateway
        assert hub_code == 1012
    finally:
        await asyncio.wait_for(relay, 10)
        upstream.close()


@pytest.mark.asyncio
async def test_a_relayed_session_socket_is_closed_only_once_idle():
    upstream, target = await _ws_upstream(stream_for=2.0)
    sock = _listening()
    port = sock.getsockname()[1]
    loop = asyncio.get_running_loop()
    window = 0.5
    relay = asyncio.ensure_future(relay_listener(sock, target, window, close_sockets=True,
                                                 idle_until=loop.time() + 30))
    try:
        reader, _w = await _relayed_client(port, "/api/ws")
        opened = loop.time()
        code, closed_at = await _until_close(reader)
        assert code == 1012
        # It streamed for 2 s past a 0.5 s window: closed once its frames stopped, not mid-stream.
        assert closed_at - opened >= 2.0
    finally:
        await asyncio.wait_for(relay, 40)
        upstream.close()


@pytest.mark.asyncio
async def test_a_relayed_connection_waits_no_longer_than_its_connect_timeout():
    dead = socket.socket()
    dead.bind(("127.0.0.1", 0))  # bound, never listening: refused
    target = dead.getsockname()[:2]
    sock = _listening()
    port = sock.getsockname()[1]
    loop = asyncio.get_running_loop()
    relay = asyncio.ensure_future(relay_listener(sock, target, 60, connect_timeout=0.5))
    try:
        reader, writer = await asyncio.open_connection("127.0.0.1", port)
        started = loop.time()
        assert await asyncio.wait_for(reader.read(), 5) == b""
        assert loop.time() - started < 2.0  # not until the end of the window
        writer.close()
    finally:
        relay.cancel()
        await asyncio.gather(relay, return_exceptions=True)
        dead.close()


# --- the standby's API port ------------------------------------------------------------------------------------


@pytest.mark.asyncio
async def test_the_standby_opens_its_api_port_early_and_serves_the_waiting_connections(monkeypatch, tmp_path):
    from aiohttp import web
    from gateway.config import Platform, PlatformConfig
    from gateway.platforms import tcp_site
    from gateway import run_bootstrap
    monkeypatch.setattr(tcp_site, "_prebound", {})
    probe = socket.socket()
    probe.bind(("127.0.0.1", 0))
    port = probe.getsockname()[1]
    probe.close()
    config = GatewayConfig(restart_turn_handoff_per_turn=True)
    config.platforms[Platform.API_SERVER] = PlatformConfig(enabled=True, extra={"host": "127.0.0.1", "port": port})
    run_bootstrap._prebind_api_listener(config)
    assert tcp_site.prebound("127.0.0.1", port)
    # Another standby in this namespace cannot take the port twice; the gateway being replaced would hold it.
    assert tcp_site.prebind("127.0.0.1", port + 0) is True  # already ours

    # What the old pod relays now connects and waits; it is not refused.
    reader, writer = await asyncio.open_connection("127.0.0.1", port)
    writer.write(b"GET /health HTTP/1.1\r\nHost: x\r\nConnection: close\r\n\r\n")
    await writer.drain()
    answer = asyncio.ensure_future(reader.read())
    await asyncio.sleep(0.3)
    assert not answer.done()

    async def health(_request):
        return web.json_response({"ok": True})
    app = web.Application()
    app.router.add_get("/health", health)
    runner = web.AppRunner(app)
    await runner.setup()
    try:
        await tcp_site.start_tcp_site(runner, "127.0.0.1", port, log_tag="test")
        assert b"200 OK" in await asyncio.wait_for(answer, 5)
        assert not tcp_site.prebound("127.0.0.1", port)
    finally:
        writer.close()
        await runner.cleanup()


def test_the_standby_marker_names_its_api_port_and_the_carrier_relays_there(monkeypatch, tmp_path):
    from gateway import run_bootstrap
    from gateway.platforms import tcp_site
    import gateway.listener_relay as relay
    monkeypatch.setattr(tcp_site, "_prebound", {("0.0.0.0", 8642): object()})
    monkeypatch.setattr(relay, "standby_listener_record",
                        lambda home: {"host": "10.1.2.3", "port": 9120, "netns": "net:[2]"})
    marker = tmp_path / run_bootstrap.STANDBY_MARKER
    run_bootstrap._write_standby_marker(marker)
    record = json.loads(marker.read_text())
    assert record["api"] == {"host": "10.1.2.3", "port": 8642, "netns": "net:[2]"}
    monkeypatch.setattr(relay, "net_namespace_id", lambda: "net:[1]")
    assert successor_api_target(marker) == ("10.1.2.3", 8642)
    assert successor_target(marker) == ("10.1.2.3", 9120)


def test_without_the_key_the_standby_opens_nothing(monkeypatch):
    from gateway.config import Platform, PlatformConfig
    from gateway.platforms import tcp_site
    from gateway import run_bootstrap
    monkeypatch.setattr(tcp_site, "_prebound", {})
    config = GatewayConfig()
    config.platforms[Platform.API_SERVER] = PlatformConfig(enabled=True, extra={"host": "127.0.0.1", "port": 1})
    run_bootstrap._prebind_api_listener(config)
    assert tcp_site._prebound == {}


# --- prompts announced once ------------------------------------------------------------------------------------


def _controls():
    from gateway.session_authority import LiveSession
    from gateway.session import SessionSource
    from gateway.config import Platform
    live = LiveSession(SessionSource(platform=Platform.LOCAL, chat_id="c"), "route-c")
    seen = []
    live.event_stream.observers.add(lambda frame: seen.append(frame["params"]["type"]))
    return live, seen


def test_a_question_listed_again_under_its_id_is_announced_once():
    live, seen = _controls()
    entry = SimpleNamespace(clarify_id="q1", question="which?", choices=["a", "b"], multi_select=False,
                            event=SimpleNamespace(is_set=lambda: False))
    # The handed-over turn's question restored at startup, then asked again by the resumed turn (new generation).
    live.controls.register_clarify("c", 4, entry, timeout_s=300, background=True)
    live.controls.register_clarify("c", 5, entry, timeout_s=290)
    assert seen.count("clarify.request") == 1
    assert live.controls.pending["q1"][1]["execution_generation"] == 5  # listed under the running turn


def test_a_relayed_question_then_restored_here_is_announced_once(owner, tmp_path):
    from tests.gateway.test_restart_turn_carry import _NextAuthority
    from gateway.session_authority import LiveSession
    from tests.fixtures.legacy_seed import turn_carry_record, begin_turn_carry
    row, live, _agent = _claimed_turn(owner, "ask")
    begin_turn_carry(owner.persistence, epoch=owner.epoch, record={
        "turns": {row["admission_id"]: {"session_id": "ask", "generation": row["generation"]}}})
    nxt = _NextAuthority(owner.persistence)
    nxt.sessions["ask"] = LiveSession(live.source, live.route)
    seen = []
    nxt.sessions["ask"].event_stream.observers.add(lambda frame: seen.append(frame["params"]["type"]))
    remote = turn_carry._Remote(SimpleNamespace(), nxt, turn_carry_record(owner.persistence), tmp_path)
    prompt = {"kind": "clarify", "prompt_id": "q1", "execution_generation": row["generation"], "question": "which?",
              "choices": ["a"], "multi_select": False}
    for _ in range(2):  # the open prompt the carrier mirrors first, then the frame it published
        turn_carry._relay_one(remote, {"type": "clarify.request", "session_id": "ask", "payload": dict(prompt)})
    # The turn is handed over: its prompt leaves the relay and is listed here under the same id.
    turn_carry._clear_remote(remote, nxt.sessions["ask"], "ask")
    entry = SimpleNamespace(clarify_id="q1", question="which?", choices=["a"], multi_select=False,
                            event=SimpleNamespace(is_set=lambda: False))
    nxt.sessions["ask"].controls.register_clarify("ask", row["generation"], entry, background=True)
    assert seen.count("clarify.request") == 1


@pytest.mark.asyncio
async def test_an_api_request_between_the_restart_and_the_release_waits_and_is_served_by_the_next(monkeypatch):
    """The carry drains the API server a moment before it releases the profile: a request in between is not
    answered 503 draining but waits for the release and goes to the next gateway."""
    from aiohttp import ClientSession, web

    async def old_handler(_request):
        return web.json_response({"error": "Gateway is draining existing work; retry shortly."}, status=503)

    async def new_handler(_request):
        return web.json_response({"who": "next"})
    old_app = web.Application(middlewares=[turn_carry.api_forward_middleware()])
    old_app.router.add_get("/v1/models", old_handler)
    old_runner = web.AppRunner(old_app)
    await old_runner.setup()
    old_site = web.TCPSite(old_runner, "127.0.0.1", 0)
    await old_site.start()
    old_port = old_site._server.sockets[0].getsockname()[1]
    new_app = web.Application()
    new_app.router.add_get("/v1/models", new_handler)
    new_runner = web.AppRunner(new_app)
    await new_runner.setup()
    new_site = web.TCPSite(new_runner, "127.0.0.1", 0)
    await new_site.start()
    new_port = new_site._server.sockets[0].getsockname()[1]
    try:
        monkeypatch.setattr(turn_carry, "_carrying", True)  # the carry began; the profile is not released yet
        async with ClientSession() as http:
            pending = asyncio.ensure_future(http.get(f"http://127.0.0.1:{old_port}/v1/models"))
            await asyncio.sleep(0.3)
            assert not pending.done()
            monkeypatch.setattr(turn_carry, "_api_target", ("127.0.0.1", new_port))
            monkeypatch.setattr(turn_carry, "_released", True)
            response = await asyncio.wait_for(pending, 5)
            assert response.status == 200 and await response.json() == {"who": "next"}
            response.release()
    finally:
        await old_runner.cleanup()
        await new_runner.cleanup()
