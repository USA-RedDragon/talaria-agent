"""gateway.restart_listener_relay_seconds: after a restart stop released the profile, the listener
relays each connection to the standby that takes over instead of closing."""
import asyncio
import json
import socket
from types import SimpleNamespace

import pytest

from gateway import listener_relay
from gateway.config import GatewayConfig, load_gateway_config
from gateway.drain_control import HANDOVER_HEALTH
from gateway.listener_relay import relay_listener, standby_listener_record, successor_target
from gateway.run_api import relay_gateway_api


def test_off_by_default():
    assert GatewayConfig().restart_listener_relay_seconds == 0.0
    assert GatewayConfig.from_dict({}).restart_listener_relay_seconds == 0.0
    cfg = GatewayConfig.from_dict({"gateway": {"restart_listener_relay_seconds": 15}})
    assert cfg.restart_listener_relay_seconds == 15.0
    assert GatewayConfig.from_dict({"gateway": {"restart_listener_relay_seconds": 9999}}).restart_listener_relay_seconds == 0.0


def test_config_yaml_key_reaches_the_runner_config(tmp_path, monkeypatch):
    monkeypatch.setenv("HERMES_HOME", str(tmp_path))
    (tmp_path / "config.yaml").write_text("gateway:\n  restart_listener_relay_seconds: 15\n", encoding="utf-8")
    assert load_gateway_config().restart_listener_relay_seconds == 15.0


def _plan(monkeypatch, host, port, netns="net:[1]"):
    monkeypatch.setattr("gateway.webapp_listener.listener_plan", lambda home: (host, port, None, None))
    monkeypatch.setattr(listener_relay, "net_namespace_id", lambda: netns)


def test_a_standby_publishes_its_host_address_for_a_wildcard_bind(monkeypatch, tmp_path):
    _plan(monkeypatch, "0.0.0.0", 9120)
    monkeypatch.setattr(socket, "gethostname", lambda: "pod-b")
    monkeypatch.setattr(socket, "gethostbyname", lambda name: {"pod-b": "10.1.2.3"}[name])
    assert standby_listener_record(tmp_path) == {"host": "10.1.2.3", "port": 9120, "netns": "net:[1]"}


def test_a_standby_publishes_a_specific_bind_as_it_is(monkeypatch, tmp_path):
    _plan(monkeypatch, "10.9.8.7", 9120)
    assert standby_listener_record(tmp_path) == {"host": "10.9.8.7", "port": 9120, "netns": "net:[1]"}


@pytest.mark.parametrize("port, netns", [(0, "net:[1]"), (9120, None)])
def test_a_standby_publishes_nothing_for_an_ephemeral_port_or_an_unknown_namespace(monkeypatch, tmp_path, port, netns):
    _plan(monkeypatch, "127.0.0.1", port, netns)
    assert standby_listener_record(tmp_path) is None


def _marker(tmp_path, listener):
    path = tmp_path / "gateway.standby"
    path.write_text(json.dumps({"pid": 7, **({"listener": listener} if listener is not None else {})}), encoding="utf-8")
    return path


def test_successor_target_is_a_standby_in_another_network_namespace(monkeypatch, tmp_path):
    monkeypatch.setattr(listener_relay, "net_namespace_id", lambda: "net:[1]")
    assert successor_target(_marker(tmp_path, {"host": "10.1.2.3", "port": 9120, "netns": "net:[2]"})) == ("10.1.2.3", 9120)
    # One in this namespace could not bind the port this listener holds; loopback is this namespace's own.
    assert successor_target(_marker(tmp_path, {"host": "10.1.2.3", "port": 9120, "netns": "net:[1]"})) is None
    assert successor_target(_marker(tmp_path, {"host": "127.0.0.1", "port": 9120, "netns": "net:[2]"})) is None
    assert successor_target(_marker(tmp_path, {"host": "pod-b", "port": 9120, "netns": "net:[2]"})) is None
    assert successor_target(_marker(tmp_path, None)) is None
    assert successor_target(tmp_path / "missing") is None


def _listening_socket():
    sock = socket.socket(socket.AF_INET, socket.SOCK_STREAM)
    sock.bind(("127.0.0.1", 0))
    sock.listen(16)
    sock.setblocking(False)
    return sock


def _free_port():
    with socket.socket() as probe:
        probe.bind(("127.0.0.1", 0))
        return probe.getsockname()[1]


async def _exchange(port, payload=b"GET /api/health HTTP/1.0\r\n\r\n"):
    reader, writer = await asyncio.open_connection("127.0.0.1", port)
    writer.write(payload)
    await writer.drain()
    try:
        return await reader.read()
    finally:
        writer.close()


async def _successor(port, reply=b"HTTP/1.0 200 OK\r\n\r\nok"):
    async def answer(reader, writer):
        await reader.readuntil(b"\r\n\r\n")
        writer.write(reply)
        await writer.drain()
        writer.close()
    return await asyncio.start_server(answer, "127.0.0.1", port)


@pytest.mark.asyncio
async def test_the_relay_holds_a_client_until_the_successor_listens():
    old = _listening_socket()
    port = old.getsockname()[1]
    target_port = _free_port()
    relay = asyncio.ensure_future(relay_listener(old, ("127.0.0.1", target_port), 1.0))
    client = asyncio.ensure_future(_exchange(port))
    await asyncio.sleep(0.3)  # refused by the successor's port all this time
    assert not client.done()
    successor = await _successor(target_port)
    try:
        assert await asyncio.wait_for(client, 3) == b"HTTP/1.0 200 OK\r\n\r\nok"
        assert await asyncio.wait_for(relay, 8) == (1, 0)
    finally:
        successor.close()
    with pytest.raises(OSError):
        await _exchange(port)  # the window is over: the listener is closed


@pytest.mark.asyncio
async def test_a_connection_waiting_in_the_backlog_is_relayed(monkeypatch):
    old = _listening_socket()
    port = old.getsockname()[1]
    target_port = _free_port()
    successor = await _successor(target_port)
    try:
        client = asyncio.ensure_future(_exchange(port))
        await asyncio.sleep(0.1)  # connected into the backlog before anything accepts
        relay = asyncio.ensure_future(relay_listener(old, ("127.0.0.1", target_port), 0.3))
        assert await asyncio.wait_for(client, 3) == b"HTTP/1.0 200 OK\r\n\r\nok"
        assert await asyncio.wait_for(relay, 8) == (1, 0)
    finally:
        successor.close()


@pytest.mark.asyncio
async def test_a_successor_that_never_listens_ends_the_client_after_the_window(monkeypatch):
    monkeypatch.setattr(listener_relay, "DRAIN_S", 0.2)
    old = _listening_socket()
    port = old.getsockname()[1]
    relay = asyncio.ensure_future(relay_listener(old, ("127.0.0.1", _free_port()), 0.2))
    assert await asyncio.wait_for(_exchange(port), 3) == b""
    assert await asyncio.wait_for(relay, 3) == (0, 1)


@pytest.mark.asyncio
async def test_relay_gateway_api_stops_the_server_and_keeps_the_socket_accepting():
    sock = _listening_socket()
    port = sock.getsockname()[1]
    target_port = _free_port()
    successor = await _successor(target_port)

    async def serve():  # what the listener task does on should_exit: it closes its own socket
        while not handle.server.should_exit:
            await asyncio.sleep(0.01)
        sock.close()

    handle = SimpleNamespace(server=SimpleNamespace(should_exit=False), socket=sock)
    handle.task = asyncio.ensure_future(serve())
    try:
        relay = asyncio.ensure_future(relay_gateway_api(handle, ("127.0.0.1", target_port), 0.5))
        assert await asyncio.wait_for(_exchange(port), 3) == b"HTTP/1.0 200 OK\r\n\r\nok"
        assert handle.server.should_exit and sock.fileno() == -1
        assert await asyncio.wait_for(relay, 8) == (1, 0)
    finally:
        successor.close()


def _handover_runner(seconds):
    from gateway.run import GatewayRunner
    runner = object.__new__(GatewayRunner)
    runner.config = GatewayConfig(restart_listener_handover=True, restart_listener_relay_seconds=seconds)
    runner._listener_handover = HANDOVER_HEALTH
    runner.session_api = SimpleNamespace()
    return runner


@pytest.mark.asyncio
@pytest.mark.parametrize("seconds, relay_to, relayed", [(15, ("10.1.2.3", 9120), True), (15, None, False),
                                                         (0, ("10.1.2.3", 9120), False)])
async def test_stop_handover_listener_relays_only_with_a_target_and_the_key(monkeypatch, seconds, relay_to, relayed):
    from gateway.run import GatewayRunner
    calls = []

    async def fake_relay(handle, target, window, keep_connections=False):
        calls.append(("relay", target, window))
        return 1, 0

    async def fake_stop(handle):
        calls.append(("stop",))

    monkeypatch.setattr("gateway.run_api.relay_gateway_api", fake_relay)
    monkeypatch.setattr("gateway.run_api.stop_gateway_api", fake_stop)
    runner = _handover_runner(seconds)
    await GatewayRunner.stop_handover_listener(runner, relay_to)
    assert calls == ([("relay", relay_to, float(seconds))] if relayed else [("stop",)])
    assert runner._listener_handover is None


@pytest.mark.parametrize("seconds, stage, expected", [(15, HANDOVER_HEALTH, ("10.1.2.3", 9120)),
                                                      (0, HANDOVER_HEALTH, None), (15, None, None)])
def test_the_relay_target_is_read_only_with_the_key_on_a_handover(monkeypatch, tmp_path, seconds, stage, expected):
    from gateway.run_bootstrap import STANDBY_MARKER, _listener_relay_target
    monkeypatch.setenv("HERMES_HOME", str(tmp_path))
    monkeypatch.setattr(listener_relay, "net_namespace_id", lambda: "net:[1]")
    _marker(tmp_path, {"host": "10.1.2.3", "port": 9120, "netns": "net:[2]"}).rename(tmp_path / STANDBY_MARKER)
    runner = _handover_runner(seconds)
    runner._listener_handover = stage
    assert _listener_relay_target(runner) == expected


def test_the_standby_marker_names_the_listener(monkeypatch, tmp_path):
    from gateway.run_bootstrap import _write_standby_marker
    monkeypatch.setattr(listener_relay, "standby_listener_record",
                        lambda home: {"host": "10.1.2.3", "port": 9120, "netns": "net:[2]"} if home == tmp_path else None)
    _write_standby_marker(tmp_path / "gateway.standby")
    record = json.loads((tmp_path / "gateway.standby").read_text(encoding="utf-8"))
    assert record["listener"] == {"host": "10.1.2.3", "port": 9120, "netns": "net:[2]"} and record["since"] > 0
