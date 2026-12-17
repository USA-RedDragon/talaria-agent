"""``gateway.standby_relay_peers``: a warm standby serves its pod's ports by relaying to the active gateway.

A rolling update with maxUnavailable 0 stops the old pod only once the new one is ready. The new pod's gateway
is a standby until the old one exits, so it must be ready while it waits: it opens the listener's (and the API
server's) port, relays every connection byte for byte to the gateway that owns the profile, and answers health
only through it. At the takeover it stops accepting and its own listener serves the same socket.
"""
import asyncio
import json
import logging
import socket
import time
import types

import pytest

from gateway import standby_relay
from gateway.standby_relay import PROBE_HEADER, StandbyRelay


def _listening(host="127.0.0.1"):
    sock = socket.socket()
    sock.setsockopt(socket.SOL_SOCKET, socket.SO_REUSEADDR, 1)
    sock.bind((host, 0))
    sock.listen(64)
    sock.setblocking(False)
    return sock, sock.getsockname()[1]


class FakeActive:
    """An active gateway's listener: /api/health answers *health*, anything else echoes what it got."""

    def __init__(self, health=200):
        self.health = health
        self.requests = []
        self.server = None
        self.port = None

    async def start(self, port=0):
        self.server = await asyncio.start_server(self._handle, "127.0.0.1", port)
        self.port = self.server.sockets[0].getsockname()[1]
        return self

    async def _handle(self, reader, writer):
        try:
            head = await reader.readuntil(b"\r\n\r\n")
        except (asyncio.IncompleteReadError, ConnectionError):
            writer.close()
            return
        self.requests.append(head)
        path = head.split(b" ", 2)[1]
        if path == b"/api/health":
            status = {200: b"200 OK", 503: b"503 Service Unavailable"}[self.health]
            body = b'{"status":"ok"}'
        elif path == b"/stream":
            # A long-lived bidirectional stream (a WebSocket after its upgrade): echo each chunk.
            writer.write(b"HTTP/1.1 101 Switching Protocols\r\nUpgrade: websocket\r\nConnection: Upgrade\r\n\r\n")
            await writer.drain()
            while data := await reader.read(65536):
                writer.write(b"echo:" + data)
                await writer.drain()
            writer.close()
            return
        else:
            status, body = b"200 OK", b"active saw " + path
        writer.write(b"HTTP/1.1 " + status + b"\r\nContent-Length: " + str(len(body)).encode()
                     + b"\r\nConnection: close\r\n\r\n" + body)
        await writer.drain()
        writer.close()

    async def stop(self):
        self.server.close()


async def _get(port, path, headers=b"", timeout=5.0):
    reader, writer = await asyncio.open_connection("127.0.0.1", port)
    writer.write(b"GET " + path + b" HTTP/1.1\r\nHost: 127.0.0.1\r\n" + headers + b"Connection: close\r\n\r\n")
    await writer.drain()
    try:
        data = await asyncio.wait_for(reader.read(), timeout)
    finally:
        writer.close()
    status = int(data.split(b" ", 2)[1]) if data else 0
    return status, data.split(b"\r\n\r\n", 1)[-1]


def _relay(peers, listen_port, active_port, **kw):
    async def resolve():
        return list(peers)
    return StandbyRelay(resolve, health_port=listen_port, peer_ports={listen_port: active_port}, **kw)


@pytest.mark.asyncio
async def test_a_request_to_the_standby_is_served_by_the_active_gateway():
    active = await FakeActive().start()
    sock, port = _listening()
    relay = _relay(["127.0.0.1"], port, active.port)
    await relay.start({port: sock})
    try:
        status, body = await _get(port, b"/api/sessions")
        assert (status, body) == (200, b"active saw /api/sessions")
    finally:
        await relay.aclose()
        await active.stop()
        sock.close()


@pytest.mark.asyncio
async def test_a_websocket_is_relayed_both_ways():
    active = await FakeActive().start()
    sock, port = _listening()
    relay = _relay(["127.0.0.1"], port, active.port)
    await relay.start({port: sock})
    try:
        reader, writer = await asyncio.open_connection("127.0.0.1", port)
        writer.write(b"GET /stream HTTP/1.1\r\nHost: x\r\nUpgrade: websocket\r\nConnection: Upgrade\r\n\r\n")
        await writer.drain()
        assert (await asyncio.wait_for(reader.readuntil(b"\r\n\r\n"), 5)).startswith(b"HTTP/1.1 101")
        for chunk in (b"one", b"two"):
            writer.write(chunk)
            await writer.drain()
            assert await asyncio.wait_for(reader.readexactly(5 + len(chunk)), 5) == b"echo:" + chunk
        writer.close()
    finally:
        await relay.aclose()
        await active.stop()
        sock.close()


@pytest.mark.asyncio
@pytest.mark.parametrize("health", [200, 503])
async def test_health_is_the_active_gateways_answer(health):
    active = await FakeActive(health=health).start()
    sock, port = _listening()
    # Discovery accepts the active while it answers 200; a 503 active is still the only one there is.
    relay = _relay(["127.0.0.1"], port, active.port)
    relay._target_ip, relay._target_at = "127.0.0.1", time.monotonic()
    await relay.start({port: sock})
    try:
        status, _body = await _get(port, b"/api/health")
        assert status == health
    finally:
        await relay.aclose()
        await active.stop()
        sock.close()


@pytest.mark.asyncio
@pytest.mark.parametrize("path", [b"/api/health", b"/health"])
async def test_without_an_active_gateway_health_answers_503_at_once(path):
    sock, port = _listening()
    relay = _relay([], port, 1)
    await relay.start({port: sock})
    try:
        started = time.monotonic()
        status, body = await _get(port, path, timeout=1.0)
        assert status == 503
        assert json.loads(body)["status"] == "standby"
        assert time.monotonic() - started < 3.0
    finally:
        await relay.aclose()
        sock.close()


@pytest.mark.asyncio
async def test_a_standby_never_relays_another_standbys_probe():
    active = await FakeActive().start()
    sock, port = _listening()
    relay = _relay(["127.0.0.1"], port, active.port)
    await relay.start({port: sock})
    try:
        status, _body = await _get(port, b"/api/health", headers=PROBE_HEADER + b": 1\r\n")
        assert status == 503
        assert active.requests == []
    finally:
        await relay.aclose()
        await active.stop()
        sock.close()


@pytest.mark.asyncio
async def test_discovery_picks_the_peer_that_answers_200_and_skips_standbys_and_dead_ones():
    active = await FakeActive().start()
    other_standby_sock, other_port = _listening()
    other = _relay([], other_port, 1)
    await other.start({other_port: other_standby_sock})
    dead_sock, dead_port = _listening()
    dead_sock.close()
    try:
        # Each candidate is an address; the test maps them onto ports of 127.0.0.1.
        ports = {"10.0.0.1": dead_port, "10.0.0.2": other_port, "10.0.0.3": active.port}
        found = await standby_relay.find_active(list(ports), 0, dial=lambda ip, _port: ("127.0.0.1", ports[ip]))
        assert found == "10.0.0.3"
        # The probe carries the header that makes a standby refuse it.
        assert PROBE_HEADER in active.requests[-1].lower()
    finally:
        await other.aclose()
        await active.stop()
        other_standby_sock.close()


@pytest.mark.asyncio
async def test_a_request_without_an_active_gateway_yet_waits_for_one_instead_of_failing():
    sock, port = _listening()
    active = FakeActive()
    peers = []

    async def resolve():
        return list(peers)
    probe = socket.socket()
    probe.bind(("127.0.0.1", 0))
    active_port = probe.getsockname()[1]
    probe.close()
    relay = StandbyRelay(resolve, health_port=port, peer_ports={port: active_port})
    await relay.start({port: sock})
    try:
        request = asyncio.ensure_future(_get(port, b"/api/sessions"))
        await asyncio.sleep(0.4)
        assert not request.done()
        await active.start(active_port)
        peers.append("127.0.0.1")
        assert await asyncio.wait_for(request, 10) == (200, b"active saw /api/sessions")
    finally:
        await relay.aclose()
        if active.server:
            await active.stop()
        sock.close()


@pytest.mark.asyncio
async def test_takeover_keeps_the_socket_for_the_gateways_own_listener():
    active = await FakeActive().start()
    sock, port = _listening()
    relay = _relay(["127.0.0.1"], port, active.port)
    await relay.start({port: sock})
    try:
        assert (await _get(port, b"/a"))[1] == b"active saw /a"
        relay.take_over()
        # Now it waits for this gateway's own listener: neither refused nor relayed to the old gateway.
        pending = asyncio.ensure_future(_get(port, b"/b"))
        await asyncio.sleep(0.3)
        assert not pending.done()
        relay.serving(port)
        own = FakeActive()
        own.server = await asyncio.start_server(
            lambda r, w: _answer(r, w, b"own"), sock=sock)
        assert await asyncio.wait_for(pending, 5) == (200, b"own")
        relayed = [r.split(b" ")[1] for r in active.requests if PROBE_HEADER not in r.lower()]
        assert relayed == [b"/a"]
        own.server.close()
    finally:
        await relay.aclose()
        await active.stop()


async def _answer(reader, writer, body):
    await reader.readuntil(b"\r\n\r\n")
    writer.write(b"HTTP/1.1 200 OK\r\nContent-Length: %d\r\nConnection: close\r\n\r\n%s" % (len(body), body))
    await writer.drain()
    writer.close()


@pytest.mark.asyncio
async def test_once_the_owner_let_go_a_connection_goes_to_this_gateway_not_back_to_the_old_one():
    """The old gateway relays to the standby once it released the profile; relaying that back would loop."""
    active = await FakeActive().start()
    sock, port = _listening()
    gone = [False]
    relay = _relay(["127.0.0.1"], port, active.port, owner_gone=lambda: gone[0], local_host="127.0.0.1")
    await relay.start({port: sock})
    try:
        gone[0] = True
        pending = asyncio.ensure_future(_get(port, b"/c"))
        await asyncio.sleep(0.3)
        assert not pending.done()
        relay.serving(port)
        assert relay.accepting is False
        own_server = await asyncio.start_server(lambda r, w: _answer(r, w, b"own"), sock=sock)
        assert await asyncio.wait_for(pending, 5) == (200, b"own")
        assert active.requests == []
        own_server.close()
    finally:
        await relay.aclose()
        await active.stop()


@pytest.mark.asyncio
@pytest.mark.parametrize("path", [b"/api/health", b"/health"])
async def test_between_the_takeover_and_its_own_listener_health_answers_at_once(path):
    """The gateway that took the profile over needs a second or two before its listener serves; a health probe
    with a 1 s timeout must not fail meanwhile. Health answers 200 at once; every other request waits for the
    listener and is served by it."""
    active = await FakeActive().start()
    sock, port = _listening()
    relay = _relay(["127.0.0.1"], port, active.port, local_host="127.0.0.1")
    await relay.start({port: sock})
    try:
        relay.take_over()
        started = time.monotonic()
        status, body = await _get(port, path, timeout=1.0)
        assert status == 200 and json.loads(body)["status"] == "taking_over"
        assert time.monotonic() - started < 0.5
        pending = asyncio.ensure_future(_get(port, b"/d"))
        await asyncio.sleep(0.3)
        assert not pending.done()
        relay.serving(port)
        own = await asyncio.start_server(lambda r, w: _answer(r, w, b"own"), sock=sock)
        assert await asyncio.wait_for(pending, 5) == (200, b"own")
        assert all(b"/d" not in r for r in active.requests)
        own.close()
    finally:
        await relay.aclose()
        await active.stop()


@pytest.mark.asyncio
async def test_takeover_answers_api_liveness_while_both_ports_wait_for_recovery(monkeypatch):
    """The supervisor probes /health on the API port, not the readiness listener.
    After release the old pod also forwards here, and the standby marker has gone.
    Neither probe can wait for recovery; normal API traffic still must.
    """
    web, web_port = _listening()
    api, api_port = _listening()
    relay = _relay([], web_port, 1)
    await relay.start({web_port: web, api_port: api})
    try:
        relay.take_over()
        for port, path in ((web_port, b"/api/health"), (api_port, b"/health")):
            code, body = await _get(port, path, timeout=1.0)
            assert code == 200 and json.loads(body)["status"] == "taking_over"
        # Non-probes arriving via the carrier and directly at the successor
        # must still reach the real API server, not receive a synthetic 200.
        from gateway.listener_relay import relay_api_listener
        old, old_port = _listening()
        stop = asyncio.Event()
        carrier = asyncio.create_task(relay_api_listener(
            old, ("127.0.0.1", api_port), stop, connect_timeout=2, drain_seconds=1))
        try:
            pending = [asyncio.create_task(_get(p, b"/v1/models")) for p in (old_port, api_port)]
            # Both requests are held at the standby while recovery finishes.
            async with asyncio.timeout(2):
                while len(relay._tasks) < 2:
                    await asyncio.sleep(0.01)
            assert not any(task.done() for task in pending)
            # A stuck takeover must not make either probe succeed forever.
            monkeypatch.setattr(standby_relay, "TAKEOVER_HEALTH_S", 0)
            assert (await _get(api_port, b"/health", timeout=1.0))[0] == 503
            relay.serving(api_port)
            async with await asyncio.start_server(lambda r, w: _answer(r, w, b"own"), sock=api):
                assert await asyncio.gather(*pending) == [(200, b"own"), (200, b"own")]
        finally:
            stop.set()
            await carrier
            await asyncio.gather(*pending, return_exceptions=True)
    finally:
        await relay.aclose()
        web.close()
        api.close()


@pytest.mark.asyncio
async def test_a_connection_the_active_gateway_relays_here_is_never_relayed_back():
    """The gateway being replaced stops serving and relays its listener here before it lets go of the profile. A
    standby that relayed such a connection back to it made a loop until the client's timeout (a failed health
    probe at every restart). A connection from the active gateway's own address means it stopped serving: health
    answers at once, anything else waits for this gateway's own listener."""
    active = FakeActive()
    active.server = await asyncio.start_server(active._handle, "127.0.0.2", 0)
    active.port = active.server.sockets[0].getsockname()[1]
    sock, port = _listening()
    relay = _relay(["127.0.0.2"], port, active.port, local_host="127.0.0.1")
    relay._target_ip, relay._target_at = "127.0.0.2", time.monotonic()
    await relay.start({port: sock})
    try:
        # The active gateway's listener relays a probe here: it arrives from the active gateway's address.
        started = time.monotonic()
        reader, writer = await asyncio.open_connection("127.0.0.1", port, local_addr=("127.0.0.2", 0))
        writer.write(b"GET /api/health HTTP/1.1\r\nHost: x\r\nConnection: close\r\n\r\n")
        await writer.drain()
        data = await asyncio.wait_for(reader.read(), 1.0)
        writer.close()
        status, body = int(data.split(b" ", 2)[1]), data.split(b"\r\n\r\n", 1)[-1]
        assert status == 200 and json.loads(body)["status"] == "taking_over"
        assert time.monotonic() - started < 0.5
        assert all(PROBE_HEADER in r.lower() for r in active.requests)
        pending = asyncio.ensure_future(_get(port, b"/e"))
        await asyncio.sleep(0.3)
        assert not pending.done()
        relay.serving(port)
        own = await asyncio.start_server(lambda r, w: _answer(r, w, b"own"), sock=sock)
        assert await asyncio.wait_for(pending, 5) == (200, b"own")
        own.close()
    finally:
        await relay.aclose()
        await active.stop()


@pytest.mark.asyncio
async def test_a_takeover_whose_listener_never_comes_stops_answering_health(monkeypatch):
    monkeypatch.setattr(standby_relay, "TAKEOVER_HEALTH_S", 0.2)
    sock, port = _listening()
    relay = _relay([], port, 1, local_host="127.0.0.1")
    await relay.start({port: sock})
    try:
        relay.take_over()
        await asyncio.sleep(0.3)
        status, _body = await _get(port, b"/api/health", timeout=2.0)
        assert status == 503
    finally:
        await relay.aclose()
        sock.close()


def test_the_listener_taking_its_socket_ends_the_relay_on_that_port():
    seen = []
    fake = types.SimpleNamespace(serving=seen.append)
    standby_relay._relays.append(fake)
    sock, port = _listening()
    standby_relay._listeners[("127.0.0.1", port)] = sock
    try:
        assert standby_relay.take_listener_socket("127.0.0.1", port) is sock
        assert seen == [port]
    finally:
        standby_relay._relays.remove(fake)
        sock.close()


def test_the_api_server_taking_its_socket_ends_the_relay_on_that_port():
    from gateway.platforms import tcp_site
    seen = []
    fake = types.SimpleNamespace(serving=seen.append)
    standby_relay._relays.append(fake)
    sock, port = _listening()
    tcp_site._prebound[("127.0.0.1", port)] = sock
    try:
        assert tcp_site.take_prebound("127.0.0.1", port) is sock
        assert seen == [port]
    finally:
        standby_relay._relays.remove(fake)
        sock.close()


def test_local_addresses_are_never_peers():
    assert standby_relay.is_local_address("127.0.0.1")
    assert not standby_relay.is_local_address("192.0.2.1")  # TEST-NET-1, never assigned here


@pytest.mark.asyncio
async def test_dns_peers_leave_out_this_pods_own_addresses(monkeypatch):
    async def getaddrinfo(host, port, **kw):
        assert host == "hermes-peers"
        return [(socket.AF_INET, socket.SOCK_STREAM, 6, "", (ip, 0)) for ip in ("127.0.0.1", "192.0.2.7")]
    monkeypatch.setattr(asyncio.get_running_loop(), "getaddrinfo", getaddrinfo)
    assert await standby_relay.dns_peers(["hermes-peers"])() == ["192.0.2.7"]


# --- configuration and boot -----------------------------------------------------------------------------------


def test_peers_key_reads_a_name_or_a_list():
    from gateway.config import GatewayConfig
    assert GatewayConfig().standby_relay_peers == []
    assert GatewayConfig.from_dict({"gateway": {"standby_relay_peers": "hermes-peers"}}).standby_relay_peers == [
        "hermes-peers"]
    assert GatewayConfig.from_dict({"standby_relay_peers": ["a", " b ", ""]}).standby_relay_peers == ["a", "b"]


# The shape in a deployed config.yaml: one name, fully qualified (trailing dot), nested under gateway:.
_DEPLOYED_PEERS = "hermes-kittykat-peers.hermes-kittykat.svc.cluster.local."


def test_config_yaml_peers_reach_the_runner_config(tmp_path, monkeypatch):
    from gateway.config import load_gateway_config
    monkeypatch.setenv("HERMES_HOME", str(tmp_path))
    (tmp_path / "config.yaml").write_text(
        f"gateway:\n  runtime_lock_wait_seconds: 840\n  standby_relay_peers: {_DEPLOYED_PEERS}\n", encoding="utf-8")
    assert load_gateway_config().standby_relay_peers == [_DEPLOYED_PEERS]


def test_every_restart_and_standby_key_is_bridged_from_config_yaml():
    """The loader builds the runner config flat; a nested gateway.<key> it does not bridge is silently dropped."""
    from gateway.config import GatewayConfig
    from gateway.config_loader import _TOPLEVEL_BRIDGE
    bridged = {entry[0] for entry in _TOPLEVEL_BRIDGE}
    prefixes = ("restart_", "standby_", "runtime_lock_", "listener_", "sigterm_")
    assert [name for name in GatewayConfig._SCALAR_DICT_FIELDS
            if name.startswith(prefixes) and name not in bridged] == []


@pytest.fixture
def home(tmp_path, monkeypatch):
    from gateway import run_bootstrap
    home = tmp_path / "home"
    home.mkdir()
    monkeypatch.setenv("HERMES_HOME", str(home))
    monkeypatch.setattr("gateway.run.get_hermes_home", lambda: home)
    monkeypatch.setattr(run_bootstrap, "_prewarm_before_runtime_lock", lambda config=None: None)
    monkeypatch.setattr(run_bootstrap, "_host_lock_held_by_predecessor", lambda _home: False)
    yield home
    from gateway.runtime_ownership import process_ownership
    process_ownership.close()
    standby_relay.close_listener_sockets()


@pytest.mark.platforms("linux")
@pytest.mark.asyncio
async def test_waiting_standby_relays_its_listener_and_hands_the_socket_to_its_own_listener(home, monkeypatch):
    from gateway import run_bootstrap
    from gateway.config import GatewayConfig
    from gateway.runtime_ownership import ProfileOwnership, process_ownership
    active = await FakeActive().start()
    probe = socket.socket()
    probe.bind(("127.0.0.1", 0))
    port = probe.getsockname()[1]
    probe.close()
    monkeypatch.setattr("gateway.webapp_listener.listener_plan", lambda _home: ("127.0.0.1", port, None, None))

    async def resolve():
        return ["127.0.0.1"]
    monkeypatch.setattr(standby_relay, "dns_peers", lambda names: resolve)
    monkeypatch.setattr(standby_relay, "peer_port", lambda own_port: active.port if own_port == port else own_port)
    owner = ProfileOwnership()
    owner.reserve([home])
    config = GatewayConfig(runtime_lock_wait_seconds=30, standby_relay_peers=["hermes-peers"])
    waiter = asyncio.create_task(run_bootstrap._start_gateway_wait_for_runtime_lock([], 30, config))
    try:
        for _ in range(100):
            if (home / "gateway.standby").exists():
                break
            await asyncio.sleep(0.02)
        # Ready while it waits: the probe is the active gateway's answer.
        assert (await _get(port, b"/api/health"))[0] == 200
        assert (await _get(port, b"/x"))[1] == b"active saw /x"
        owner.close()
        await asyncio.wait_for(waiter, 5)
        assert process_ownership.owns(home)
        sock = standby_relay.take_listener_socket("127.0.0.1", port)
        assert sock is not None
        pending = asyncio.ensure_future(_get(port, b"/y"))
        await asyncio.sleep(0.2)
        assert not pending.done()
        own = await asyncio.start_server(lambda r, w: _answer(r, w, b"own"), sock=sock)
        assert await asyncio.wait_for(pending, 5) == (200, b"own")
        own.close()
    finally:
        waiter.cancel()
        await asyncio.gather(waiter, return_exceptions=True)
        owner.close()
        await active.stop()


@pytest.mark.platforms("linux")
@pytest.mark.asyncio
async def test_a_standby_booted_from_config_yaml_is_ready_through_the_relay(home, monkeypatch):
    """The deployed path: the runner config comes from config.yaml, not from a GatewayConfig built in code."""
    from gateway import run_bootstrap
    from gateway.config import load_gateway_config
    from gateway.runtime_ownership import ProfileOwnership
    active = await FakeActive().start()
    probe = socket.socket()
    probe.bind(("127.0.0.1", 0))
    port = probe.getsockname()[1]
    probe.close()
    monkeypatch.setattr("gateway.webapp_listener.listener_plan", lambda _home: ("127.0.0.1", port, None, None))
    seen = []

    def peers(names):
        seen.append(list(names))

        async def resolve():
            return ["127.0.0.1"]
        return resolve
    monkeypatch.setattr(standby_relay, "dns_peers", peers)
    monkeypatch.setattr(standby_relay, "peer_port", lambda own_port: active.port if own_port == port else own_port)
    (home / "config.yaml").write_text(
        f"gateway:\n  runtime_lock_wait_seconds: 30\n  standby_relay_peers: {_DEPLOYED_PEERS}\n", encoding="utf-8")
    config = load_gateway_config()
    owner = ProfileOwnership()
    owner.reserve([home])
    waiter = asyncio.create_task(run_bootstrap._start_gateway_wait_for_runtime_lock([], 30, config))
    try:
        for _ in range(100):
            if (home / "gateway.standby").exists():
                break
            await asyncio.sleep(0.02)
        assert seen == [[_DEPLOYED_PEERS]]
        assert (await _get(port, b"/api/health"))[0] == 200
    finally:
        waiter.cancel()
        await asyncio.gather(waiter, return_exceptions=True)
        owner.close()
        await active.stop()


@pytest.mark.asyncio
async def test_the_relay_says_why_it_is_off_without_peers(home, caplog):
    from gateway import run_bootstrap
    from gateway.config import GatewayConfig
    with caplog.at_level(logging.INFO, logger=run_bootstrap.logger.name):
        assert await run_bootstrap._start_standby_relay(GatewayConfig(runtime_lock_wait_seconds=30), home) is None
    assert any(r.levelno >= logging.INFO and "standby_relay_peers" in r.getMessage() for r in caplog.records)


@pytest.mark.asyncio
async def test_the_relay_says_why_without_a_listener_address(home, monkeypatch, caplog):
    from gateway import run_bootstrap
    from gateway.config import GatewayConfig

    def broken(_home):
        raise RuntimeError("no plan")
    monkeypatch.setattr("gateway.webapp_listener.listener_plan", broken)
    with caplog.at_level(logging.INFO, logger=run_bootstrap.logger.name):
        assert await run_bootstrap._start_standby_relay(GatewayConfig(standby_relay_peers=["p"]), home) is None
    assert any(r.levelno >= logging.WARNING and "no plan" in (r.getMessage() + str(r.exc_info)) for r in caplog.records)


@pytest.mark.asyncio
async def test_the_relay_says_why_without_a_listener_port(home, monkeypatch, caplog):
    from gateway import run_bootstrap
    from gateway.config import GatewayConfig
    monkeypatch.setattr("gateway.webapp_listener.listener_plan", lambda _home: ("127.0.0.1", 0, None, "off"))
    with caplog.at_level(logging.INFO, logger=run_bootstrap.logger.name):
        assert await run_bootstrap._start_standby_relay(GatewayConfig(standby_relay_peers=["p"]), home) is None
    assert any(r.levelno >= logging.INFO and "Standby relay" in r.getMessage() and "off" in r.getMessage()
               for r in caplog.records)


@pytest.mark.platforms("linux")
@pytest.mark.asyncio
async def test_without_the_key_the_standby_opens_no_listener(home, monkeypatch):
    from gateway import run_bootstrap
    from gateway.config import GatewayConfig
    from gateway.runtime_ownership import ProfileOwnership
    monkeypatch.setattr("gateway.webapp_listener.listener_plan", lambda _home: ("127.0.0.1", 1, None, None))
    owner = ProfileOwnership()
    owner.reserve([home])
    waiter = asyncio.create_task(run_bootstrap._start_gateway_wait_for_runtime_lock(
        [], 30, GatewayConfig(runtime_lock_wait_seconds=30)))
    try:
        await asyncio.sleep(0.2)
        assert standby_relay.take_listener_socket("127.0.0.1", 1) is None
        owner.close()
        await asyncio.wait_for(waiter, 5)
    finally:
        owner.close()


@pytest.mark.platforms("linux")
@pytest.mark.asyncio
async def test_a_standby_that_gives_up_closes_the_port(home, monkeypatch):
    from gateway import run_bootstrap
    from gateway.config import GatewayConfig
    from gateway.runtime_ownership import ProfileOwnership
    probe = socket.socket()
    probe.bind(("127.0.0.1", 0))
    port = probe.getsockname()[1]
    probe.close()
    monkeypatch.setattr("gateway.webapp_listener.listener_plan", lambda _home: ("127.0.0.1", port, None, None))

    async def resolve():
        return []
    monkeypatch.setattr(standby_relay, "dns_peers", lambda names: resolve)
    owner = ProfileOwnership()
    owner.reserve([home])
    try:
        assert await run_bootstrap._start_gateway_wait_for_runtime_lock(
            [], 0.5, GatewayConfig(runtime_lock_wait_seconds=0.5, standby_relay_peers=["p"])) is None
        assert standby_relay.take_listener_socket("127.0.0.1", port) is None
        with pytest.raises(OSError):
            await asyncio.open_connection("127.0.0.1", port)
    finally:
        owner.close()


@pytest.mark.asyncio
async def test_the_gateway_listener_serves_the_socket_the_standby_opened(tmp_path, monkeypatch):
    from gateway.config import GatewayConfig
    from gateway.run import GatewayRunner
    from gateway.run_api import start_gateway_api, stop_gateway_api
    sock, port = _listening()
    standby_relay._listeners[("127.0.0.1", port)] = sock
    runner = GatewayRunner(GatewayConfig(sessions_dir=tmp_path / "gateway-sessions"))
    handle = await start_gateway_api(runner, host="127.0.0.1", port=port)
    try:
        assert handle.socket is sock
        assert ("127.0.0.1", port) not in standby_relay._listeners
        status, _body = await _get(port, b"/api/health")
        assert status in (200, 503)
    finally:
        await stop_gateway_api(handle)
