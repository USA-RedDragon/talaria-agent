"""``gateway.standby_relay_peers``: a warm standby serves its pod's ports by relaying to the active gateway.

A rolling update with maxUnavailable 0 stops the old pod only once the new pod is ready, and the new pod's
gateway is a standby (``gateway.runtime_lock_wait_seconds``) until the old one exits. A standby that opened no
port could never be ready, and one that answered from its own state would serve a profile it does not own.

So once warm, the standby opens the gateway listener's port (and the API server's) and relays every connection
there, byte for byte, to the gateway that owns the profile: requests, WebSockets, approvals and steering all
reach the active gateway exactly as if the client had dialed it. Health is the active gateway's own answer, so
the pod is ready only while it is warm and the active gateway answers. Nothing on the shared volume names the
active gateway's address (an older active gateway publishes none), so the standby finds it among the addresses
of the names in ``gateway.standby_relay_peers`` (a headless Service of the pods that are ready), leaving out its
own: the one whose health answers 200 to a probe that a standby refuses. At the takeover the standby stops
accepting; the listening sockets stay open, connections wait in their backlog, and the gateway's own listener
and API server serve the same sockets once they are up. Relayed connections that are open then keep going to
the old gateway, which ends them as it ends its own.
"""
from __future__ import annotations

import asyncio
import functools
import json
import logging
import socket
import time
from typing import Awaitable, Callable, Optional

logger = logging.getLogger(__name__)

# A standby answers 503 to a request with this header instead of relaying it: the probe that tells the active
# gateway from another standby (which would relay it, possibly back to the prober).
PROBE_HEADER = b"x-hermes-standby-probe"
HEALTH_PATH = b"/api/health"
# A request that finds no active gateway waits this long for one (or for the takeover) before it gets 503.
HOLD_S = 30.0
# After the takeover, health answers 200 at once for at most this long while this gateway's own listener comes
# up (a second or two; a probe with a 1 s timeout must not fail meanwhile). Past it, a listener that never came
# is reported: 503.
TAKEOVER_HEALTH_S = 30.0
# In one network namespace every client and the active gateway reach a standby from this address: it tells nothing.
_SHARED_LOOPBACK = ("127.0.0.1", "::1")
_TAKING_OVER_BODY = json.dumps({"status": "taking_over", "detail": "this gateway owns the profile; its listener is starting"})
# The active gateway's address is probed again after this long, so a stop or a move is noticed.
TARGET_TTL_S = 5.0
PROBE_TIMEOUT_S = 2.0
CONNECT_TIMEOUT_S = 2.0
RETRY_S = 0.1
_HEAD_LIMIT = 65536
_WILDCARD_HOSTS = {"", "0.0.0.0", "::"}
_STANDBY_BODY = json.dumps({"status": "standby", "detail": "this gateway is a standby and reached no active gateway"})

# Listening sockets a standby opened for the gateway listener, by ``(host, port)``: the listener serves them
# once it took over (``gateway.run_api.start_gateway_api``).
_listeners: dict[tuple[str, int], socket.socket] = {}
# The relays of this process: their connections run on after the takeover, until each ends.
_relays: list[StandbyRelay] = []


def open_listener_socket(host: str, port: int) -> Optional[socket.socket]:
    """Open the gateway listener's listening socket now, with the options the listener gives it; None when
    the address is taken (the active gateway holds it in this network namespace) or cannot be bound."""
    from gateway.run_api import _listener_socket
    key = (host or "", int(port))
    if key in _listeners:
        return _listeners[key]
    try:
        family, kind, proto, _, address = socket.getaddrinfo(host or None, port, type=socket.SOCK_STREAM,
                                                             flags=socket.AI_PASSIVE)[0]
        sock = _listener_socket(family, kind, proto, port,
                                dual_stack=family == socket.AF_INET6 and address[0] == "::")
    except OSError:
        return None
    try:
        sock.bind(address)
        sock.listen(2048)  # uvicorn's default backlog
    except OSError:
        sock.close()
        return None
    sock.setblocking(False)
    _listeners[key] = sock
    return sock


def take_listener_socket(host: Optional[str], port: int) -> Optional[socket.socket]:
    """The listening socket a standby opened on ``host:port``, for the listener to serve; None without one. The
    relay stops accepting on it here: the listener answers what arrives from now on."""
    sock = _listeners.pop((host or "", int(port)), None)
    if sock is not None:
        listener_serving(port)
    return sock


def listener_serving(port: int) -> None:
    """This gateway's own server now serves *port*: every relay of this process stops accepting on it."""
    for relay in _relays:
        relay.serving(int(port))


def close_listener_sockets() -> None:
    """Close the listening sockets no listener took (a standby that gave up, or a listener that fell back)."""
    while _listeners:
        _key, sock = _listeners.popitem()
        try:
            sock.close()
        except OSError:
            pass


def dial_host(host: Optional[str]) -> str:
    """The address this process dials to reach its own socket bound to *host*."""
    return "127.0.0.1" if (host or "") in _WILDCARD_HOSTS else str(host)


def peer_port(own_port: int) -> int:
    """The port of the active gateway that a connection to *own_port* goes to: the pods run the same config."""
    return own_port


def is_local_address(ip: str) -> bool:
    """True when *ip* is an address of this network namespace (binding to it works)."""
    try:
        family = socket.AF_INET6 if ":" in ip else socket.AF_INET
        with socket.socket(family, socket.SOCK_STREAM) as probe:
            probe.bind((ip, 0))
        return True
    except OSError:
        return False


def dns_peers(names) -> Callable[[], Awaitable[list[str]]]:
    """A resolver of the addresses that *names* (a headless Service of the pods) resolve to, without this pod's."""
    names = [str(name) for name in names if str(name).strip()]

    async def resolve() -> list[str]:
        loop = asyncio.get_running_loop()
        found: list[str] = []
        for name in names:
            try:
                infos = await asyncio.wait_for(loop.getaddrinfo(name, None, type=socket.SOCK_STREAM), PROBE_TIMEOUT_S)
            except (OSError, TimeoutError, UnicodeError):
                logger.debug("Standby relay peers %s do not resolve", name, exc_info=True)
                continue
            for info in infos:
                ip = str(info[4][0])
                if ip not in found and not is_local_address(ip):
                    found.append(ip)
        return found
    return resolve


async def _answers_ready(host: str, port: int, timeout: float) -> bool:
    """True when ``host:port`` answers the standby's health probe with 200: an active gateway, not a standby."""
    writer = None
    try:
        reader, writer = await asyncio.wait_for(asyncio.open_connection(host, port), timeout)
        authority = f"[{host}]:{port}" if ":" in host else f"{host}:{port}"
        writer.write(b"GET " + HEALTH_PATH + b" HTTP/1.1\r\nHost: " + authority.encode() + b"\r\n"
                     + PROBE_HEADER + b": 1\r\nConnection: close\r\n\r\n")
        await writer.drain()
        status = await asyncio.wait_for(reader.readline(), timeout)
        parts = status.split()
        return len(parts) > 1 and parts[1] == b"200"
    except (OSError, TimeoutError, asyncio.IncompleteReadError, ValueError):
        return False
    finally:
        if writer is not None:
            writer.close()


async def find_active(candidates, port: int, *, dial=None, timeout: float = PROBE_TIMEOUT_S) -> Optional[str]:
    """The first of *candidates* (addresses) whose listener on *port* answers the probe with 200; None when none
    does. *dial* maps ``(address, port)`` to what to connect to."""
    candidates = list(dict.fromkeys(candidates))
    if not candidates:
        return None
    dial = dial or (lambda ip, p: (ip, p))
    answers = await asyncio.gather(*(_answers_ready(*dial(ip, port), timeout) for ip in candidates))
    return next((ip for ip, ready in zip(candidates, answers) if ready), None)


def _parse_head(head: bytes) -> tuple[Optional[bytes], set[bytes]]:
    """The request path (without its query) and the header names of an HTTP request head."""
    lines = head.split(b"\r\n")
    parts = lines[0].split()
    path = parts[1].split(b"?", 1)[0] if len(parts) > 1 else None
    names = {line.split(b":", 1)[0].strip().lower() for line in lines[1:] if b":" in line}
    return path, names


async def _pipe(reader: asyncio.StreamReader, writer: asyncio.StreamWriter) -> None:
    try:
        while data := await reader.read(65536):
            writer.write(data)
            await writer.drain()
        if writer.can_write_eof():
            writer.write_eof()
    except (OSError, RuntimeError):
        pass


class StandbyRelay:
    """Accepts on the standby's listening sockets and relays each connection to the active gateway.

    *resolve_peers* returns the candidate addresses of the active gateway; *health_port* is the port whose
    ``/api/health`` is the pod's readiness. *peer_ports* maps each own port to the active gateway's port.
    *owner_gone* tells that the profile was released: from then on a connection goes to this gateway's own
    socket (the old gateway would relay it straight back here). *local_host* dials that socket."""

    def __init__(self, resolve_peers: Callable[[], Awaitable[list[str]]], *, health_port: int,
                 peer_ports: Optional[dict[int, int]] = None, owner_gone: Optional[Callable[[], bool]] = None,
                 hold_seconds: float = HOLD_S, local_host: str = "127.0.0.1"):
        self._resolve = resolve_peers
        self._health_port = int(health_port)
        self._peer_ports = dict(peer_ports or {})
        self._owner_gone = owner_gone
        self._hold = hold_seconds
        self._local_host = local_host
        self._servers: dict[int, asyncio.AbstractServer] = {}
        # Ports this gateway's own server serves now (``serving``), and when the takeover began.
        self._served: dict[int, asyncio.Event] = {}
        self._released_at: Optional[float] = None
        # Set once the active gateway relayed a connection here: it stopped serving and hands over to this one.
        self._active_stopped = False
        self._tasks: set[asyncio.Task] = set()
        self._target_ip: Optional[str] = None
        self._target_at = 0.0
        self._discovery: Optional[asyncio.Future] = None
        self.accepting = False
        self.taken_over = False
        self.relayed = 0

    async def start(self, listeners: dict[int, socket.socket]) -> None:
        """Accept on each listening socket (by own port). The sockets stay open when this stops accepting."""
        for port, sock in listeners.items():
            # Serve a duplicate: stopping the server closes it, and the original keeps listening.
            dup = sock.dup()
            dup.setblocking(False)
            self._served[int(port)] = asyncio.Event()
            self._servers[int(port)] = await asyncio.start_server(functools.partial(self._handle, port), sock=dup)
        self.accepting = True
        _relays.append(self)

    def stop_accepting(self) -> None:
        """New connections wait in the sockets' backlog, for the gateway's own listener."""
        self.accepting = False
        for server in self._servers.values():
            server.close()
        self._servers.clear()
        for event in self._served.values():
            event.set()

    def serving(self, port: int) -> None:
        """This gateway's own server serves *port* now: stop accepting on it. What waits for it connects there."""
        server = self._servers.pop(int(port), None)
        if server is not None:
            server.close()
        if (event := self._served.get(int(port))) is not None:
            event.set()
        self.accepting = bool(self._servers)

    def take_over(self) -> None:
        """This gateway owns the profile now. Until its own server serves a port (``serving``) the relay keeps
        accepting there: health answers at once that this gateway is taking over, and every other connection
        waits, then goes to this gateway's own server. Connections relayed to the old gateway run on until they
        end."""
        self.taken_over = True
        self._mark_released()

    def _mark_released(self) -> None:
        if self._released_at is None:
            self._released_at = time.monotonic()

    async def aclose(self) -> None:
        """The standby gave up: stop accepting and end every connection."""
        self.stop_accepting()
        tasks = list(self._tasks)
        for task in tasks:
            task.cancel()
        if tasks:
            await asyncio.gather(*tasks, return_exceptions=True)
        if self in _relays:
            _relays.remove(self)

    def _released(self) -> bool:
        if self.taken_over or self._active_stopped:
            return True
        if self._owner_gone is None:
            return False
        try:
            gone = bool(self._owner_gone())
        except Exception:
            logger.debug("Standby relay could not check the profile lock", exc_info=True)
            return False
        if gone:
            self._mark_released()
        return gone

    async def _active_ip(self) -> Optional[str]:
        loop = asyncio.get_running_loop()
        if self._target_ip is not None and loop.time() - self._target_at < TARGET_TTL_S:
            return self._target_ip
        if self._discovery is None or self._discovery.done():
            self._discovery = asyncio.ensure_future(self._discover())
        return await asyncio.shield(self._discovery)

    async def _discover(self) -> Optional[str]:
        try:
            candidates = list(await self._resolve())
        except Exception:
            logger.debug("Standby relay could not resolve its peers", exc_info=True)
            candidates = []
        # The active gateway stays the target while it answers, even once its pod left the Service (it is
        # being deleted and serves until it releases the profile).
        if self._target_ip is not None and self._target_ip not in candidates:
            candidates.insert(0, self._target_ip)
        port = self._peer_ports.get(self._health_port, self._health_port)
        found = await find_active(candidates, port)
        if found != self._target_ip:
            if found:
                logger.info("Standby relays to the active gateway at %s", found)
            else:
                logger.info("Standby found no active gateway among %s", candidates)
        self._target_ip, self._target_at = found, asyncio.get_running_loop().time()
        return found

    def _forget(self, ip: Optional[str]) -> None:
        if ip is not None and ip == self._target_ip:
            self._target_ip = None

    async def _connect(self, port: int, *, wait: float):
        loop = asyncio.get_running_loop()
        deadline = loop.time() + wait
        while True:
            ip = None
            if self._released():
                # This gateway's own server serves the port soon: wait for it (the relay accepts there until
                # then, so connecting earlier would reach the relay itself).
                served = self._served.get(port)
                if served is not None and not served.is_set():
                    try:
                        await asyncio.wait_for(served.wait(), max(0.0, deadline - loop.time()))
                    except TimeoutError:
                        return None
                target = (self._local_host, port)
            else:
                ip = await self._active_ip()
                target = None if ip is None else (ip, self._peer_ports.get(port, port))
            if target is not None:
                try:
                    return await asyncio.wait_for(asyncio.open_connection(*target), CONNECT_TIMEOUT_S)
                except (OSError, TimeoutError):
                    self._forget(ip)
            if loop.time() + RETRY_S >= deadline:
                return None
            await asyncio.sleep(RETRY_S)

    async def _handle(self, port: int, reader: asyncio.StreamReader, writer: asyncio.StreamWriter) -> None:
        task = asyncio.current_task()
        self._tasks.add(task)
        upstream_writer = None
        try:
            head = bytearray()
            while b"\r\n\r\n" not in head and len(head) <= _HEAD_LIMIT:
                data = await reader.read(65536)
                if not data:
                    return
                head += data
            path, names = _parse_head(bytes(head[:head.find(b"\r\n\r\n")]) if b"\r\n\r\n" in head else b"")
            if PROBE_HEADER in names:
                await self._answer_standby(writer)
                return
            peer = writer.get_extra_info("peername")
            if (not self._active_stopped and self._target_ip is not None and isinstance(peer, tuple) and peer
                    and peer[0] == self._target_ip and peer[0] not in _SHARED_LOOPBACK):
                # The active gateway relays its own listener here once it stopped serving (it is about to let go of
                # the profile): relaying back to it would loop until the client gives up.
                self._active_stopped = True
                self._mark_released()
                logger.info("Standby: the active gateway at %s relays here; it stopped serving", peer[0])
            # The listener's /api/health is readiness, but the API server's /health
            # is liveness. Once the standby marker disappears both must answer
            # during the same bounded takeover, not queue behind store recovery.
            health = path == b"/health" or (port == self._health_port and path == HEALTH_PATH)
            if health and self._released():
                await self._answer_taking_over(writer)
                return
            # Health is the active gateway's answer, now: without one the pod is not ready. Anything else
            # waits for an active gateway or the takeover instead of failing.
            upstream = await self._connect(port, wait=0.0 if health else self._hold)
            if upstream is None:
                await self._answer_standby(writer)
                return
            upstream_reader, upstream_writer = upstream
            self.relayed += 1
            upstream_writer.write(bytes(head))
            await upstream_writer.drain()
            await asyncio.gather(_pipe(reader, upstream_writer), _pipe(upstream_reader, writer))
        except (OSError, RuntimeError):
            logger.debug("Standby relay connection ended", exc_info=True)
        finally:
            if upstream_writer is not None:
                upstream_writer.close()
            writer.close()
            self._tasks.discard(task)

    async def _answer_taking_over(self, writer: asyncio.StreamWriter) -> None:
        """Health between the takeover and this gateway's own listener: 200 while it comes up, 503 once it is
        overdue."""
        if self._released_at is None or time.monotonic() - self._released_at > TAKEOVER_HEALTH_S:
            await self._answer_standby(writer)
            return
        body = _TAKING_OVER_BODY.encode()
        writer.write(b"HTTP/1.1 200 OK\r\nContent-Type: application/json\r\nContent-Length: "
                     + str(len(body)).encode() + b"\r\nCache-Control: no-store\r\nConnection: close\r\n\r\n" + body)
        try:
            await writer.drain()
        except OSError:
            pass

    @staticmethod
    async def _answer_standby(writer: asyncio.StreamWriter) -> None:
        body = _STANDBY_BODY.encode()
        writer.write(b"HTTP/1.1 503 Service Unavailable\r\nContent-Type: application/json\r\nContent-Length: "
                     + str(len(body)).encode() + b"\r\nCache-Control: no-store\r\nConnection: close\r\n\r\n" + body)
        try:
            await writer.drain()
        except OSError:
            pass
