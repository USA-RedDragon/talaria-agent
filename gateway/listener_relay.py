"""``gateway.restart_listener_relay_seconds``: a restart's listener relays to its successor.

With ``gateway.restart_listener_handover`` a stopping gateway keeps its listener bound until it
releases the profile, then closes it. A standby in another network namespace (the next pod of a
rolling update that shares the home's volume) opens its own listener only after it took the profile
over and built its runtime, and a load balancer sends it traffic only once its readiness probe passed
after that. Clients in between were refused.

With this key the stopping gateway keeps the listening socket open for that many seconds after the
release and relays every connection, byte for byte, to the address the standby published in its
``gateway.standby`` marker, retrying the connect until the successor listens. A client waits for the
successor instead of being refused. Only a successor in another network namespace qualifies: one in
this namespace could not bind the port while this gateway holds it.
"""
from __future__ import annotations

import asyncio
import ipaddress
import json
import logging
import os
import socket
from pathlib import Path

logger = logging.getLogger(__name__)

CONNECT_RETRY_S = 0.05
CONNECT_ATTEMPT_TIMEOUT_S = 1.0
# Relayed connections still open when the window ends get this long to finish.
DRAIN_S = 5.0
# With gateway.restart_listener_relay_close_sockets: how long a relayed WebSocket may take to reach the
# end of the frame the successor is sending when the window ends, before it is cut anyway.
CLOSE_BOUNDARY_S = 2.0
# A server's close frame with code 1012 (service restart): the client reconnects, now to the successor.
SERVICE_RESTART_CLOSE = b"\x88\x02\x03\xf4"
# A server's close frame with code 1001 (going away), for a relayed WebSocket other than the gateway's own session
# socket: a device's exec leg (``/api/plugins/device/ws``) parks its commands on 1001 and resumes them on the next
# gateway, while 1012 makes the device kill them.
GOING_AWAY_CLOSE = b"\x88\x02\x03\xe9"
# The session socket path, whose clients (the hub, the TUI) reconnect at once on 1012.
SESSION_SOCKET_PATH = b"/api/ws"
# With *idle_until* (gateway.restart_turn_handoff_per_turn): a relayed session socket still open when the window ends
# closes once the successor sent it no data frame for this long.
IDLE_CLOSE_S = 2.0
# The close frame goes out this long after the other relayed connections were cut, so a client that
# reconnects at once does not reuse a pooled HTTP connection of the relay that is being cut.
CLOSE_DELAY_S = 0.5
_HEAD_LIMIT = 65536
_WILDCARD_HOSTS = {"", "0.0.0.0", "::"}


def net_namespace_id() -> str | None:
    """This process's network namespace (``net:[<inode>]``), None where there is none to read."""
    try:
        return os.readlink("/proc/self/ns/net")
    except OSError:
        return None


def standby_listener_record(home) -> dict | None:
    """What a standby publishes about the listener it opens once it takes over: an address another
    network namespace can dial (its own host name's address for a wildcard bind) and its network
    namespace. None for an ephemeral port or when either is unknown."""
    from gateway.webapp_listener import listener_plan
    host, port, _webapp, _reason = listener_plan(home)
    netns = net_namespace_id()
    if not port or netns is None:
        return None
    if host in _WILDCARD_HOSTS:
        try:
            host = socket.gethostbyname(socket.gethostname())
        except OSError:
            return None
    return {"host": host, "port": int(port), "netns": netns}


def successor_target(marker: Path) -> tuple[str, int] | None:
    """The address to relay to, from the standby marker at *marker*: None without a standby, for one
    in this network namespace, or for a loopback address (this namespace's own)."""
    return _marker_target(marker, "listener")


def successor_api_target(marker: Path) -> tuple[str, int] | None:
    """:func:`successor_target` for the API port the standby opened (``gateway.restart_turn_handoff_per_turn``)."""
    return _marker_target(marker, "api")


def _marker_target(marker: Path, key: str) -> tuple[str, int] | None:
    try:
        record = json.loads(Path(marker).read_text(encoding="utf-8")).get(key)
        host, port, netns = str(record["host"]), int(record["port"]), record["netns"]
        loopback = ipaddress.ip_address(host).is_loopback
    except (OSError, ValueError, TypeError, KeyError, AttributeError):
        return None
    own = net_namespace_id()
    if own is None or netns == own or loopback or not 0 < port < 65536:
        return None
    return host, port


async def _pipe(reader: asyncio.StreamReader, writer: asyncio.StreamWriter) -> None:
    try:
        while data := await reader.read(65536):
            writer.write(data)
            await writer.drain()
        if writer.can_write_eof():
            writer.write_eof()
    except (OSError, RuntimeError):
        pass


class _ServerFrames:
    """Follows the successor's side of a relayed connection: its HTTP response head, then, after a
    ``101`` upgrade, the WebSocket frames (unmasked, RFC 6455 5.2), so the relay knows when it sits
    between two frames and may add a close frame of its own."""

    def __init__(self):
        self.head = bytearray()
        self.websocket: bool | None = None  # None while the head is still arriving
        self._partial = bytearray()  # the start of a frame whose header is incomplete
        self._skip = 0  # bytes of the current frame still to come
        self.data_frames = 0  # text, binary and continuation frames seen (pings and pongs are not activity)

    @property
    def between_frames(self) -> bool:
        return self.websocket is True and self._skip == 0 and not self._partial

    def feed(self, data: bytes) -> None:
        if self.websocket is None:
            self.head += data
            end = self.head.find(b"\r\n\r\n")
            if end < 0:
                if len(self.head) > _HEAD_LIMIT:
                    self.websocket = False
                return
            status = bytes(self.head[:self.head.find(b"\r\n")]).split()
            self.websocket = len(status) > 1 and status[1] == b"101"
            data = bytes(self.head[end + 4:])
            self.head.clear()
        if not self.websocket:
            return
        pos = 0
        while pos < len(data):
            if self._skip:
                n = min(self._skip, len(data) - pos)
                self._skip -= n
                pos += n
                continue
            self._partial += data[pos:]
            pos = len(data)
            while self._partial:
                total = _frame_length(self._partial)
                if total is None:
                    break
                if self._partial[0] & 0x0F < 0x8:
                    self.data_frames += 1
                if len(self._partial) >= total:
                    del self._partial[:total]
                    continue
                self._skip = total - len(self._partial)
                self._partial.clear()


def _frame_length(buf) -> int | None:
    """Header plus payload length of the frame *buf* starts with; None while its header is incomplete."""
    if len(buf) < 2:
        return None
    size = buf[1] & 0x7F
    header = 2 + (4 if buf[1] & 0x80 else 0)
    if size == 126:
        header += 2
        if len(buf) < 4:
            return None
        size = int.from_bytes(buf[2:4], "big")
    elif size == 127:
        header += 8
        if len(buf) < 10:
            return None
        size = int.from_bytes(buf[2:10], "big")
    return header + size


async def _pipe_from_client(reader: asyncio.StreamReader, writer: asyncio.StreamWriter, request: dict) -> None:
    """:func:`_pipe` that notes the path of the client's request line in ``request["path"]``."""
    head = bytearray()
    try:
        while data := await reader.read(65536):
            if "path" not in request:
                head += data
                if b"\r\n" in head or len(head) > _HEAD_LIMIT:
                    parts = bytes(head[:head.find(b"\r\n")]).split()
                    request["path"] = parts[1].split(b"?", 1)[0] if len(parts) > 1 else b""
                    head.clear()
            writer.write(data)
            await writer.drain()
        if writer.can_write_eof():
            writer.write_eof()
    except (OSError, RuntimeError):
        pass


def _close_frame(request: dict) -> bytes:
    return SERVICE_RESTART_CLOSE if request.get("path") == SESSION_SOCKET_PATH else GOING_AWAY_CLOSE


async def _pipe_to_client(reader: asyncio.StreamReader, writer: asyncio.StreamWriter,
                          closing: asyncio.Event, request: dict | None = None,
                          idle_until: float | None = None) -> None:
    """The successor-to-client half of a relay that ends a WebSocket cleanly: once *closing* is set other
    connections are cut, and a WebSocket gets a close frame :data:`CLOSE_DELAY_S` later, between two frames:
    1012 (service restart) on the session socket, 1001 (going away) on any other. With *idle_until* (loop time)
    a session socket closes only once the successor sent it no data frame for :data:`IDLE_CLOSE_S`, up to then."""
    frames = _ServerFrames()
    loop = asyncio.get_running_loop()
    boundary_deadline = None
    close_at = None
    request = {} if request is None else request
    last_frames, last_active = 0, loop.time()
    try:
        while True:
            if frames.data_frames != last_frames:
                last_frames, last_active = frames.data_frames, loop.time()
            if closing.is_set():
                if frames.websocket is not True:
                    return
                close_at = close_at or loop.time() + CLOSE_DELAY_S
                session = request.get("path") == SESSION_SOCKET_PATH
                if (idle_until is not None and session and loop.time() < idle_until
                        and loop.time() - last_active < IDLE_CLOSE_S):
                    # Busy: keep relaying; look again once it may have gone idle.
                    close_at = max(close_at, min(idle_until, last_active + IDLE_CLOSE_S))
                if loop.time() >= close_at:  # until then it keeps relaying
                    if frames.between_frames:
                        writer.write(_close_frame(request))
                        await writer.drain()
                        return
                    boundary_deadline = boundary_deadline or loop.time() + CLOSE_BOUNDARY_S
                    if loop.time() >= boundary_deadline:
                        return
            read = asyncio.ensure_future(reader.read(65536))
            waits = {read}
            closed = None
            if not closing.is_set():
                closed = asyncio.ensure_future(closing.wait())
                waits.add(closed)
            if closed is not None:
                timeout = None
            elif loop.time() < close_at:
                timeout = close_at - loop.time()
            else:
                timeout = CLOSE_BOUNDARY_S
            done, _ = await asyncio.wait(waits, timeout=timeout, return_when=asyncio.FIRST_COMPLETED)
            if closed is not None and not closed.done():
                closed.cancel()
            if read not in done:
                read.cancel()
                await asyncio.gather(read, return_exceptions=True)
                continue
            data = read.result()
            if not data:
                if writer.can_write_eof():
                    writer.write_eof()
                return
            writer.write(data)
            await writer.drain()
            frames.feed(data)
    except (OSError, RuntimeError):
        pass


async def _relay_connection(reader, writer, target, connect_deadline: float,
                            closing: asyncio.Event | None = None, idle_until: float | None = None) -> bool:
    """Relay one accepted connection to *target*; False when the successor never listened in time.
    With *closing*, a relayed WebSocket ends with a close frame once it is set (see :func:`relay_listener`)."""
    loop = asyncio.get_running_loop()
    try:
        while True:
            try:
                upstream_reader, upstream_writer = await asyncio.wait_for(
                    asyncio.open_connection(*target), CONNECT_ATTEMPT_TIMEOUT_S)
                break
            except (OSError, TimeoutError):
                if loop.time() + CONNECT_RETRY_S >= connect_deadline:
                    return False
                await asyncio.sleep(CONNECT_RETRY_S)
        try:
            if closing is None:
                await asyncio.gather(_pipe(reader, upstream_writer), _pipe(upstream_reader, writer))
            else:
                request: dict = {}
                to_upstream = asyncio.ensure_future(_pipe_from_client(reader, upstream_writer, request))
                to_client = asyncio.ensure_future(_pipe_to_client(upstream_reader, writer, closing, request,
                                                                  idle_until))
                try:
                    await to_client  # the client's half ends with it: the close was sent, or a side ended
                finally:
                    to_upstream.cancel()
                    await asyncio.gather(to_upstream, return_exceptions=True)
        finally:
            upstream_writer.close()
        return True
    finally:
        writer.close()


async def relay_listener(sock: socket.socket, target: tuple[str, int], seconds: float, *,
                         close_sockets: bool = False, idle_until: float | None = None,
                         connect_timeout: float | None = None) -> tuple[int, int]:
    """Accept on the listening *sock* for *seconds* and relay each connection to *target*; then close
    it, give the open relays :data:`DRAIN_S` and cut the rest. Returns ``(relayed, unrelayed)``:
    connections that reached the successor and those that did not.

    With *close_sockets* (``gateway.restart_listener_relay_close_sockets``) a relayed WebSocket still
    open when the window ends gets a close frame with code 1012 (service restart) between two of the
    successor's frames instead of a cut connection, so its client reconnects at once, now straight to
    the successor. A WebSocket other than the session socket gets 1001 (going away) instead.

    With *idle_until* (loop time, ``gateway.restart_turn_handoff_per_turn``) a relayed session socket open when the
    window ends is closed only once idle (:data:`IDLE_CLOSE_S` without a data frame from the successor), up to then:
    its client's reconnect then shows no pause. With *connect_timeout* each connection waits at most that long for
    the successor to accept it, instead of up to the end of the window."""
    loop = asyncio.get_running_loop()
    deadline = loop.time() + seconds
    tasks: set[asyncio.Task] = set()
    counts = [0, 0]
    closing = asyncio.Event() if close_sockets else None

    async def handle(reader, writer):
        task = asyncio.current_task()
        tasks.add(task)
        connect_deadline = deadline + DRAIN_S
        if connect_timeout is not None:
            connect_deadline = min(connect_deadline, loop.time() + connect_timeout)
        try:
            relayed = await _relay_connection(reader, writer, target, connect_deadline, closing, idle_until)
            counts[0 if relayed else 1] += 1
        except Exception:
            counts[1] += 1
            logger.debug("Listener relay connection failed", exc_info=True)
        finally:
            tasks.discard(task)

    server = await asyncio.start_server(handle, sock=sock)
    try:
        await asyncio.sleep(max(0.0, deadline - loop.time()))
    finally:
        server.close()
        if closing is not None:
            closing.set()
        if tasks:
            # A WebSocket finishing its frame before the close may take up to CLOSE_BOUNDARY_S.
            drain = DRAIN_S if closing is None else max(DRAIN_S, CLOSE_DELAY_S + CLOSE_BOUNDARY_S + 0.5)
            if closing is not None and idle_until is not None:
                drain = max(drain, idle_until - loop.time() + CLOSE_BOUNDARY_S + 0.5)
            _done, pending = await asyncio.wait(set(tasks), timeout=drain)
            for task in pending:
                task.cancel()
            if pending:
                await asyncio.gather(*pending, return_exceptions=True)
    return counts[0], counts[1]


class _HttpExchanges:
    """Follows both halves of a relayed HTTP/1.x connection far enough to tell whether it sits between two
    exchanges: the client sent nothing since the last complete response, and no response is under way. A
    response ends with its ``Content-Length``, its last chunk, or (no length, or an upgrade) the connection.
    Pipelined requests are not told apart (HTTP clients do not pipeline)."""

    def __init__(self):
        self.awaiting = False  # the client sent bytes the successor has not answered completely yet
        self.answered = 0  # complete responses
        self._head = bytearray()
        self._state = "head"  # head, length, chunk-size, chunk-data, chunk-crlf, trailer, stream
        self._left = 0
        self._line = bytearray()

    @property
    def idle(self) -> bool:
        return not self.awaiting and self._state == "head" and not self._head

    def from_client(self, data: bytes) -> None:
        if data:
            self.awaiting = True

    def from_server(self, data: bytes) -> None:
        data = memoryview(data)
        while len(data):
            if self._state == "stream":  # until the connection ends
                return
            if self._state == "head":
                self._head += data
                end = self._head.find(b"\r\n\r\n")
                if end < 0:
                    if len(self._head) > _HEAD_LIMIT:
                        self._state = "stream"
                    return
                rest = memoryview(bytes(self._head[end + 4:]))
                self._start_body(bytes(self._head[:end]))
                self._head.clear()
                data = rest
                continue
            if self._state == "length":
                n = min(self._left, len(data))
                self._left -= n
                data = data[n:]
                if not self._left:
                    self._done()
                continue
            if self._state == "chunk-data":
                n = min(self._left, len(data))
                self._left -= n
                data = data[n:]
                if not self._left:
                    self._state, self._left = "chunk-crlf", 2
                continue
            if self._state == "chunk-crlf":
                n = min(self._left, len(data))
                self._left -= n
                data = data[n:]
                if not self._left:
                    self._state = "chunk-size"
                continue
            # chunk-size and trailer lines
            nl = bytes(data).find(b"\n")
            if nl < 0:
                self._line += data
                if len(self._line) > _HEAD_LIMIT:
                    self._state = "stream"
                return
            self._line += data[:nl + 1]
            data = data[nl + 1:]
            line = bytes(self._line).strip()
            self._line.clear()
            if self._state == "trailer":
                if not line:
                    self._done()
                continue
            try:
                size = int(line.split(b";", 1)[0], 16)
            except ValueError:
                self._state = "stream"
                return
            if size == 0:
                self._state = "trailer"
            else:
                self._state, self._left = "chunk-data", size

    def _start_body(self, head: bytes) -> None:
        lines = head.split(b"\r\n")
        status = lines[0].split()
        code = int(status[1]) if len(status) > 1 and status[1].isdigit() else 0
        headers = {}
        for line in lines[1:]:
            name, _, value = line.partition(b":")
            headers[name.strip().lower()] = value.strip().lower()
        chunked = b"chunked" in headers.get(b"transfer-encoding", b"")
        if 100 <= code < 200 and code != 101:
            self._state = "head"  # an interim response; the final one follows
        elif code == 101:
            self._state = "stream"  # upgraded: ends with the connection
        elif code in (204, 304):
            self._done()
        elif chunked:
            self._state = "chunk-size"
        elif b"content-length" in headers:
            try:
                self._left = int(headers[b"content-length"])
            except ValueError:
                self._state = "stream"
                return
            self._state = "length"
            if not self._left:
                self._done()
        else:
            self._state = "stream"  # read until the successor closes

    def _done(self) -> None:
        self._state = "head"
        self.awaiting = False
        self.answered += 1


async def _pipe_watched(reader, writer, feed) -> None:
    try:
        while data := await reader.read(65536):
            feed(data)
            writer.write(data)
            await writer.drain()
        if writer.can_write_eof():
            writer.write_eof()
    except (OSError, RuntimeError):
        pass


# A relayed API connection accepted shortly before the port closed may still have its first request on the way.
FIRST_REQUEST_S = 1.0


async def relay_api_listener(sock: socket.socket, target: tuple[str, int], stop: asyncio.Event, *,
                             connect_timeout: float, drain_seconds: float) -> tuple[int, int]:
    """``gateway.restart_turn_handoff_per_turn``: accept on the API port's listening *sock* until *stop* is set and
    relay each connection to the next gateway's API server at *target*. Then the port closes and each open
    connection ends at its next point between two exchanges (at once when it is idle), so a request in flight gets
    its whole answer; one still open after *drain_seconds* is cut. Returns ``(relayed, unrelayed)``."""
    loop = asyncio.get_running_loop()
    conns: dict[asyncio.Task, tuple[_HttpExchanges, float]] = {}
    counts = [0, 0]

    async def handle(reader, writer):
        task = asyncio.current_task()
        exchanges = _HttpExchanges()
        conns[task] = (exchanges, loop.time())
        try:
            deadline = loop.time() + connect_timeout
            while True:
                try:
                    upstream_reader, upstream_writer = await asyncio.wait_for(
                        asyncio.open_connection(*target), CONNECT_ATTEMPT_TIMEOUT_S)
                    break
                except (OSError, TimeoutError):
                    if loop.time() + CONNECT_RETRY_S >= deadline:
                        counts[1] += 1
                        return
                    await asyncio.sleep(CONNECT_RETRY_S)
            counts[0] += 1
            try:
                await asyncio.gather(_pipe_watched(reader, upstream_writer, exchanges.from_client),
                                     _pipe_watched(upstream_reader, writer, exchanges.from_server))
            finally:
                upstream_writer.close()
        except Exception:
            logger.debug("API relay connection failed", exc_info=True)
        finally:
            conns.pop(task, None)
            writer.close()

    server = await asyncio.start_server(handle, sock=sock)
    try:
        await stop.wait()
    finally:
        server.close()
        deadline = loop.time() + drain_seconds
        while conns and loop.time() < deadline:
            for task, (exchanges, opened) in list(conns.items()):
                # Between two exchanges its client opens the next connection elsewhere. A connection that has
                # not sent its first request yet may have it on the way: it gets FIRST_REQUEST_S to show it.
                if exchanges.idle and (exchanges.answered or loop.time() - opened >= FIRST_REQUEST_S):
                    task.cancel()
            await asyncio.sleep(0.02)
        pending = list(conns)
        for task in pending:
            task.cancel()
        if pending:
            await asyncio.gather(*pending, return_exceptions=True)
    return counts[0], counts[1]
