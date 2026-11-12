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
    try:
        record = json.loads(Path(marker).read_text(encoding="utf-8")).get("listener")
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


async def _pipe_to_client(reader: asyncio.StreamReader, writer: asyncio.StreamWriter,
                          closing: asyncio.Event) -> None:
    """The successor-to-client half of a relay that ends a WebSocket cleanly: once *closing* is set other
    connections are cut, and a WebSocket gets a close frame (1012) :data:`CLOSE_DELAY_S` later, between
    two frames."""
    frames = _ServerFrames()
    loop = asyncio.get_running_loop()
    boundary_deadline = None
    close_at = None
    try:
        while True:
            if closing.is_set():
                if frames.websocket is not True:
                    return
                close_at = close_at or loop.time() + CLOSE_DELAY_S
                if loop.time() >= close_at:  # until then it keeps relaying
                    if frames.between_frames:
                        writer.write(SERVICE_RESTART_CLOSE)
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
                            closing: asyncio.Event | None = None) -> bool:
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
                to_upstream = asyncio.ensure_future(_pipe(reader, upstream_writer))
                to_client = asyncio.ensure_future(_pipe_to_client(upstream_reader, writer, closing))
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
                         close_sockets: bool = False) -> tuple[int, int]:
    """Accept on the listening *sock* for *seconds* and relay each connection to *target*; then close
    it, give the open relays :data:`DRAIN_S` and cut the rest. Returns ``(relayed, unrelayed)``:
    connections that reached the successor and those that did not.

    With *close_sockets* (``gateway.restart_listener_relay_close_sockets``) a relayed WebSocket still
    open when the window ends gets a close frame with code 1012 (service restart) between two of the
    successor's frames instead of a cut connection, so its client reconnects at once, now straight to
    the successor."""
    loop = asyncio.get_running_loop()
    deadline = loop.time() + seconds
    tasks: set[asyncio.Task] = set()
    counts = [0, 0]
    closing = asyncio.Event() if close_sockets else None

    async def handle(reader, writer):
        task = asyncio.current_task()
        tasks.add(task)
        try:
            counts[0 if await _relay_connection(reader, writer, target, deadline + DRAIN_S, closing) else 1] += 1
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
            _done, pending = await asyncio.wait(set(tasks), timeout=drain)
            for task in pending:
                task.cancel()
            if pending:
                await asyncio.gather(*pending, return_exceptions=True)
    return counts[0], counts[1]
