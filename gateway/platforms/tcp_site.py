"""Bind an aiohttp ``TCPSite`` for the HTTP-serving adapters (webhook, api_server): exclusive on macOS,
yet able to rebind over a lingering TIME_WAIT socket right after a gateway restart."""

from __future__ import annotations

import asyncio
import errno
import logging
import socket
import sys
from typing import TYPE_CHECKING, Optional

if TYPE_CHECKING:
    from aiohttp import web

from gateway.platforms.shared_ingress import is_wildcard_host

logger = logging.getLogger(__name__)

# ``gateway.restart_turn_handoff_per_turn``: listening sockets a standby gateway in its own network namespace (the
# next pod of a rolling update) opened before it owns the profile, by ``(host, port)``. Connections queue in the
# backlog until the adapter serves them (:func:`start_tcp_site`), instead of being refused while it starts.
_prebound: dict[tuple[str, int], socket.socket] = {}


def prebind(host: Optional[str], port: int) -> bool:
    """Open a listening socket on ``host:port`` for :func:`start_tcp_site` to serve later; False when the address
    is taken (the gateway being replaced holds it in this network namespace) or cannot be bound."""
    key = (host or "", int(port))
    if not port or key in _prebound:
        return key in _prebound
    try:
        infos = socket.getaddrinfo(host or None, port, type=socket.SOCK_STREAM, flags=socket.AI_PASSIVE)
        family, kind, proto, _name, addr = infos[0]
        sock = socket.socket(family, kind, proto)
    except OSError:
        return False
    try:
        if sys.platform != "darwin":
            sock.setsockopt(socket.SOL_SOCKET, socket.SO_REUSEADDR, 1)
        sock.bind(addr)
        sock.listen(256)
    except OSError:
        sock.close()
        return False
    sock.setblocking(False)
    _prebound[key] = sock
    return True


def prebound(host: Optional[str], port: int) -> bool:
    return (host or "", int(port)) in _prebound


def take_prebound(host: Optional[str], port: int):
    """The socket the standby opened on ``host:port`` for this server to serve, or None. A standby relay that
    accepted on it stops here: from now on this gateway's own server answers what arrives."""
    sock = _prebound.pop((host or "", int(port)), None)
    if sock is not None:
        from gateway.standby_relay import listener_serving
        listener_serving(port)
    return sock


def close_prebound() -> None:
    """Close the sockets :func:`prebind` opened and no adapter took (a standby that never took over)."""
    while _prebound:
        _key, sock = _prebound.popitem()
        try:
            sock.close()
        except OSError:
            pass


def has_live_listener(host: str, port: int) -> bool:
    """Blocking probe: True when something accepts connections on ``host:port``. Refused = nobody listens;
    any other failure (timeout, unroutable) is treated as live so the caller stays exclusive."""
    try:
        with socket.create_connection((host, port), timeout=1.0):
            return True
    except ConnectionRefusedError:
        return False
    except OSError:
        return True


async def start_tcp_site(runner: web.BaseRunner, host: Optional[str], port: int, *, log_tag: str) -> web.TCPSite:
    """Bind ``host:port`` on ``runner`` and return the started site; raises OSError when unavailable.

    SO_REUSEADDR: on macOS (BSD) two wildcard/specific sockets can silently split traffic while
    both report success → disable. On Linux it only permits rebinding past TIME_WAIT (a quick
    restart would otherwise fail to bind for ~60s) → keep the default.

    The macOS exclusive bind also refuses the port while a server-side TIME_WAIT socket lingers
    (2*MSL = 30s after the previous gateway closed a connection first — its shutdown, or any
    ``Connection: close`` request), so a ``/restart`` re-binding within seconds failed with
    EADDRINUSE although nobody was listening. Preventing the TIME_WAIT at close time (SO_LINGER 0)
    would reset in-flight senders and misses the per-request case, hence the bind-side retry: for an
    explicit host, ``has_live_listener`` refused proves the address is free (the kernel still
    rejects an exact duplicate even with SO_REUSEADDR, and a foreign wildcard listener answers the
    probe), so one retry with reuse_address=True is safe. A wildcard host keeps the strict path: a
    foreign listener on a non-loopback interface could not be probed, so it must keep winning."""
    from aiohttp import web

    sock = take_prebound(host, port)
    if sock is not None:
        site = web.SockSite(runner, sock)
        try:
            await site.start()
        except OSError:
            sock.close()
            raise
        logger.info("[%s] serving %s:%d on the socket the standby opened", log_tag, host, port)
        return site
    exclusive = sys.platform == "darwin"
    site = web.TCPSite(runner, host, port, reuse_address=False if exclusive else None)
    try:
        await site.start()
    except OSError as exc:
        if not exclusive or exc.errno != errno.EADDRINUSE or is_wildcard_host(host):
            raise
        if await asyncio.to_thread(has_live_listener, host, port):
            raise
        await site.stop()  # aiohttp registers a site before binding: drop the dead one from the runner
        logger.info("[%s] %s:%d busy without a live listener (TIME_WAIT from the previous gateway); "
                    "rebinding with SO_REUSEADDR", log_tag, host, port)
        site = web.TCPSite(runner, host, port, reuse_address=True)
        await site.start()
    return site
