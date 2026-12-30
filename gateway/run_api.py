"""The gateway's local HTTP/WS listener: the native session WebSocket plus the dashboard API.

The caller initializes session authority before starting this listener and owns
all runtime services and signals. This module owns only HTTP resources; it does
not bootstrap an agent, scheduler, hosted room, or a second gateway.

The native session WebSocket (ticketed ``/api/ws`` — every local CLI/TUI/Desktop session) is served
without the dashboard app: importing ``hermes_cli.web_server`` (about 690 routes, ~0.6 s) before the
listener bound stalled every cold start and the control socket's identify. The dashboard is mounted
on its first request (imported off the event loop) or warmed after READY for a supervised gateway
(``warm_gateway_dashboard``); a gated listener (non-loopback bind, ``webapp.public_url`` on the Webapp's,
``dashboard.public_url`` on the private one) and a
process that already imported it mount it before the listener starts, exactly as before.
"""

import asyncio
from dataclasses import dataclass
import errno
import json
import logging
import os
import socket
import sys
import types
from typing import Any

from agent.phase_cpu import phase_steps
from gateway.windows_proactor_accept import install_proactor_accept_guard

logger = logging.getLogger(__name__)

# One listener per process: the dashboard routers share one process-local app.
_ACTIVE_RUNNER: Any = None
# A fixed port (the Webapp's) has to bind again while the last gateway's closed connections sit in
# TIME_WAIT. POSIX allows that with SO_REUSEADDR; on Windows that option lets another process bind
# the same port, and a rebind there does not wait on TIME_WAIT anyway.
_REUSE_FIXED_PORT = os.name != "nt"
# On Windows a fixed port is held for exclusive use instead: otherwise another process may bind it with
# SO_REUSEADDR, and a more specific address (127.0.0.1 under a 0.0.0.0 bind) then takes its connections.
_EXCLUSIVE_FIXED_PORT = os.name == "nt"


@dataclass
class GatewayAPIHandle:
    api_origin: str
    server: Any
    task: asyncio.Task
    app: Any
    socket: socket.socket
    #: A specific-address Webapp bind's loopback socket on the same port (``loopback_companion``).
    companion: socket.socket | None = None
    #: The :class:`GatewayRuntimeAPI` in front of ``app``.
    api: Any = None


class ListenerAddressError(OSError):
    """A listener address could not be bound; ``address`` is the ``host:port`` it tried."""

    def __init__(self, address: str, cause: OSError):
        super().__init__(cause.errno, cause.strerror or str(cause))
        self.address = address


class GatewayDashboardMount:
    """ASGI app that imports and mounts the dashboard (``hermes_cli.web_server.app``) on first use.

    ``state`` is the listener's boundary state (``bound_host``, ``bound_port``, ``auth_required``,
    ``trusted_public_hosts``, ``gateway_runner``, ``session_authority``) — what the native WebSocket
    path checks, mirrored onto the dashboard app state once it is mounted. ``state.webapp`` (a
    ``gateway.webapp_listener.WebappMount``) makes the mount serve the browser-hosted Desktop.
    """

    def __init__(self, runner, state):
        self.runner, self._state = runner, state
        self.web = None
        self._lock: asyncio.Lock | None = None
        self._lifespan = None
        self._closed = False
        self._replaced_session_token = None
        self._undo_own_sign_in = None

    @property
    def loaded(self) -> bool:
        return self.web is not None

    @property
    def state(self):
        """Boundary state: the dashboard app's own state once mounted (operators and tests may
        change it there), the listener's pre-mount snapshot before."""
        return self.web.app.state if self.web is not None else self._state

    def _bind_state(self, web) -> None:
        webapp = getattr(self._state, "webapp", None)
        # The browser credential before any app state: one the home cannot store fails the mount
        # with nothing set, and the gateway falls back to its private listener.
        token = None
        if webapp is not None:
            from gateway.webapp_listener import browser_session_token
            token = browser_session_token(webapp.home)
        # Local clients authenticate with tickets minted on the owner-only control socket. The SPA
        # session token is a bearer credential any loopback peer (any OS user) could read from
        # GET /, so the gateway-hosted listener never publishes it.
        web.app.state.withhold_session_token = True
        own_url = _listener_public_url(webapp)
        if own_url is not None:
            web.app.state.listener_public_url = own_url
        elif hasattr(web.app.state, "listener_public_url"):
            delattr(web.app.state, "listener_public_url")
        if webapp is not None:  # before the gate looks for a sign-in provider
            from gateway.webapp_listener import use_own_sign_in
            self._undo_own_sign_in = use_own_sign_in(webapp)
        web._configure_auth_gate(self._state.bound_host, False, None, None)
        web.app.state.gateway_runner = self.runner
        web.app.state.session_authority = getattr(self.runner, "session_authority", None)
        web.app.state.bound_host = self._state.bound_host
        web.app.state.bound_port = self._state.bound_port
        web.app.state.loopback_companion = getattr(self._state, "loopback_companion", None)
        if webapp is not None:
            # The browser-hosted Desktop: its bundle at /, its routes (launch handoff, socket tickets,
            # host terminal) on, and the browser credential kept in the home so tabs survive a restart.
            # The page itself still never carries the credential (the webapp surface withholds it).
            web.app.state.ui_surface = "webapp"
            web.app.state.web_dist = webapp.dist
            web.app.state.webapp_home = webapp.home
            self._replaced_session_token = web._SESSION_TOKEN
            web._SESSION_TOKEN = token

    def _unbind_state(self) -> None:
        undo_own_sign_in, self._undo_own_sign_in = self._undo_own_sign_in, None
        if undo_own_sign_in is not None:  # a listener mounted next signs in with the configured client
            undo_own_sign_in()
        if self.web is not None:
            self.web.app.state.gateway_runner = None
            self.web.app.state.session_authority = None
            self.web.app.state.withhold_session_token = False
            self.web.app.state.loopback_companion = None  # a listener mounted next has no loopback socket
            if hasattr(self.web.app.state, "listener_public_url"):
                delattr(self.web.app.state, "listener_public_url")
            if self._replaced_session_token is not None:
                # Removed, not cleared: a listener mounted next (the private one the gateway falls back
                # to) must find the app as main's listener does, with no surface, bundle or home set.
                for name in ("ui_surface", "web_dist", "webapp_home"):
                    if hasattr(self.web.app.state, name):
                        delattr(self.web.app.state, name)
                self.web._SESSION_TOKEN, self._replaced_session_token = self._replaced_session_token, None

    async def ensure(self):
        """Import (off the loop), bind and start the dashboard app once; returns ``web_server``."""
        if self.web is not None:
            return self.web
        if self._lock is None:
            self._lock = asyncio.Lock()
        async with self._lock:
            if self.web is not None:
                return self.web
            if self._closed:
                raise RuntimeError("gateway API stopped")
            import importlib
            # import_module, not a sys.modules lookup: the module is listed there while another
            # thread still runs its body. It returns a loaded module at once and waits for one
            # that is still importing.
            web = await asyncio.to_thread(importlib.import_module, "hermes_cli.web_server")
            if self._closed:  # the listener stopped while the import ran
                raise RuntimeError("gateway API stopped")
            if getattr(web.app.state, "gateway_runner", None) not in (None, self.runner):
                raise RuntimeError("gateway API already started")
            try:
                # A bind that fails partway (the auth gate refusing a gated bind, or the Webapp's
                # browser credential that cannot be read or written) is undone like a failed lifespan:
                # the listener the gateway falls back to finds the app as main's does.
                self._bind_state(web)
                lifespan = web.app.router.lifespan_context(web.app)
                await lifespan.__aenter__()
                if self._closed:  # close() won while the lifespan started; it never saw this mount
                    await lifespan.__aexit__(None, None, None)
                    raise RuntimeError("gateway API stopped")
            except BaseException:
                self.web = web
                self._unbind_state()
                self.web = None
                raise
            self.web, self._lifespan = web, lifespan
            return web

    async def close(self) -> None:
        self._closed = True
        lifespan, self._lifespan = self._lifespan, None
        try:
            if lifespan is not None:
                await lifespan.__aexit__(None, None, None)
        finally:
            self._unbind_state()

    async def __call__(self, scope, receive, send):
        if scope["type"] not in {"http", "websocket"}:
            return
        try:
            web = await self.ensure()
        except Exception:
            logger.exception("Gateway dashboard API failed to load")
            if scope["type"] == "websocket":
                await send({"type": "websocket.close", "code": 1011})
            else:
                from starlette.responses import JSONResponse
                await JSONResponse({"error": "dashboard_unavailable"}, status_code=500)(scope, receive, send)
            return
        await web.app(scope, receive, send)


def _listener_socket(family, kind, proto, port: int, *, dual_stack: bool = False) -> socket.socket:
    """The listener's unbound socket; a fixed *port* may bind again at once (``_REUSE_FIXED_PORT``)
    or is held exclusively (``_EXCLUSIVE_FIXED_PORT``). A *dual_stack* IPv6 socket (the ``::``
    wildcard) takes IPv4 connections too."""
    listener = socket.socket(family, kind, proto)
    if dual_stack:
        # "::" means every address, as Linux binds it by default. Windows binds IPv6 only otherwise:
        # IPv4 clients would never reach the Webapp, and the exclusive hold below would cover the
        # IPv6 port alone, leaving 0.0.0.0 on the same port to another program.
        listener.setsockopt(socket.IPPROTO_IPV6, socket.IPV6_V6ONLY, 0)
    if port and _REUSE_FIXED_PORT:
        listener.setsockopt(socket.SOL_SOCKET, socket.SO_REUSEADDR, 1)
    elif port and _EXCLUSIVE_FIXED_PORT:
        listener.setsockopt(socket.SOL_SOCKET, socket.SO_EXCLUSIVEADDRUSE, 1)
    return listener


def _bind_primary(listener, address, companion) -> None:
    if companion:
        from hermes_platform.host.facts import has_interface_address
        if not has_interface_address(address[0]):
            raise OSError(errno.EADDRNOTAVAIL, "address not assigned to an interface")
    listener.bind(address)


def _companion_socket(host: str, port: int, backlog: int) -> socket.socket:
    """The listening loopback socket on *port* beside a specific-address bind; a failure names it."""
    family, kind, proto, _, address = socket.getaddrinfo(host, port, type=socket.SOCK_STREAM)[0]
    companion = _listener_socket(family, kind, proto, port)
    try:
        companion.bind(address)
        companion.listen(backlog)
        companion.setblocking(False)
    except OSError as exc:
        companion.close()
        raise ListenerAddressError(f"{host}:{port}", exc) from exc
    return companion


def _listener_public_url(webapp) -> str | None:
    """The public URL the listener answers to: the Webapp's own ``webapp.public_url`` ("" for none),
    never ``dashboard.public_url``, which describes ``hermes dashboard``. None leaves main's listener
    reading ``dashboard.public_url``."""
    return None if webapp is None else webapp.public_url


def _listener_gate(host: str, webapp) -> tuple:
    """``(auth_required, trusted_public_hosts)`` of a listener bound to *host* serving *webapp*."""
    from hermes_cli.web_server_boundary import (
        _dashboard_public_hosts, listener_auth_required, public_hosts_engage_gate, public_url_hosts,
        should_require_auth,
    )
    public_url = _listener_public_url(webapp)
    if public_url is None:
        trusted = _dashboard_public_hosts()
        return listener_auth_required(host, trusted), trusted
    # What web_server._configure_auth_gate decides for a listener that declares its public URL.
    trusted = public_url_hosts(public_url)
    return should_require_auth(host) or public_hosts_engage_gate(trusted), trusted


def dashboard_mounted_at_start(home) -> bool:
    """Whether the gateway listener for *home* mounts the dashboard before it serves (the Webapp, or
    a gated bind), so its import is on the path to READY."""
    from gateway.webapp_listener import listener_plan
    host, _port, webapp, _reason = listener_plan(home)
    return webapp is not None or bool(_listener_gate(host, webapp)[0])


async def start_gateway_api(runner, *, host: str = "127.0.0.1", port: int = 0, webapp=None) -> GatewayAPIHandle:
    global _ACTIVE_RUNNER
    from gateway.webapp_listener import dial_origin, loopback_companion
    from hermes_cli.web_server_lifecycle import build_listener_server

    # Existing routers/auth helpers share one process-local app. Never rebind it
    # underneath another listener. Each authority is bound to its own profile DB.
    loaded_web = sys.modules.get("hermes_cli.web_server")
    # Another thread may still be importing this module, before its app has been assigned.
    loaded_app = getattr(loaded_web, "app", None)
    if _ACTIVE_RUNNER is not None or (
            loaded_app is not None and getattr(loaded_app.state, "gateway_runner", None) is not None):
        raise RuntimeError("gateway API already started")
    auth_required, trusted = _listener_gate(host, webapp)
    state = types.SimpleNamespace(
        bound_host=host, bound_port=None, auth_required=auth_required,
        loopback_companion=loopback_companion(host) if webapp is not None else None,
        trusted_public_hosts=trusted, gateway_runner=runner,
        session_authority=getattr(runner, "session_authority", None), webapp=webapp)
    mount = GatewayDashboardMount(runner, state)
    # Lifespan off: the dashboard's own lifespan runs when it is mounted (GatewayDashboardMount).
    config, server = build_listener_server(mount, host, port, auth_required=state.auth_required,
                                           timeout_graceful_shutdown=5, lifespan="off")
    from gateway.standby_relay import take_listener_socket
    # A standby that relayed this port to the gateway it replaced (gateway.standby_relay) opened it already;
    # what arrived since the takeover waits in its backlog.
    listener = take_listener_socket(host, port) if port else None
    prebound = listener is not None
    if listener is None:
        family, kind, proto, _, address = socket.getaddrinfo(
            host, port, type=socket.SOCK_STREAM,
        )[0]
        listener = _listener_socket(family, kind, proto, port,
                                    dual_stack=family == socket.AF_INET6 and address[0] == "::")
    _ACTIVE_RUNNER = runner
    companion = None
    try:
        if not prebound:
            _bind_primary(listener, address, state.loopback_companion)
        if port and not prebound:
            # Under SO_REUSEADDR another socket may bind a fixed port too, and the first to listen
            # owns it. Listening now settles that before the dashboard mounts, so a lost race falls
            # back at once instead of after the mount is up.
            listener.listen(config.backlog)
        listener.setblocking(False)
        state.bound_port = listener.getsockname()[1]
        if state.loopback_companion:
            companion = _companion_socket(state.loopback_companion, state.bound_port, config.backlog)
        # Loading the ASGI graph may fail too; it owns the same bound socket.
        if not config.loaded:
            config.load()
        api = config.loaded_app = GatewayRuntimeAPI(config.loaded_app, runner, mount)
        # A gated listener needs the dashboard's auth providers (and refuses to start without one);
        # an already-imported dashboard costs nothing to mount now; the Webapp serves its page and
        # mints launch links from the start.
        if state.auth_required or loaded_web is not None or webapp is not None:
            await mount.ensure()
        server.lifespan = config.lifespan_class(config)
        install_proactor_accept_guard(asyncio.get_running_loop())
        sockets = [listener] if companion is None else [listener, companion]
        await server.startup(sockets=sockets)
        if not server.started or server.should_exit:
            raise RuntimeError("gateway API lifespan startup failed")
    except BaseException:
        listener.close()
        if companion is not None:
            companion.close()
        _ACTIVE_RUNNER = None
        await mount.close()
        raise

    async def serve():
        global _ACTIVE_RUNNER
        try:
            await server.main_loop()
        finally:
            try:
                await server.shutdown(sockets=sockets)
            finally:
                listener.close()
                if companion is not None:
                    companion.close()
                try:
                    await mount.close()
                finally:
                    _ACTIVE_RUNNER = None

    task = asyncio.create_task(serve(), name="gateway-api")
    return GatewayAPIHandle(
        # The address the socket bound, never a name: native clients accept only a numeric loopback
        # origin, and ``localhost`` may resolve to either family.
        api_origin=dial_origin(listener.getsockname()[0], state.bound_port),
        server=server, task=task, app=mount, socket=listener, companion=companion, api=api,
    )


def warm_gateway_dashboard(runner) -> None:
    """Mount the dashboard in the background once the gateway is READY (supervised gateways, whose
    clients — Desktop, the dashboard SPA — call its routes right away). Never raises."""
    handle = getattr(runner, "session_api", None)
    mount = getattr(handle, "app", None)
    if not isinstance(mount, GatewayDashboardMount) or mount.loaded:
        return

    async def _warm():
        try:
            await mount.ensure()
        except Exception:
            if not mount._closed:
                logger.warning("Gateway dashboard API warm-up failed; it loads on first request", exc_info=True)

    runner._gateway_dashboard_warmup = asyncio.get_running_loop().create_task(
        _warm(), name="gateway-dashboard-warmup")


_SESSION_SOCKET_MODULE = "tui_gateway.ws"


def preload_session_socket() -> "asyncio.Task | None":
    """Start importing the ``/api/ws`` handler (``tui_gateway.ws``, ~0.7 s of CPU) off the loop.

    Unloaded, the first upgrade imports it on the event loop while the client's 10 s open timeout
    runs, and a CPU-starved host turns that into a failed attach right after READY. Only a client's
    own idle-exit gateway preloads: a supervised one may never get a native client, and the module
    swaps ``sys.stdout``/excepthooks and starts an update check at import."""
    if _SESSION_SOCKET_MODULE in sys.modules:
        return None
    import importlib
    task = asyncio.create_task(asyncio.to_thread(importlib.import_module, _SESSION_SOCKET_MODULE),
                               name="gateway-ws-preload")
    # A startup that raises before awaiting it must not add "Task exception was never retrieved".
    task.add_done_callback(lambda done: done.cancelled() or done.exception())
    return task


async def await_session_socket_preload(task: "asyncio.Task | None", *, timeout: float = 30.0) -> None:
    """Let the preload finish before READY, for at most ``timeout`` seconds. Never raises: a failed or
    still-running import is finished (or retried) by the first attach (:func:`session_socket_handler`)."""
    if task is None:
        return
    try:
        await asyncio.wait_for(asyncio.shield(task), timeout)
    except TimeoutError:
        logger.warning("Session WebSocket handler preload still running after %.0fs; publishing READY", timeout)
    except Exception:
        logger.warning("Session WebSocket handler preload failed; it loads on first attach", exc_info=True)


async def session_socket_handler():
    """``tui_gateway.ws.handle_ws``, fetched on a worker thread: an attach that arrives while the
    module is still loading (a preload that outlived its READY bound) would otherwise block the
    event loop, and every connection on it, on the import lock the preload thread holds."""
    import importlib
    return (await asyncio.to_thread(importlib.import_module, _SESSION_SOCKET_MODULE)).handle_ws


async def stop_gateway_api(handle: GatewayAPIHandle) -> None:
    """Drain sockets without stopping the session authority or taking signals."""
    handle.server.should_exit = True
    # The bootstrap supervisor reports listener failure. Cleanup must still
    # reach adapter/worker settlement when that listener raised or was cancelled.
    await asyncio.shield(asyncio.gather(handle.task, return_exceptions=True))


async def relay_gateway_api(handle: GatewayAPIHandle, target: tuple[str, int], seconds: float, *,
                            keep_connections: bool = False, close_sockets: bool = False,
                            keep_until=None, idle_until: float | None = None) -> tuple[int, int]:
    """``gateway.restart_listener_relay_seconds``: stop serving on the listener but keep its socket
    open, so connections that arrive meanwhile wait in its backlog, then relay what it accepts to the
    successor at *target* for *seconds* (``gateway.listener_relay.relay_listener``).

    With *keep_connections* (``gateway.restart_listener_hold_seconds``) the listener only stops
    accepting: the connections it has keep running, forwarding their held and later requests to the
    successor, and the server stops once the relay window is over and *keep_until* (an awaitable, see
    :func:`stop_accepting_until`) completed. *idle_until* (loop time): relayed WebSockets still open when the
    window ends are closed once idle, up to then (``listener_relay.relay_listener``)."""
    from gateway.listener_relay import relay_listener
    closing = {"close_sockets": True} if close_sockets else {}  # gateway.restart_listener_relay_close_sockets
    if idle_until is not None:
        closing["idle_until"] = idle_until
    sock = handle.socket.dup()
    if keep_connections:
        try:
            for server in list(getattr(handle.server, "servers", None) or ()):
                server.close()
        except BaseException:
            sock.close()
            raise
        try:
            return await relay_listener(sock, target, seconds, **closing)
        finally:
            if keep_until is not None:
                await keep_until
            await stop_gateway_api(handle)
    try:
        await stop_gateway_api(handle)
    except BaseException:
        sock.close()
        raise
    return await relay_listener(sock, target, seconds, **closing)


async def stop_accepting_until(handle: GatewayAPIHandle, keep_until) -> None:
    """Stop accepting on the listener, let its connections run until *keep_until* completed, then stop it
    (``gateway.restart_turn_handoff_per_turn``: a carrier's device connections outlive the release)."""
    for server in list(getattr(handle.server, "servers", None) or ()):
        server.close()
    try:
        await keep_until
    finally:
        await stop_gateway_api(handle)


def seal_gateway_api(handle: GatewayAPIHandle) -> None:
    """``gateway.restart_listener_handover``, where the stop would close the listener: from here it
    serves only the handover's reads and refuses every other request and socket, and every open
    connection ends as in the listener's own shutdown (WebSockets close with 1012, idle HTTP
    connections close, busy ones after their response), while the listener keeps accepting."""
    if handle.api is None or handle.api.sealed:
        return
    handle.api.sealed = True
    from gateway.drain_control import restart_hold_configured
    hold = restart_hold_configured(getattr(handle.api, "runner", None))
    state = getattr(handle.server, "server_state", None)
    from gateway import turn_carry
    carrying = turn_carry.carrying(getattr(handle.api, "runner", None))
    for connection in list(getattr(state, "connections", ())):
        scope = getattr(connection, "scope", None) or {}
        if carrying and turn_carry.keeps_socket(handle.api.runner, scope):
            continue  # a device connection a carried turn's command or a background process still uses
        parked = scope.get(PARKED_SCOPE_KEY)
        if parked is not None and carrying and scope.get(KEPT_SCOPE_KEY) is not None:
            # The carried turns' frames keep reaching this client without a pause (gateway.restart_turn_handoff_per_turn).
            scope[KEPT_SCOPE_KEY].set()
            handle.api.keep_until_idle(scope)
            continue
        if parked is not None:
            # gateway.restart_socket_close_delay_seconds: the socket's session ends now, as it would
            # here, but its connection stays open until the successor is ready.
            parked.set()
            continue
        # gateway.restart_listener_hold_seconds: a held request goes to the successor, and an HTTP
        # connection stays open (its next request is held too) instead of closing under a client
        # that is about to reuse it. Sockets end, as their sessions do.
        if scope.get(HELD_SCOPE_KEY) or (hold and scope.get("type") != "websocket"):
            continue
        try:
            connection.shutdown()
        except Exception:
            logger.debug("Gateway API connection shutdown failed", exc_info=True)


_READ_SHUTDOWN = object()


def _report_listener_error(record: logging.LogRecord) -> bool:
    exc = record.exc_info[1] if record.exc_info else None
    return not (isinstance(exc, asyncio.CancelledError) and exc.args and exc.args[0] is _READ_SHUTDOWN)


async def end_gateway_api_reads(runner, handle: GatewayAPIHandle, timeout: float, *,
                                unwind_timeout: float | None = None) -> None:
    """``gateway.restart_listener_handover``: before the stores close, the listener stops serving the
    dashboard. Health alone answers from here; requests already in it get *timeout* seconds, then are
    cancelled (a read a cancelled request runs in a worker thread finishes on its own, on its
    read-only connection), and the dashboard mount closes.

    A cancelled request whose handler runs in a worker thread ends only when that thread returns: a
    long poll (the hub's device-plugin request bus waits up to 25 s) kept the stop waiting that long.
    With *unwind_timeout* (``gateway.restart_reads_grace_seconds``) the stop waits at most that long
    for the cancelled requests and leaves the rest to end on their own."""
    from gateway.drain_control import HANDOVER_HEALTH
    seal_gateway_api(handle)
    runner._listener_handover = HANDOVER_HEALTH
    # Held requests do not use the stores; they wait for the successor.
    tasks = set(getattr(handle.api, "inflight", ()) or ()) - set(getattr(handle.api, "held", ()) or ())
    from gateway import turn_carry
    if turn_carry.carrying(runner):
        # A carrier's device sockets and kept Webapp sockets run on (gateway.restart_turn_handoff_per_turn).
        scopes = getattr(handle.api, "scopes", None) or {}

        def kept(task) -> bool:
            scope = scopes.get(task) or {}
            kept_socket = scope.get(KEPT_SCOPE_KEY)
            return turn_carry.keeps_socket(runner, scope) or (kept_socket is not None and kept_socket.is_set())
        tasks = {task for task in tasks if not kept(task)}
    if tasks:
        _done, pending = await asyncio.wait(tasks, timeout=max(0.0, timeout))
        if pending:
            logging.getLogger("uvicorn.error").addFilter(_report_listener_error)
            for task in pending:
                task.cancel(_READ_SHUTDOWN)
            logger.debug("Cancelled %d gateway API request(s) still running before the stores close", len(pending))
            if unwind_timeout is None:
                await asyncio.gather(*pending, return_exceptions=True)
            else:
                _unwound, stuck = await asyncio.wait(pending, timeout=max(0.0, unwind_timeout))
                if stuck:
                    logger.info("Left %d cancelled gateway API request(s) in worker threads to end on their own",
                                len(stuck))
    await handle.app.close()


def _embedded_chat_enabled() -> bool:
    """``web_server._DASHBOARD_EMBEDDED_CHAT_ENABLED`` without importing the dashboard (always True
    unless a loaded dashboard says otherwise)."""
    web = sys.modules.get("hermes_cli.web_server")
    return True if web is None else bool(getattr(web, "_DASHBOARD_EMBEDDED_CHAT_ENABLED", True))


def _restart_wait_read(runner, scope) -> bool:
    from gateway.drain_control import restart_wait_read
    return scope['type'] == 'http' and restart_wait_read(runner, scope.get('method'), scope.get('path'))


def _handover_read(runner, scope) -> bool:
    from gateway.drain_control import handover_read
    return scope['type'] == 'http' and handover_read(runner, scope.get('method'), scope.get('path'))


_START_HOLD_POLL_S = 0.02
#: Marks the scope of a request a restart stop holds for the successor (restart_listener_hold_seconds).
HELD_SCOPE_KEY = 'hermes.listener_held'
#: ``gateway.restart_socket_close_delay_seconds``: the scope of a Webapp socket kept through the restart
#: wait carries the event that ends its session where the stop would close its connection.
PARKED_SCOPE_KEY = 'hermes.socket_parked'
#: ``gateway.restart_turn_handoff_per_turn``: set when a carrier keeps a parked socket's session past the seal.
KEPT_SCOPE_KEY = 'hermes.socket_kept'
#: ``[loop time]`` of the last frame a kept socket sent its client.
KEPT_SENT_KEY = 'hermes.socket_kept_sent'
#: Set when the client of a kept socket sent a request (it is answered on its next connection).
KEPT_ASKED_KEY = 'hermes.socket_kept_asked'
#: A kept socket ends once it sent nothing for this long (after the next gateway is ready): its client reconnects
#: between two of its frames, so the carried turns it shows do not pause.
KEPT_IDLE_S = 1.5
#: The send of a kept socket whose client asked for the successor hint (``?successor_hint=1`` on its dial): once the
#: next gateway is ready it gets a ``gateway.successor_ready`` event instead of a close, opens its next socket while
#: this one still streams the carried turns, and closes this one itself (make before break).
KEPT_HINT_KEY = 'hermes.socket_kept_hint'
#: Set when the client of a kept socket closed it.
KEPT_LEFT_KEY = 'hermes.socket_kept_left'
SUCCESSOR_READY_EVENT = 'gateway.successor_ready'
#: Close codes of a socket that ends because its gateway goes away; a parked socket sends 1012 for them.
_RESTART_CLOSE_CODES = frozenset({1000, 1001, 1012, 1013})
_READY_POLL_S = 0.05


def socket_close_delay(runner) -> float:
    """``gateway.restart_socket_close_delay_seconds`` with the hold it builds on, else 0 (off)."""
    from gateway.drain_control import restart_hold_configured
    if not restart_hold_configured(runner):
        return 0.0
    return float(getattr(getattr(runner, 'config', None), 'restart_socket_close_delay_seconds', 0) or 0)


async def await_successor_ready(target, deadline: float) -> bool:
    """Until *deadline* (loop time): ask the successor at *target* for ``/api/health`` until it answers
    200 from the dashboard, not the standby relay temporary health response."""
    from gateway.standby_relay import PROBE_HEADER
    loop = asyncio.get_running_loop()
    host, port = target
    while loop.time() < deadline:
        writer = None
        try:
            reader, writer = await asyncio.wait_for(asyncio.open_connection(host, port),
                                                    max(0.01, min(1.0, deadline - loop.time())))
            # The address dialed as the Host: a loopback listener refuses any other name (400), and the
            # carrier's same-namespace probe (gateway.restart_turn_handoff_per_turn) dials one.
            authority = f'[{host}]:{port}' if ':' in str(host) else f'{host}:{port}'
            writer.write(f'GET /api/health HTTP/1.1\r\nHost: {authority}\r\n'.encode()
                         + PROBE_HEADER + b': 1\r\nConnection: close\r\n\r\n')
            await writer.drain()
            status = await asyncio.wait_for(reader.readline(), max(0.01, deadline - loop.time()))
            if status.split(b' ')[1:2] == [b'200']:
                return True
        except (TimeoutError, OSError):
            pass
        finally:
            if writer is not None:
                writer.close()
        await asyncio.sleep(min(_READY_POLL_S, max(0.0, deadline - loop.time())))
    return False


_HEALTH_PATHS = frozenset({'/api/health', '/health'})


def _start_hold_health(runner, scope) -> bool:
    """A health read while ``gateway.listener_start_hold_seconds`` holds a starting gateway's requests."""
    hold = float(getattr(getattr(runner, 'config', None), 'listener_start_hold_seconds', 0) or 0)
    return (hold > 0 and scope['type'] == 'http' and scope.get('method') in ('GET', 'HEAD')
            and scope.get('path') in _HEALTH_PATHS and not getattr(runner, '_draining', False))


def _start_carry_request(runner, scope) -> bool:
    from gateway.turn_carry import configured
    if (not configured(runner) or getattr(runner, '_draining', False)
            or 'device' not in (getattr(runner.config, 'restart_wait_plugin_sockets', None) or ())):
        return False
    path = scope.get('path')
    if scope['type'] == 'websocket':
        if path != '/api/ws':
            return path == '/api/plugins/device/ws'
        from starlette.requests import HTTPConnection
        from hermes_cli.web_server_boundary import _gateway_ws_ticket_from_subprotocol
        ws = HTTPConnection(scope)
        return (ws.query_params.get('native_dial') == 'browser'
                and ws.query_params.get('successor_hint') == '1'
                and 'internal' not in ws.query_params and bool(ws.headers.get('origin'))
                and _gateway_ws_ticket_from_subprotocol(ws)[1] == 'ok')
    if scope.get('method') == 'GET':
        return path == '/api/plugins/device/info'
    if scope.get('method') != 'POST':
        return False
    if path == '/auth/password-login':
        return True
    from urllib.parse import parse_qs
    from hermes_cli.web_session_sockets import GATEWAY_SOCKET
    return (path == '/api/webapp/socket-ticket'
            and parse_qs(scope.get('query_string', b'').decode('latin-1')).get('socket') == [GATEWAY_SOCKET])


async def _refuse_released_rpc(message, send) -> bool:
    try:
        request = json.loads(message.get('text') or message.get('bytes') or '')
    except (ValueError, RecursionError):
        return False
    if not isinstance(request, dict) or not request.get('method') or type(request.get('id')) not in (str, int):
        return False
    reply = {'jsonrpc': '2.0', 'id': request['id'], 'error': {
        'code': 4001, 'message': 'runtime_draining', 'data': {'reason': 'runtime_draining', 'admitted': False}}}
    await send({'type': 'websocket.send', 'text': json.dumps(reply)})
    return True


class _StartupEnded(Exception):
    pass


async def _hold_while_starting(runner, descriptor, *, successor=False, authority_only=False) -> None:
    """``gateway.listener_start_hold_seconds``: a request that reaches a starting gateway waits for
    READY, up to that bound, instead of the not-ready answer. A stop that begins meanwhile ends the
    wait at once."""
    hold = float(getattr(getattr(runner, 'config', None), 'listener_start_hold_seconds', 0) or 0)
    if successor:
        hold = max(hold, float(getattr(runner.config, 'restart_listener_hold_seconds', 0) or 0))
    if hold <= 0:
        return
    loop = asyncio.get_running_loop()
    deadline = loop.time() + hold
    while (descriptor['state'] == 'starting' and not getattr(runner, '_draining', False)
           and (not authority_only or getattr(runner, '_awaiting_authority', False))
           and loop.time() < deadline):
        await asyncio.sleep(min(_START_HOLD_POLL_S, max(0.0, deadline - loop.time())))


def _restart_wait_sign_in(runner, scope) -> bool:
    from gateway.drain_control import restart_wait_sign_in
    return scope['type'] == 'http' and restart_wait_sign_in(runner, scope.get('method'), scope.get('path'))


def _restart_wait_plugin_socket(runner, scope) -> bool:
    from gateway.drain_control import restart_wait_plugin_socket
    return restart_wait_plugin_socket(runner, scope['type'], scope.get('path'))


def _restart_wait_socket_ticket(runner, scope) -> bool:
    from gateway.drain_control import restart_wait_socket_ticket
    return scope['type'] == 'http' and restart_wait_socket_ticket(
        runner, scope.get('method'), scope.get('path'), scope.get('query_string', b'').decode('latin-1'))


class GatewayRuntimeAPI:
    """Redeem private local tickets at the existing WS subprotocol boundary.

    Other credentials and HTTP routes retain the complete dashboard gate. Local
    bootstrap never grants an exposure/worker ticket interactive permissions.
    *web_app* is the dashboard mount (or any object whose ``state`` carries the listener's
    ``bound_host`` / ``auth_required`` / ``trusted_public_hosts``).
    """
    def __init__(self, app, runner, web_app):
        self.app, self.runner, self.web_app = app, runner, web_app
        #: Tasks of the requests in progress (``end_gateway_api_reads`` waits for them).
        self.inflight: set = set()
        #: The scope of each request in progress (``gateway.restart_turn_handoff_per_turn``: a carrier keeps its
        #: device plugin sockets through the seal until its processes were handed over).
        self.scopes: dict = {}
        #: ``gateway.restart_turn_handoff_per_turn``: where to ask whether the next gateway is ready when no
        #: relay target is known (it binds this listener's own address in this network namespace).
        self.ready_probe = None
        self.kept_endings: set = set()
        self._kept_tasks: set = set()
        self.kept_release = asyncio.Event()
        #: Set by :func:`seal_gateway_api`: only a restart stop's handover reads are served.
        self.sealed = False
        #: ``gateway.restart_listener_hold_seconds``: tasks of the requests held for the successor,
        #: the successor's address once the profile is released (False: there is none), and until
        #: when a forward may retry its connect.
        self.held: set = set()
        self.successor = None
        self.forward_deadline = 0.0
        self._released: asyncio.Event | None = None
        #: ``gateway.restart_socket_close_delay_seconds``: set once parked sockets may close.
        self._sockets_may_close: asyncio.Event | None = None
        self._settle_task: asyncio.Task | None = None
        #: True once the successor answered ready (the close gate also opens when it never did).
        self.successor_ready = False

    async def __call__(self, scope, receive, send):
        # The gateway promises both health spellings, but the dashboard serves
        # only /api/health. A /login redirect would wait behind the start hold.
        if scope['type'] == 'http' and scope.get('method') == 'GET' and scope.get('path') == '/health':
            scope = dict(scope, path='/api/health', raw_path=b'/api/health')
        task = asyncio.current_task()
        self.inflight.add(task)
        self.scopes[task] = scope
        try:
            if scope['type'] in ('http', 'websocket'):
                name = 'gateway.asgi.websocket' if scope['type'] == 'websocket' else 'gateway.asgi.http'
                return await phase_steps(name, self._call(scope, receive, send))
            return await self._call(scope, receive, send)
        finally:
            self.inflight.discard(task)
            self.scopes.pop(task, None)

    def forward_to(self, target, seconds: float = 0.0) -> None:
        """The profile is released: held requests, and every later one, go to the successor at
        *target* for *seconds*; with no *target* the held ones get the refusal they were spared."""
        self.forward_deadline = asyncio.get_running_loop().time() + max(0.0, seconds)
        self.successor = tuple(target) if target is not None else False
        if self._released is not None:
            self._released.set()
        delay = socket_close_delay(self.runner)
        if delay > 0 and self._settle_task is None:
            self._settle_task = asyncio.create_task(
                self._settle_successor(self.successor or self.ready_probe or None, delay))

    def keep_until_idle(self, scope) -> None:
        """``gateway.restart_turn_handoff_per_turn``: a kept socket's session ends once the next gateway is ready
        (the close gate) and then the first of: the socket sent nothing for :data:`KEPT_IDLE_S`; its client sent a
        request; a carried turn moved to the next gateway (:meth:`end_kept`, whose frames its client gets only
        there); the relay window (``gateway.restart_listener_relay_seconds``) passed; the hold's bound passed. Its
        close frame follows as for any parked socket."""
        ending = scope[PARKED_SCOPE_KEY]
        self.kept_endings.add(ending)
        loop = asyncio.get_running_loop()
        config = getattr(self.runner, 'config', None)
        bound = float(getattr(config, 'restart_listener_hold_seconds', 0) or 0)
        window = float(getattr(config, 'restart_listener_relay_seconds', 0) or 0)
        started = loop.time()

        asked = scope[KEPT_ASKED_KEY]

        async def end():
            try:
                await asyncio.wait_for(self._close_gate().wait(), max(0.0, bound))
                last = loop.time()
                stop_at = min(started + bound, last + max(window, KEPT_IDLE_S))
                if await self._hint_successor(scope):
                    # The client moves to the next gateway itself and closes this socket; until then it streams on.
                    # A request it still sends here ends it as before, and so does the end of the relay window.
                    left = scope[KEPT_LEFT_KEY]
                    wakes = {asyncio.ensure_future(asked.wait()), asyncio.ensure_future(left.wait()),
                             asyncio.ensure_future(ending.wait())}
                    try:
                        await asyncio.wait(wakes, timeout=max(0.0, stop_at - loop.time()),
                                           return_when=asyncio.FIRST_COMPLETED)
                    finally:
                        for wake in wakes:
                            wake.cancel()
                    return
                while not ending.is_set() and not self.kept_release.is_set() and not asked.is_set():
                    now = loop.time()
                    quiet = now - scope[KEPT_SENT_KEY][0]
                    if quiet >= KEPT_IDLE_S or now >= stop_at:
                        break
                    wakes = {asyncio.ensure_future(self.kept_release.wait()), asyncio.ensure_future(asked.wait())}
                    try:
                        await asyncio.wait(wakes, timeout=min(KEPT_IDLE_S - quiet, stop_at - now) + 0.01,
                                           return_when=asyncio.FIRST_COMPLETED)
                    finally:
                        for wake in wakes:
                            wake.cancel()
            except (TimeoutError, asyncio.CancelledError):
                pass
            finally:
                ending.set()
                self.kept_endings.discard(ending)
        task = asyncio.ensure_future(end())
        self._kept_tasks.add(task)
        task.add_done_callback(self._kept_tasks.discard)

    async def _hint_successor(self, scope) -> bool:
        """Send a kept socket whose client asked for it the ``gateway.successor_ready`` event, with the next gateway's
        listener address when it runs in another network namespace. False when the client did not ask, the next
        gateway never answered ready, or the send failed."""
        hint = scope.get(KEPT_HINT_KEY)
        if hint is None or not self.successor_ready or scope[KEPT_LEFT_KEY].is_set():
            return False
        payload = {}
        if self.successor:
            host, port = self.successor[0], self.successor[1]
            payload = {'host': str(host), 'port': int(port)}
        frame = {'jsonrpc': '2.0', 'method': 'event',
                 'params': {'type': SUCCESSOR_READY_EVENT, 'session_id': '', 'payload': payload}}
        try:
            await hint({'type': 'websocket.send', 'text': json.dumps(frame)})
        except Exception:
            logger.debug('Could not send the successor hint', exc_info=True)
            return False
        return True

    def end_kept(self) -> None:
        """Every kept socket ends once the close gate opened (a carried turn moved to the next gateway)."""
        self.kept_release.set()

    def end_kept_now(self) -> None:
        """The carry is over: every kept socket's session ends now (before the stores close)."""
        self.kept_release.set()
        for ending in list(self.kept_endings):
            ending.set()

    def _close_gate(self) -> asyncio.Event:
        if self._sockets_may_close is None:
            self._sockets_may_close = asyncio.Event()
        return self._sockets_may_close

    async def _settle_successor(self, target, delay: float) -> None:
        """Parked sockets close *delay* seconds after the successor answered ready, so the new dials
        of their clients reach the successor's own listener, not this one's relay."""
        try:
            if target is not None and await await_successor_ready(target, self.forward_deadline):
                self.successor_ready = True
                await asyncio.sleep(delay)
        except Exception:
            logger.debug('Waiting for the next gateway to be ready failed', exc_info=True)
        finally:
            self._close_gate().set()

    def _parked(self, scope, receive, send):
        """``gateway.restart_socket_close_delay_seconds``: a Webapp socket kept through the restart wait.
        Where the stop would close it, its session ends (the app gets a disconnect and runs its usual
        teardown, before the stores close), but the close frame waits until the successor is ready, then
        goes out as 1012. Frames the client sends meanwhile are never read."""
        ending = asyncio.Event()
        scope[PARKED_SCOPE_KEY] = ending
        # gateway.restart_turn_handoff_per_turn: set instead of *ending* at the seal of a carrier. The socket keeps
        # its session, so the frames of the turns the carrier still runs reach the client without a pause, until
        # :meth:`keep_until_idle` ends it. A frame the client sends meanwhile is not served: the session ends as soon
        # as the next gateway is ready (the client sends the request again on its next connection, there).
        kept = asyncio.Event()
        scope[KEPT_SCOPE_KEY] = kept
        scope[KEPT_SENT_KEY] = [asyncio.get_running_loop().time()]
        scope[KEPT_ASKED_KEY] = asyncio.Event()
        scope[KEPT_LEFT_KEY] = asyncio.Event()
        if b'successor_hint=1' in (scope.get('query_string') or b'').split(b'&'):
            scope[KEPT_HINT_KEY] = send
        client_left = False
        runner = self.runner

        def stopping() -> bool:
            return bool(getattr(runner, '_restart_requested', False)) and not getattr(runner, '_running', True)

        async def receive_parked():
            nonlocal client_left
            while not ending.is_set():
                step = asyncio.ensure_future(receive())
                end = asyncio.ensure_future(ending.wait())
                try:
                    await asyncio.wait({step, end}, return_when=asyncio.FIRST_COMPLETED)
                finally:
                    end.cancel()
                if step.done():
                    message = step.result()
                    if message.get('type') == 'websocket.disconnect':
                        scope[KEPT_LEFT_KEY].set()
                    if message.get('type') == 'websocket.disconnect' and not stopping():
                        client_left = True
                    if not kept.is_set() or message.get('type') == 'websocket.disconnect':
                        return message
                    if (KEPT_HINT_KEY in scope and b'retry_released=1' in (scope.get('query_string') or b'').split(b'&')
                            and await _refuse_released_rpc(message, send)):
                        continue
                    scope[KEPT_ASKED_KEY].set()
                    await ending.wait()
                    return {'type': 'websocket.disconnect', 'code': 1012}
                step.cancel()
                await asyncio.wait({step})
            return {'type': 'websocket.disconnect', 'code': 1012}

        async def send_parked(message):
            if message.get('type') == 'websocket.close' and stopping() and not client_left:
                code = message.get('code') or 1000
                await self._await_close_gate(scope)
                message = {**message, 'code': 1012 if code in _RESTART_CLOSE_CODES else code}
            elif kept.is_set() and message.get('type') == 'websocket.send':
                scope[KEPT_SENT_KEY][0] = asyncio.get_running_loop().time()
            await send(message)

        return receive_parked, send_parked

    async def _await_close_gate(self, scope) -> None:
        """Hold a parked socket's close like a held request (the stop's read cut and the seal skip it),
        until the successor is ready or the hold's bound passes."""
        scope[HELD_SCOPE_KEY] = True
        task = asyncio.current_task()
        self.held.add(task)
        try:
            bound = float(getattr(self.runner.config, 'restart_listener_hold_seconds', 0) or 0)
            await asyncio.wait_for(self._close_gate().wait(), max(0.0, bound))
        except TimeoutError:
            pass
        finally:
            self.held.discard(task)

    async def _forward_held(self, scope, receive, send) -> bool:
        """``gateway.restart_listener_hold_seconds``: a restart stop holds a request it would refuse
        until the profile is released and forwards it to the successor. False (refuse as before)
        without the key, without a successor, or once the bound passed."""
        from gateway.drain_control import restart_hold_configured
        if (scope['type'] not in {'http', 'websocket'} or not restart_hold_configured(self.runner)
                or not getattr(self.runner, '_restart_requested', False)):
            return False
        target = await self._await_successor(
            scope, float(getattr(self.runner.config, 'restart_listener_hold_seconds', 0) or 0))
        if target is None:
            return False
        from gateway.listener_forward import forward
        await forward(scope, receive, send, target, self.forward_deadline)
        return True

    async def _hold_or_refuse(self, scope, receive, send, state='draining'):
        """:meth:`_forward_held`, else the not-ready answer (WebSocket: close 1013)."""
        if await self._forward_held(scope, receive, send):
            return
        if scope['type'] == 'websocket':
            await send({'type': 'websocket.close', 'code': 1013})
        elif scope['type'] == 'http':
            from starlette.responses import JSONResponse
            await JSONResponse({'error': 'gateway_not_ready', 'state': state}, status_code=503)(
                scope, receive, send)

    async def _await_successor(self, scope, seconds):
        scope[HELD_SCOPE_KEY] = True  # seal_gateway_api leaves its connection open
        task = asyncio.current_task()
        self.held.add(task)
        if self.successor is None:
            if self._released is None:
                self._released = asyncio.Event()
            try:
                await asyncio.wait_for(self._released.wait(), max(0.0, seconds))
            except TimeoutError:
                self.held.discard(task)
                return None
        return self.successor or None

    async def _serve_sealed(self, scope, receive, send):
        """A sealed listener serves the handover's reads (the dashboard's while the stores are open,
        health itself once they close) and refuses everything else."""
        from gateway.drain_control import HANDOVER_HEALTH
        from starlette.responses import JSONResponse
        if _handover_read(self.runner, scope):
            if getattr(self.runner, '_listener_handover', None) != HANDOVER_HEALTH:
                return await self.app(scope, receive, send)
            from hermes_cli.version_info import get_version_info
            info = get_version_info()
            return await JSONResponse({
                'ok': True, 'version': info.base_version, 'displayVersion': info.display_version,
                'commit': info.commit, 'auth_required': bool(getattr(self.web_app.state, 'auth_required', False)),
            })(scope, receive, send)
        return await self._hold_or_refuse(scope, receive, send)

    async def _call(self, scope, receive, send):
        if self.successor and scope['type'] in {'http', 'websocket'}:
            # Released: everything this listener still gets (on a connection it already had) goes on.
            from gateway.listener_forward import forward
            return await forward(scope, receive, send, self.successor, self.forward_deadline)
        if self.sealed:
            return await self._serve_sealed(scope, receive, send)
        if scope['type'] != 'websocket' or scope.get('path') != '/api/ws':
            return await self._serve(scope, receive, send)
        started = accepted = False

        async def send_watched(message):
            nonlocal started, accepted
            started = True
            accepted = accepted or message.get('type') == 'websocket.accept'
            await send(message)
            if message.get('type') == 'websocket.accept' and scope.get('hermes.starting_successor'):
                descriptor = self.runner.session_runtime_descriptor
                await _hold_while_starting(self.runner, descriptor, successor=True)
                if descriptor['state'] != 'ready' or self.runner._draining:
                    await send({'type': 'websocket.close', 'code': 1013})
                    raise _StartupEnded

        try:
            return await self._serve(scope, receive, send_watched)
        except _StartupEnded:
            return
        except Exception as exc:
            # Uvicorn answers an upgrade that raised before accept with HTTP 500 and logs it only to
            # its own logger, never gateway.log: the dialing cron worker or managed worker sees a bare
            # InvalidStatus (#139922). Name the cause here; uvicorn still sends the 500, but only when
            # nothing was sent yet: a handler that had closed the upgrade already got its 403 out.
            if not accepted:
                logger.error('Gateway refused a session WebSocket upgrade from %s %s: %s: %s',
                             scope.get('hermes.gateway_socket_peer') or scope.get('client'),
                             'after its handler had refused it' if started else 'with HTTP 500',
                             type(exc).__name__, exc, exc_info=True)
            raise

    async def _serve(self, scope, receive, send):
        descriptor = getattr(self.runner, 'session_runtime_descriptor', None)
        if scope['type'] not in {'http', 'websocket'} or descriptor is None:
            return await self.app(scope, receive, send)
        if descriptor['state'] == 'starting':
            if _start_hold_health(self.runner, scope):
                # A held start can take seconds (the subagents and processes a predecessor handed over): health
                # answers now, or the readiness probe fails and the pod leaves the Service meanwhile.
                return await self.app(scope, receive, send)
            if _start_carry_request(self.runner, scope):
                if scope.get('path') not in {'/api/plugins/device/info', '/api/plugins/device/ws'}:
                    await _hold_while_starting(self.runner, descriptor, successor=True, authority_only=True)
                    if getattr(self.runner, '_awaiting_authority', False) or self.runner._draining:
                        return await self._hold_or_refuse(scope, receive, send)
                if scope.get('path') != '/api/ws':
                    scope['hermes.gateway_socket_peer'] = scope.get('client')
                    return await self.app(scope, receive, send)
                scope['hermes.starting_successor'] = True
            else:
                await _hold_while_starting(self.runner, descriptor)
        draining_socket = (descriptor['state'] in {'ready', 'draining'}
            and (self.runner._draining or descriptor['state'] == 'draining')
            and scope['type'] == 'websocket' and scope['path'] == '/api/ws')
        if ((descriptor['state'] != 'ready' or self.runner._draining) and not draining_socket
                and not scope.get('hermes.starting_successor')
                and not _restart_wait_read(self.runner, scope)
                and not _handover_read(self.runner, scope)
                and not _restart_wait_socket_ticket(self.runner, scope)
                and not _restart_wait_plugin_socket(self.runner, scope)
                and not _restart_wait_sign_in(self.runner, scope)):
            if await self._forward_held(scope, receive, send):
                return
            if scope['type'] == 'websocket':
                await send({'type': 'websocket.close', 'code': 1013})
            else:
                from starlette.responses import JSONResponse
                await JSONResponse({'error': 'gateway_not_ready', 'state': descriptor['state']},
                                   status_code=503)(scope, receive, send)
            return
        # Capture before Uvicorn's proxy middleware rewrites scope.client (native grants, both kinds).
        scope['hermes.gateway_socket_peer'] = scope.get('client')
        from gateway.run_idle_exit import attached_client, note_client_activity
        if scope['type'] != 'websocket' or scope['path'] != '/api/ws':
            note_client_activity(self.runner)  # dashboard/API traffic keeps an idle-exit gateway up
            return await self.app(scope, receive, send)
        original_receive = receive
        allow_draining = False
        admitted_in_wait = kept_in_wait = False
        from gateway.drain_control import restart_wait_open

        async def receive_admitted():
            message = await original_receive()
            # Only a socket admitted INTO the restart wait (to answer a parked prompt) outlives it. One
            # opened before the wait is cut as before: its client reconnects to the next owner, and a
            # held one (a kanban worker polling its card) would otherwise pin the drain to its cap.
            # With gateway.restart_listener_hold_seconds a Webapp socket opened before the wait is kept
            # too: it already passed the same gate a dial-back in the wait would.
            if (scope.get('hermes.starting_successor') and message.get('type') == 'websocket.connect'
                    and descriptor['state'] == 'starting' and not self.runner._draining):
                return message
            kept_socket = scope.get(KEPT_SCOPE_KEY)
            if kept_socket is not None and kept_socket.is_set():
                return message  # a carrier's kept socket (the parked receive holds it; never served)
            if ((descriptor['state'] != 'ready' or self.runner._draining) and not allow_draining
                    and not ((admitted_in_wait or kept_in_wait) and restart_wait_open(self.runner))):
                return {'type': 'websocket.disconnect', 'code': 1013}
            return message

        receive = receive_admitted
        from starlette.websockets import WebSocket
        from hermes_cli.web_server_boundary import (
            _gateway_ws_ticket_from_subprotocol, ws_client_reason, ws_host_origin_reason,
        )
        state = getattr(self.web_app, 'state', None)
        scope['app'] = self.web_app
        ws = WebSocket(scope, receive, send)
        ticket, reason = _gateway_ws_ticket_from_subprotocol(ws)
        # Native grants are loopback-only, so a remote ticket is the Webapp's (the mobile app sends no
        # Origin, #147361). Origin is client-controlled, so this reaches no gate an Origin could not.
        native_peer = bool(ws.client) and ws.client.host in {'127.0.0.1', '::1'}
        if reason == 'none' or ws.headers.get('origin') or (reason == 'ok' and not native_peer):
            from gateway.drain_control import restart_hold_configured
            if draining_socket or restart_hold_configured(self.runner):
                # Let a Webapp tab's ticket reach its normal upgrade gate during restart wait: only a
                # surface that mints browser tickets redeems one there (elsewhere the loopback gate
                # takes ``?token=``).
                from hermes_cli.web_server_surface import policy
                webapp_socket = (reason == 'ok' and 'internal' not in ws.query_params
                                 and policy(state).gateway_ticket)
                kept_in_wait = webapp_socket and not draining_socket
                admitted_in_wait = webapp_socket and restart_wait_open(self.runner)
                if draining_socket and not admitted_in_wait:
                    return await self._hold_or_refuse(scope, original_receive, send)
                if webapp_socket and socket_close_delay(self.runner) > 0:
                    receive, send = self._parked(scope, receive, send)
            return await self.app(scope, receive, send)
        if (reason != 'ok' or not _embedded_chat_enabled()
                or ws_host_origin_reason(ws, state) is not None or ws_client_reason(ws, state) is not None
                or ws.headers.get('origin') or not native_peer):
            await ws.close(code=4403)
            return
        operator = True
        try:
            grant = self.runner.session_ticket_store.redeem(ticket, profile_id=None, purpose='interactive')
        except PermissionError:
            operator = False
            try:
                grant = self.runner.session_ticket_store.redeem(ticket, profile_id=None, purpose='worker-adoption')
            except PermissionError:
                # Browser/OAuth tickets have a separate issuer.
                if draining_socket:
                    await ws.close(code=1013)
                    return
                return await self.app(scope, receive, send)
        allow_draining = not operator
        # Decided here, at admission, not at the mint: a restart wait that opened after the client's
        # discovery still refuses the machine poller that asked to stay out of it (a Kanban worker),
        # which would otherwise hold the turn the wait is waiting on.
        admitted_in_wait = restart_wait_open(self.runner) and not grant.get('refuse_restart_wait')
        # A restart's after-turn wait still owns its turns: an interactive client attaches to answer
        # a parked approval/clarify (#139041); stop() closes this window.
        def refused() -> bool:
            return ((descriptor['state'] != 'ready' or self.runner._draining) and not allow_draining
                    and not admitted_in_wait)
        if refused():
            await ws.close(code=1013)
            return
        from gateway.session_authorities import authority_for_profile_id
        authority = authority_for_profile_id(self.runner, grant['profile_id'])
        if authority is None:
            await ws.close(code=4403)
            return
        # The ticket names the served profile; this connection binds to that home's authority.
        scope['hermes.session_authority'] = authority
        from gateway.session_contract import CANONICAL_GATEWAY_PROTOCOL
        from gateway.session_authorities import owner_scope
        # Counted before the handler fetch yields: the ticket is already redeemed, so an idle check
        # in between would otherwise see no client and exit under this first connection.
        with attached_client(self.runner):
            handle_ws = await session_socket_handler()
            if refused():  # a drain or stop that began while the handler loaded
                await ws.close(code=1013)
                return
            with owner_scope(authority):
                await handle_ws(ws, auth_identity={'user_id': grant['subject'], 'provider': 'local',
                                                  'profile_id': grant['profile_id'],
                                                  'instance_id': grant['instance_id'],
                                                  'capabilities': grant['capabilities'], 'native_bootstrap': True,
                                                  'profile_scope': grant.get('scope', 'profile')},
                                subprotocol=CANONICAL_GATEWAY_PROTOCOL, operator=operator)
