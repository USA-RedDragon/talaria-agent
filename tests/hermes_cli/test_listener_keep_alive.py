import asyncio
import logging
import socket
import threading
import time

import pytest

from hermes_cli.web_server_lifecycle import build_listener_server

TURNS = 40
IDLE_S = 6.0


@pytest.fixture(autouse=True)
def _uvicorn_loggers():
    saved = {name: (lg.level, lg.propagate, list(lg.handlers))
             for name in ("uvicorn", "uvicorn.access") for lg in (logging.getLogger(name),)}
    yield
    for name, (level, propagate, handlers) in saved.items():
        logger = logging.getLogger(name)
        logger.handlers[:] = handlers
        logger.setLevel(level)
        logger.propagate = propagate


async def _app(scope, receive, send):
    if scope["type"] != "http":
        return
    await receive()
    await send({"type": "http.response.start", "status": 200,
                "headers": [(b"content-type", b"text/plain"), (b"content-length", b"2")]})
    await send({"type": "http.response.body", "body": b"ok"})


def _serve():
    config, server = build_listener_server(_app, "127.0.0.1", 0, auth_required=False, lifespan="off")
    registers = []
    ready = threading.Event()

    async def main():
        loop = asyncio.get_running_loop()
        selector = loop._selector
        real = selector.register

        def register(fileobj, events, data=None):
            registers.append(fileobj)
            return real(fileobj, events, data)

        selector.register = register
        task = asyncio.ensure_future(server.serve())
        while not server.started:
            await asyncio.sleep(.01)
        ready.set()
        await task

    thread = threading.Thread(target=asyncio.run, args=(main(),), daemon=True)
    thread.start()
    assert ready.wait(10)
    port = server.servers[0].sockets[0].getsockname()[1]
    return config, server, thread, port, registers


def _get(sock):
    sock.sendall(b"GET / HTTP/1.1\r\nHost: 127.0.0.1\r\n\r\n")
    data = b""
    while not data.endswith(b"ok"):
        chunk = sock.recv(4096)
        if not chunk:
            return False
        data += chunk
    return data.startswith(b"HTTP/1.1 200")


def test_turn_end_requests_reuse_the_idle_connections():
    config, server, thread, port, registers = _serve()
    try:
        socks = [socket.create_connection(("127.0.0.1", port)) for _ in range(TURNS)]
        assert all(_get(s) for s in socks)
        first = len(registers)
        time.sleep(IDLE_S)
        reconnects = 0
        for i, s in enumerate(socks):
            try:
                ok = _get(s)
            except OSError:
                ok = False
            if not ok:
                s.close()
                socks[i] = s = socket.create_connection(("127.0.0.1", port))
                reconnects += 1
                assert _get(s)
        added = len(registers) - first
        print(f"keep_alive={config.timeout_keep_alive}s first={first} after_idle={added} reconnects={reconnects}")
        assert reconnects == 0 and added <= 2, (reconnects, added)
    finally:
        for s in socks:
            s.close()
        server.should_exit = True
        thread.join(10)


@pytest.mark.parametrize("host", ["127.0.0.1", "0.0.0.0"])
def test_listener_keeps_idle_connections_longer_than_hub_clients(host):
    config, _server = build_listener_server(_app, host, 0, auth_required=host != "127.0.0.1")
    assert config.timeout_keep_alive > 90
