"""A huge frame must not hold the gateway loop: 30,002 rows resumed by three viewers answered 12.8 MB each,
and ``json.dumps`` (0.68 s) and permessage-deflate (0.4-1.3 s) of each ran on the loop thread (stall and
cpu-burst reports of 2026-12-14). The reply is encoded in slices the loop interleaves with its other work, and
the deflate of a large frame runs on a worker thread (zlib releases the GIL), in wire order.
"""
from __future__ import annotations

import asyncio
import json
import random
import threading
import time

import pytest

from tui_gateway.ws import WSTransport

LOOP_LAG_BOUND_S = 0.1


def _rows(n: int, seed: int = 1) -> list[dict]:
    rng = random.Random(seed)
    return [{'role': 'user' if i % 2 == 0 else 'assistant', 'row_id': i, 'content': f'R{i} ' + rng.randbytes(180).hex(),
             'timestamp': 1.5e9 + i, 'nested': {'ok': True, 'none': None, 'ünï': 'cödé ☃'}} for i in range(n)]


class _Ticker:
    """Measures how late the loop runs a 5 ms timer."""

    def __init__(self) -> None:
        self.lags: list[float] = []
        self._run = True

    async def _tick(self) -> None:
        last = time.perf_counter()
        while self._run:
            await asyncio.sleep(0.005)
            now = time.perf_counter()
            self.lags.append(now - last - 0.005)
            last = now

    async def __aenter__(self):
        self._task = asyncio.ensure_future(self._tick())
        await asyncio.sleep(0.02)
        return self

    async def __aexit__(self, *exc) -> None:
        self._run = False
        await self._task

    @property
    def worst(self) -> float:
        return max(self.lags)


class _Ws:
    def __init__(self) -> None:
        self.sent: list[str] = []

    async def send_text(self, line: str) -> None:
        await asyncio.sleep(0)
        self.sent.append(line)


@pytest.mark.asyncio
async def test_a_huge_reply_is_encoded_without_holding_the_loop() -> None:
    frame = {'jsonrpc': '2.0', 'id': 7, 'result': {'messages': _rows(60_000), 'message_count': 60_000}}
    expected = json.dumps(frame, ensure_ascii=False)
    assert len(expected) > 25_000_000
    ws = _Ws()
    transport = WSTransport(ws, asyncio.get_running_loop(), peer='t')
    async with _Ticker() as ticker:
        await transport.write_async(frame)
    assert ws.sent == [expected]
    assert ticker.worst < LOOP_LAG_BOUND_S, ticker.worst


@pytest.mark.asyncio
async def test_replies_and_events_keep_their_order_around_a_huge_reply() -> None:
    ws = _Ws()
    transport = WSTransport(ws, asyncio.get_running_loop(), peer='t')
    big = {'jsonrpc': '2.0', 'id': 1, 'result': {'messages': _rows(20_000)}}
    small = {'jsonrpc': '2.0', 'id': 2, 'result': {'ok': True}}
    event = {'jsonrpc': '2.0', 'method': 'event', 'params': {'type': 'message.complete', 'n': 1}}
    token = {'jsonrpc': '2.0', 'method': 'event', 'params': {'type': 'message.delta', 'n': 0}}
    assert transport.write(token)
    await asyncio.gather(transport.write_async(big), transport.write_async(small), transport.write_async(event))
    assert ws.sent == [json.dumps(frame, ensure_ascii=False) for frame in (token, big, small, event)]


@pytest.mark.asyncio
async def test_cancel_during_large_reply_encoding_does_not_send_and_releases_writer(monkeypatch) -> None:
    from types import SimpleNamespace

    from tui_gateway import frame_encode, ws as ws_module

    started = asyncio.Event()
    clock = 0.0
    finished = False

    def advance() -> float:
        nonlocal clock
        started.set()
        clock += 2 * frame_encode.SLICE_S  # force a yield in the real encoder before it can finish
        return clock

    async def observe_encoding(*args) -> str:
        nonlocal finished
        payload = await frame_encode.encode_frame_sliced(*args)
        finished = True
        return payload

    monkeypatch.setattr(frame_encode, 'time', SimpleNamespace(perf_counter=advance))
    monkeypatch.setattr(ws_module, 'encode_frame_sliced', observe_encoding)
    ws = _Ws()
    transport = WSTransport(ws, asyncio.get_running_loop(), peer='t')
    big = {'jsonrpc': '2.0', 'id': 1, 'result': {'messages': _rows(2000)}}
    event = {'jsonrpc': '2.0', 'method': 'event', 'params': {'type': 'message.complete', 'n': 1}}
    reply = asyncio.create_task(transport.write_async(big))
    await asyncio.wait_for(started.wait(), timeout=5)
    assert not ws.sent
    assert not reply.done()
    reply.cancel()
    with pytest.raises(asyncio.CancelledError):
        await reply
    assert not finished, 'cancelled only after encoding had finished'
    assert await asyncio.wait_for(transport.write_async(event), timeout=5)
    assert ws.sent == [json.dumps(event, ensure_ascii=False)]


@pytest.mark.asyncio
async def test_a_lone_surrogate_in_a_huge_reply_still_sends() -> None:
    rows = _rows(2000)
    rows[1500]['content'] = 'bad \ud83d here'
    ws = _Ws()
    transport = WSTransport(ws, asyncio.get_running_loop(), peer='t')
    await transport.write_async({'jsonrpc': '2.0', 'id': 1, 'result': {'messages': rows}})
    assert transport.closed is False
    assert '\ud83d' not in ws.sent[0] and 'bad \ufffd here' in ws.sent[0]


@pytest.mark.asyncio
async def test_an_unserializable_reply_is_still_an_error_frame() -> None:
    ws = _Ws()
    transport = WSTransport(ws, asyncio.get_running_loop(), peer='t')
    await transport.write_async({'jsonrpc': '2.0', 'id': 9, 'result': {'rows': [{'x': object()}] * 200}})
    reply = json.loads(ws.sent[0])
    assert reply['id'] == 9 and reply['error']['code'] == -32603


@pytest.mark.parametrize('seed', range(25))
def test_the_sliced_encoder_writes_what_json_dumps_writes(seed: int) -> None:
    from tui_gateway.frame_encode import encode_sliced

    rng = random.Random(seed)

    def value(depth: int):
        kind = rng.randrange(9 if depth < 4 else 6)
        if kind == 0:
            return rng.choice([None, True, False])
        if kind == 1:
            return rng.randrange(-10**12, 10**12)
        if kind == 2:
            return rng.random() * 10 ** rng.randrange(-5, 15)
        if kind == 3:
            return rng.choice(['', 'a"b\\c\n\t', 'ünï ☃ 😀', 'x' * rng.randrange(300)])
        if kind == 4:
            return float(rng.randrange(5))
        if kind == 5:
            return rng.choice(['k', 'é'])
        if kind in (6, 7):
            return [value(depth + 1) for _ in range(rng.choice([0, 1, 3, 40, 200]))]
        return {rng.choice(['a', 'b', 'é', '"q"', str(i)]) + str(i): value(depth + 1)
                for i in range(rng.choice([0, 1, 3, 40, 200]))}

    obj = {'jsonrpc': '2.0', 'id': seed, 'result': value(0), 'tuple': (1, [2, (3,)])}
    got = asyncio.run(encode_sliced(obj, slice_s=0.0))  # slice_s 0: yield at every piece
    assert got == json.dumps(obj, ensure_ascii=False)


# ── the deflate of a large frame, on a real uvicorn listener ─────────────────────────────────────────────


def _serve(protocol: str, size_mb: int):
    """A uvicorn server on a free loopback port with permessage-deflate on, whose app sends one text frame."""
    import uvicorn

    payload = json.dumps(_rows(size_mb * 2200, seed=3), ensure_ascii=False)

    async def app(scope, receive, send):
        if scope['type'] != 'websocket':
            return
        await receive()
        await send({'type': 'websocket.accept'})
        await send({'type': 'websocket.send', 'text': payload})
        await send({'type': 'websocket.send', 'text': 'after'})
        await receive()

    config = uvicorn.Config(app, host='127.0.0.1', port=0, log_level='error', lifespan='off', ws=protocol,
                            ws_per_message_deflate=True, ws_max_size=64 * 1024 * 1024)
    return uvicorn.Server(config), payload


@pytest.mark.asyncio
@pytest.mark.parametrize('protocol, offloaded', [
    ('tui_gateway.ws_offloop:OffLoopDeflateProtocol', True),
    ('websockets-sansio', False),
])
async def test_the_deflate_of_a_large_frame_runs_off_the_loop(protocol: str, offloaded: bool) -> None:
    pytest.importorskip('websockets.sync.client')
    from websockets.sync.client import connect

    from agent.phase_cpu import snapshot

    before = snapshot()
    server, payload = _serve(protocol, 12)
    task = asyncio.ensure_future(server.serve())
    for _ in range(200):
        if server.started:
            break
        await asyncio.sleep(0.05)
    assert server.started
    port = server.servers[0].sockets[0].getsockname()[1]
    got: dict = {}

    def client() -> None:
        with connect(f'ws://127.0.0.1:{port}/', compression='deflate', max_size=64 * 1024 * 1024) as conn:
            conn.send('go')
            got['first'] = conn.recv(timeout=60)
            got['second'] = conn.recv(timeout=60)

    thread = threading.Thread(target=client)
    try:
        async with _Ticker() as ticker:
            thread.start()
            while thread.is_alive():
                await asyncio.sleep(0.01)
        assert got['first'] == payload and got['second'] == 'after'  # whole, in wire order
        if offloaded:
            after = snapshot()
            for label in ('gateway.ws.receive', 'gateway.ws.send', 'gateway.ws.deflate'):
                assert after.get(label, {}).get('count', 0) > before.get(label, {}).get('count', 0)
            assert ticker.worst < LOOP_LAG_BOUND_S, ticker.worst
        else:
            assert ticker.worst > 2 * LOOP_LAG_BOUND_S, ('the control no longer stalls the loop', ticker.worst)
    finally:
        server.should_exit = True
        await task
        thread.join(5)


def test_the_gateway_listener_runs_the_protocol_that_deflates_off_the_loop() -> None:
    from hermes_cli.web_server_lifecycle import build_listener_server

    config, _server = build_listener_server(lambda scope, receive, send: None, '0.0.0.0', 0, auth_required=True)
    assert config.ws == 'tui_gateway.ws_offloop:OffLoopDeflateProtocol'
    config.load()
    assert config.ws_protocol_class.__name__ == 'OffLoopDeflateProtocol'


@pytest.mark.asyncio
@pytest.mark.parametrize('compression', [None, 'deflate'])
async def test_direct_ws_preserves_text_opcode_and_utf8_wire_json(compression):
    import uvicorn
    from starlette.websockets import WebSocket
    from websockets.asyncio.client import connect

    from gateway.session_poll_cache import PollCache
    from tui_gateway.transport import EncodedFrame

    dirty = 'ünï ☃ 😀 \ud83d/\udc00 \\ud83d "quote" \\ newline\n tab\t nul\0'
    clean = 'ünï ☃ 😀 \ufffd/\ufffd \\ud83d "quote" \\ newline\n tab\t nul\0'
    page = {'messages': [{'text': dirty}] * 6000}
    clean_page = {'messages': [{'text': clean}] * 6000}
    direct = {'jsonrpc': '2.0', 'id': dirty, 'result': page}
    cache = PollCache()
    cache.put(('transcript', 'a'), 1, page)
    cached = {'jsonrpc': '2.0', 'id': f'cached {dirty}', 'result': cache.get(('transcript', 'a'), 1)}
    event = {'jsonrpc': '2.0', 'method': 'event', 'params': {'type': 'message.complete', 'text': dirty}}
    # Unlike PollCache's result, this pre-serialized event has not been sanitized yet.
    preencoded = EncodedFrame(event)
    preencoded.text = json.dumps(event, ensure_ascii=False)
    expected = [json.dumps(frame, ensure_ascii=False).encode('utf-8') for frame in (
        {'jsonrpc': '2.0', 'id': clean, 'result': clean_page},
        {'jsonrpc': '2.0', 'id': f'cached {clean}', 'result': clean_page},
        {'jsonrpc': '2.0', 'method': 'event', 'params': {'type': 'message.complete', 'text': clean}},
    )]

    async def app(scope, receive, send):
        socket = WebSocket(scope, receive=receive, send=send)
        await socket.accept()
        transport = WSTransport(socket, asyncio.get_running_loop(), peer='test')
        await transport.write_async(direct)
        await transport.write_many_async([cached, preencoded])
        await socket.close()

    config = uvicorn.Config(app, host='127.0.0.1', port=0, log_level='error', lifespan='off',
                            ws='tui_gateway.ws_offloop:OffLoopDeflateProtocol')
    server = uvicorn.Server(config)
    task = asyncio.create_task(server.serve())
    try:
        async with asyncio.timeout(10):
            while not server.started:
                await asyncio.sleep(0.01)
            port = server.servers[0].sockets[0].getsockname()[1]
            async with connect(f'ws://127.0.0.1:{port}/', compression=compression) as connection:
                assert bool(connection.protocol.extensions) is (compression == 'deflate')
                for encoded in expected:
                    text = await connection.recv()
                    assert type(text) is str  # recv() returns bytes for a binary-opcode message
                    assert text.encode('utf-8') == encoded
                await connection.wait_closed()
                assert connection.close_code == 1000
    finally:
        server.should_exit = True
        await task


@pytest.mark.asyncio
async def test_cached_result_reuses_clean_json_but_never_the_request_id(monkeypatch):
    from gateway.session_poll_cache import PollCache
    from tui_gateway import frame_encode

    cache = PollCache()
    page = {'rows': [{'text': 'snow ☃ and a broken surrogate \ud83d'}] * 300}
    cache.put(('transcript', 'a'), 1, page)
    calls = []
    original = frame_encode._sanitize_surrogates

    def counted(text):
        calls.append(len(text))
        return original(text)

    monkeypatch.setattr(frame_encode, '_sanitize_surrogates', counted)
    ws = _Ws()
    transport = WSTransport(ws, asyncio.get_running_loop(), peer='t')
    for rid in (12, 'request ☃', 'bad \ud83d'):
        result = cache.get(('transcript', 'a'), 1)
        frame = {'jsonrpc': '2.0', 'id': rid, 'result': result}
        assert await transport.write_async(frame)
        assert ws.sent[-1] == original(json.dumps({'jsonrpc': '2.0', 'id': rid, 'result': page}, ensure_ascii=False))
        assert await frame_encode.encode_sliced(frame) == json.dumps(frame, ensure_ascii=False)
    assert max(calls, default=0) < 100
