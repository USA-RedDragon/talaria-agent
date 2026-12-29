"""A fanned-out event is JSON-encoded once, however many sockets watch the session.

``FanoutTransport.write`` already encodes each frame (to size it and to freeze it), but it then
decoded it back to a dict and every WebSocket peer encoded that dict again on its drain, so N
viewers cost N + 1 encodes and a decode per streamed delta. The text encoded at admission now
goes to every WebSocket as is; the bytes on the wire are the same.
"""
import asyncio
import json
import threading

import pytest

import tui_gateway.transport as transport_mod
import tui_gateway.ws as ws_mod
from tests.waiting import wait_until
from tui_gateway.transport import FanoutTransport
from tui_gateway.ws import WSTransport


class _Socket:
    def __init__(self):
        self.sent = []

    async def send_text(self, text):
        self.sent.append(text)


class _DictPeer:
    """A non-WebSocket peer (stdio, host relay, test double) still gets a dict."""

    def __init__(self):
        self.frames = []

    def write(self, obj):
        self.frames.append(obj)
        return True

    def close(self):
        pass


def _events():
    return [
        {'jsonrpc': '2.0', 'method': 'event', 'params': {
            'type': 'message.delta', 'session_id': 's', 'payload': {'text': f'tok {i} ü \u2028 "q"', 'n': i / 3}}}
        for i in range(20)
    ] + [{'jsonrpc': '2.0', 'id': 7, 'result': {'nan': float('nan'), 'big': 2 ** 70, 'lone': '\ud800'}}]


def test_one_encode_per_event_and_identical_bytes(monkeypatch):
    calls = []
    real = transport_mod.serialize_frame

    def counting(obj, peer, log):
        calls.append(peer)
        return real(obj, peer, log)

    monkeypatch.setattr(transport_mod, 'serialize_frame', counting)
    monkeypatch.setattr(ws_mod, 'serialize_frame', counting)
    real_dumps = json.dumps
    dumps = []
    monkeypatch.setattr(transport_mod.json, 'dumps', lambda *a, **k: dumps.append(1) or real_dumps(*a, **k))

    loop = asyncio.new_event_loop()
    runner = threading.Thread(target=loop.run_forever, daemon=True)
    runner.start()
    try:
        sockets = [_Socket() for _ in range(3)]
        peers = [WSTransport(sock, loop, peer=f'p{i}') for i, sock in enumerate(sockets)]
        dict_peer = _DictPeer()
        fanout = FanoutTransport(*peers, dict_peer)
        events = _events()
        for event in events:
            fanout.write(event)
        wait_until(lambda: all(len(s.sent) == len(events) for s in sockets) and len(dict_peer.frames) == len(events),
                   timeout=30, what='every peer got every frame')
    finally:
        loop.call_soon_threadsafe(loop.stop)
        runner.join(5)
        loop.close()

    assert len(dumps) == len(events), f'{len(dumps)} encodes for {len(events)} events x {len(peers) + 1} peers'
    assert len(calls) >= len(events)
    expected = [ws_mod._sanitize_ws_text(real_dumps(event, ensure_ascii=False)) for event in events]
    for sock in sockets:
        assert sock.sent == expected
    assert [real_dumps(f, ensure_ascii=False) for f in dict_peer.frames] == [
        real_dumps(e, ensure_ascii=False) for e in events]


def test_a_peers_copy_of_a_frame_is_encoded_afresh():
    import copy
    import pickle

    peer = _DictPeer()
    FanoutTransport(peer).write({'jsonrpc': '2.0', 'method': 'event', 'params': {'type': 'x', 'n': 1}})
    wait_until(lambda: peer.frames, timeout=10, what='the frame delivered')
    frame = peer.frames[0]
    for dup in (frame.copy(), copy.copy(frame), copy.deepcopy(frame), pickle.loads(pickle.dumps(frame))):
        assert type(dup) is dict and dup == frame
        dup['params'] = {'type': 'y'}
        assert transport_mod.serialize_frame(dup, 'p', None) == json.dumps(dup, ensure_ascii=False)


def test_admitted_frame_is_frozen_against_caller_mutation():
    peer = _DictPeer()
    fanout = FanoutTransport(peer)
    event = {'jsonrpc': '2.0', 'method': 'event', 'params': {'type': 'x', 'payload': {'text': 'before'}}}
    fanout.write(event)
    event['params']['payload']['text'] = 'after'
    wait_until(lambda: peer.frames, timeout=10, what='the frame delivered')
    assert peer.frames[0]['params']['payload']['text'] == 'before'


def test_no_viewer_skips_fanout_encoding_but_late_viewer_gets_tool_history(monkeypatch):
    from gateway.session_events import SessionEvents

    encodes = []
    real = transport_mod.serialize_frame

    def serialize(obj, *args):
        encodes.append(obj['params']['type'])
        return real(obj, *args)

    monkeypatch.setattr(transport_mod, 'serialize_frame', serialize)
    events = SessionEvents()
    mirror, observed = [], []
    events.mirror = mirror.append
    events.observers.add(observed.append)
    start = {'tool_id': 't1', 'args': {'path': 'résumé.txt'}}
    assert events.publish('s', start, event_type='tool.start')
    start['args']['path'] = 'later mutation'
    peer = _DictPeer()
    received = threading.Event()

    def record(frame):
        peer.frames.append(frame)
        if len(peer.frames) == 2:
            received.set()
        return True

    peer.write = record
    with events.lock:
        events.catch_up(peer, events.epoch, 0)
        assert events.fanout.attach(peer)
    assert events.publish('s', {'tool_id': 't1', 'result': 'first\nsecond'}, event_type='tool.complete')
    assert received.wait(5)
    params = [frame['params'] for frame in peer.frames]
    assert [p['type'] for p in params] == ['tool.start', 'tool.complete']
    assert [p['seq'] for p in params] == [1, 2]
    assert params[0]['payload']['args']['path'] == 'résumé.txt'
    assert params[1]['payload']['result'] == 'first\nsecond'
    assert params == mirror == [frame['params'] for frame in observed]
    assert encodes == ['tool.complete']

@pytest.mark.asyncio
async def test_socket_only_fanout_never_decodes_admitted_text(monkeypatch):
    from types import SimpleNamespace

    decoded = []
    monkeypatch.setattr(transport_mod, 'json', SimpleNamespace(
        dumps=json.dumps, loads=lambda text: decoded.append(text) or json.loads(text)))
    sock = _Socket()
    fanout = FanoutTransport(WSTransport(sock, asyncio.get_running_loop()))
    events = _events()
    expected = [ws_mod._sanitize_ws_text(json.dumps(event, ensure_ascii=False)) for event in events]
    for event in events:
        assert fanout.write(event)
        event.clear()
    async with asyncio.timeout(5):
        while len(sock.sent) < len(expected):
            await asyncio.sleep(0)
    assert sock.sent == expected
    assert not decoded
