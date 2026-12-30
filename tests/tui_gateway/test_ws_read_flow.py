import asyncio
from unittest.mock import Mock

import pytest
import uvicorn
from uvicorn.server import ServerState
from websockets.frames import Frame, Opcode

from tui_gateway.ws_offloop import OffLoopDeflateProtocol


def _protocol():
    protocol = OffLoopDeflateProtocol(uvicorn.Config(Mock(), lifespan='off', factory=True), ServerState(), {})
    protocol.transport = Mock()
    return protocol


@pytest.mark.asyncio
async def test_ready_text_reader_does_not_churn_socket_registration():
    protocol = _protocol()
    for i in range(90):
        receive = asyncio.create_task(protocol.receive())
        await asyncio.sleep(0)
        text = f'chunk {i} é'
        protocol.handle_text(Frame(Opcode.TEXT, text.encode()))
        assert await asyncio.wait_for(receive, 1) == {'type': 'websocket.receive', 'text': text}
    assert protocol.transport.pause_reading.call_count == 0
    assert protocol.transport.resume_reading.call_count == 0


@pytest.mark.asyncio
async def test_busy_reader_pauses_until_the_last_queued_frame():
    protocol = _protocol()
    receive = asyncio.create_task(protocol.receive())
    await asyncio.sleep(0)
    for data in (b'first', b'second', b'third'):
        protocol.handle_text(Frame(Opcode.TEXT, data))
    protocol.transport.pause_reading.assert_called_once_with()
    assert (await receive)['text'] == 'first'
    assert (await protocol.receive())['text'] == 'second'
    protocol.transport.resume_reading.assert_not_called()
    assert (await protocol.receive())['text'] == 'third'
    protocol.transport.resume_reading.assert_called_once_with()

@pytest.mark.asyncio
async def test_unread_large_and_fragmented_messages_keep_flow_control():
    protocol = _protocol()
    protocol.handle_text(Frame(Opcode.TEXT, b'unread'))
    assert (await protocol.receive())['text'] == 'unread'
    for parts in ([b'x' * 4097], [b'\xc3', b'\xa9']):
        receive = asyncio.create_task(protocol.receive())
        await asyncio.sleep(0)
        protocol.handle_text(Frame(Opcode.TEXT, parts[0], fin=len(parts) == 1))
        if len(parts) > 1:
            assert protocol.queue.empty()
            protocol.handle_cont(Frame(Opcode.CONT, parts[1]))
        assert (await asyncio.wait_for(receive, 1))['text'] == b''.join(parts).decode()
    assert protocol.transport.pause_reading.call_count == 3
    assert protocol.transport.resume_reading.call_count == 3


@pytest.mark.asyncio
async def test_cancelled_reader_does_not_leave_bypass_active():
    protocol = _protocol()
    receive = asyncio.create_task(protocol.receive())
    await asyncio.sleep(0)
    receive.cancel()
    with pytest.raises(asyncio.CancelledError):
        await receive
    protocol.handle_text(Frame(Opcode.TEXT, b'pending'))
    protocol.transport.pause_reading.assert_called_once_with()
    assert (await protocol.receive())['text'] == 'pending'


@pytest.mark.asyncio
async def test_invalid_and_post_close_text_follow_protocol(monkeypatch):
    protocol = _protocol()
    receive = asyncio.create_task(protocol.receive())
    await asyncio.sleep(0)
    protocol.close_sent = True
    protocol.handle_text(Frame(Opcode.TEXT, b'late'))
    assert protocol.queue.empty()
    protocol.close_sent = False
    close = Mock()
    monkeypatch.setattr(protocol.conn, 'send_close', close)
    monkeypatch.setattr(protocol, 'handle_parser_exception', Mock())
    protocol.handle_text(Frame(Opcode.TEXT, b'\xff'))
    close.assert_called_once_with(1007)
    protocol.handle_parser_exception.assert_called_once_with()
    assert protocol.queue.empty()
    receive.cancel()
    with pytest.raises(asyncio.CancelledError):
        await receive
