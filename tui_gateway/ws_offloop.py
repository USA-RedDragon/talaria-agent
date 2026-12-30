"""uvicorn's websockets (sans-I/O) protocol, with the deflate of a large frame run on a worker thread.

permessage-deflate compresses a message in the thread that sends it: for a 12.8 MB ``session.resume`` reply
that was 0.4-1.3 s on the gateway loop (stall report 2026-12-14). zlib releases the GIL while it compresses, so
the loop runs on meanwhile. A frame is still one message in wire order: every send of the connection waits for the
one before it (``_order``), and the compressor, whose window carries over from message to message, is only ever
used by one thread at a time.
"""
from __future__ import annotations

import asyncio
from concurrent.futures import ThreadPoolExecutor

from uvicorn.protocols.utils import ClientDisconnected
from uvicorn.protocols.websockets.websockets_sansio_impl import WebSocketsSansIOProtocol
from websockets.exceptions import InvalidState

from agent.phase_cpu import async_phase, phase_function

# Below this a frame compresses in well under a loop tick; it is sent as uvicorn sends it.
LARGE_FRAME_BYTES = 128 * 1024

_pool = ThreadPoolExecutor(max_workers=2, thread_name_prefix='ws-deflate')


@phase_function('gateway.ws.deflate')
def _deflate(send_frame, payload):
    send_frame(payload)


class OffLoopDeflateProtocol(WebSocketsSansIOProtocol):
    def __init__(self, *args, **kwargs) -> None:
        super().__init__(*args, **kwargs)
        self._order = asyncio.Lock()
        self._receiving = False

    async def receive(self):
        self._receiving = True
        try:
            return await super().receive()
        finally:
            self._receiving = False

    def handle_text(self, event):
        if (self._receiving and event.fin and len(event.data) <= 4096 and not self.close_sent
                and not self.read_paused and self.queue.empty()):
            try:
                text = event.data.decode()
            except UnicodeDecodeError:
                pass
            else:
                self.queue.put_nowait({'type': 'websocket.receive', 'text': text})
                return
        super().handle_text(event)

    @phase_function('gateway.ws.receive')
    def data_received(self, data):
        return super().data_received(data)

    async def send(self, message) -> None:
        await async_phase('gateway.ws.send', self._send_ordered(message))

    async def _send_ordered(self, message) -> None:
        async with self._order:
            payload = self._large_payload(message)
            if payload is None:
                return await super().send(message)
            await self.writable.wait()
            if self.disconnected:
                raise ClientDisconnected()
            send_frame = self.conn.send_binary if message.get('bytes') is not None else self.conn.send_text
            try:
                await asyncio.get_running_loop().run_in_executor(_pool, _deflate, send_frame, payload)
            except InvalidState:
                raise ClientDisconnected() from None
            self.transport.write(b''.join(self.conn.data_to_send()))

    def _large_payload(self, message) -> bytes | None:
        """The bytes of a large data message on an open, compressing connection, else None (uvicorn sends it)."""
        if (message.get('type') != 'websocket.send' or not self.handshake_complete or self.close_sent
                or self.initial_response is not None or not self.conn.extensions):
            return None
        data = message.get('bytes')
        if data is None:
            text = message.get('text')
            if text is None or len(text) < LARGE_FRAME_BYTES // 4:  # a character is at most 4 bytes
                return None
            data = text.encode()
        return data if len(data) >= LARGE_FRAME_BYTES else None

