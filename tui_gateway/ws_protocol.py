"""Which uvicorn websocket protocol a gateway listener runs."""
from __future__ import annotations


def listener_ws_protocol() -> str:
    """The ``uvicorn.Config(ws=...)`` of a gateway listener: the protocol that deflates a large frame off the
    loop (``tui_gateway.ws_offloop``), or uvicorn's own choice when the sans-I/O implementation is not installed."""
    try:
        import tui_gateway.ws_offloop  # imports uvicorn's sans-I/O protocol and websockets
    except ImportError:
        return 'auto'
    return 'tui_gateway.ws_offloop:OffLoopDeflateProtocol'
