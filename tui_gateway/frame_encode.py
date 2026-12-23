"""JSON text of a big frame, encoded in slices the event loop interleaves with its other work.

``json.dumps`` is one C call that holds the GIL: of a 30,000-row ``session.resume`` reply (12.8 MB) it ran 0.7 s,
and a worker thread would not help (the loop thread cannot run Python meanwhile). So the encoder walks the frame
and hands every small list or object to ``json.dumps`` whole, yielding to the loop when its slice is spent. The
text is what ``json.dumps(obj, ensure_ascii=False)`` writes, byte for byte.
"""
from __future__ import annotations

import asyncio
import json
import time

from agent.message_sanitization import _sanitize_surrogates

# A container with at most this many children, none of them wide, is written by one ``json.dumps`` call.
_WHOLE_MAX = 32
# How long the loop may be held between yields.
SLICE_S = 0.002


class CleanText(str):
    """Marks pre-serialized text whose lone surrogates were already replaced."""

    __slots__ = ()


def _wide(value, depth: int = 0) -> bool:
    """Whether *value* is a container worth walking: more than ``_WHOLE_MAX`` children, or a (shallow) child that
    is. A reply is ``{'result': {'messages': [...]}}``: the walk descends the narrow wrappers to the long list."""
    if not isinstance(value, (dict, list, tuple)):
        return False
    if len(value) > _WHOLE_MAX:
        return True
    if depth >= 4:
        return False
    return any(_wide(child, depth + 1) for child in (value.values() if isinstance(value, dict) else value))


async def encode_sliced(obj, *, slice_s: float = SLICE_S, clean: bool = False) -> str:
    """``json.dumps(obj, ensure_ascii=False)`` of *obj*, yielding to the loop every *slice_s* seconds. Raises what
    ``json.dumps`` raises. Lone surrogates stay in the text, as ``json.dumps`` leaves them, unless *clean*
    (then each piece has them replaced, as ``_sanitize_ws_text`` does, so no whole-text scan is left)."""
    pieces: list[str] = []
    last = time.perf_counter()

    def leaf(value, *, inner: bool = False, comma: bool = False) -> None:
        text = json.dumps(value, ensure_ascii=False)
        if inner:  # a list's children without its brackets
            text = text[1:-1]
        pieces.append(_sanitize_surrogates(text) if clean and not text.isascii() else text)
        if comma:
            pieces[-1] = ', ' + pieces[-1]

    async def walk(value) -> None:
        nonlocal last
        if isinstance(value, dict) and _wide(value) and all(isinstance(key, str) for key in value):
            pieces.append('{')
            for i, (key, child) in enumerate(value.items()):
                leaf(key)
                pieces.append(': ')
                await walk(child)
                if i + 1 < len(value):
                    pieces.append(', ')
            pieces.append('}')
        elif isinstance(value, (list, tuple)) and _wide(value):
            pieces.append('[')
            run: list = []  # narrow children, written together: one ``json.dumps`` call per few of them
            first = True

            async def flush() -> None:
                nonlocal first, last
                if run:
                    leaf(run, inner=True, comma=not first)
                    first = False
                    run.clear()
                    if time.perf_counter() - last >= slice_s:
                        await asyncio.sleep(0)
                        last = time.perf_counter()
            for child in value:
                if _wide(child):
                    await flush()
                    if not first:
                        pieces.append(', ')
                    first = False
                    await walk(child)
                else:
                    run.append(child)
                    if len(run) >= _WHOLE_MAX:
                        await flush()
            await flush()
            pieces.append(']')
        else:
            leaf(value)
        if time.perf_counter() - last >= slice_s:
            await asyncio.sleep(0)
            last = time.perf_counter()

    await walk(obj)
    return ''.join(pieces)


async def encode_frame_sliced(obj, peer: str, log) -> str:
    """Encode a frame in slices, returning UTF-8-safe text or a JSON-RPC error frame.

    The direct WS caller already knows the result is clean. Wrapping the joined
    string in the CleanText subtype would copy the entire frame under the GIL.
    """
    from tui_gateway.transport import EncodedFrame, serialize_frame
    try:
        if (type(obj) is dict and tuple(obj) == ('jsonrpc', 'id', 'result') and obj['jsonrpc'] == '2.0'
                and type(obj['result']) is EncodedFrame and type(obj['result'].text) is CleanText):
            rid = json.dumps(obj['id'], ensure_ascii=False)
            return ''.join(('{"jsonrpc": "2.0", "id": ', _sanitize_surrogates(rid),
                            ', "result": ', obj['result'].text, '}'))
        return await encode_sliced(obj, clean=True)
    except (TypeError, ValueError):
        return _sanitize_surrogates(serialize_frame(obj, peer, log))  # logs it, answers the error frame
