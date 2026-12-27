"""Fold ordinary Responses deltas without looking ahead into a blocking read."""

import json
import time
from itertools import chain


_KINDS = {
    "response.output_text.delta",
    "response.reasoning_text.delta",
    "response.reasoning_summary_text.delta",
    "response.function_call_arguments.delta",
}


def _delta(frame):
    if frame.startswith(b"event:"):
        name, _, frame = frame.partition(b"\n")
        if (
            not name.removeprefix(b"event:").lstrip(b" ").startswith(b"response.")
            or not name.isascii()
        ):
            return None
    if not frame.startswith(b"data:") or b"\n" in frame:
        return None
    try:
        data = json.loads(frame[5:].decode("utf-8"))
    except (ValueError, RecursionError):
        return None
    if not isinstance(data, dict) or data.get("error"):
        return None
    kind = data.get("type")
    if not isinstance(kind, str) or kind not in _KINDS:
        return None
    if not isinstance(data.get("delta"), str) or not data["delta"]:
        return None
    if (
        not isinstance(data.get("item_id"), str)
        or type(data.get("output_index")) is not int
    ):
        return None
    if any(
        type(data[key]) is not int
        for key in ("summary_index", "content_index")
        if key in data
    ):
        return None
    return data


class DeltaBatch:
    """A request-local SDK decoder for the unmanaged, synchronous stream only.

    Deliver ordinary deltas straight to the same fenced assembler. Keep each
    JSON value isolated; concatenating untrusted payloads into an array would
    accept invalid frames. Delegate structural, error and unfamiliar records
    to the SDK. Persistent SSE ids and non-LF framing hand back the whole tail.
    """

    def __init__(self, decoder):
        self.decoder = decoder
        self.consume = None
        self.pending = None
        self.key = None
        self.parts = []

    def flush(self):
        if self.pending is None:
            return False
        event, self.pending = self.pending, None
        event["delta"] = "".join(self.parts)
        self.parts.clear()
        return self.consume(event)

    def add(self, event):
        key = (
            event["type"],
            event["item_id"],
            event["output_index"],
            event.get("content_index"),
            event.get("summary_index"),
        )
        now = time.monotonic()
        if self.pending is not None and (
            key != self.key or now >= self.deadline or len(self.parts) >= 128
        ):
            if self.flush():
                return True
        if key != self.key:
            self.key = key
            return self.consume(event)
        if self.pending is None:
            self.pending, self.deadline = event, now + 0.075
        self.parts.append(event["delta"])
        return False

    def iter_bytes(self, iterator):
        tail = b""
        for chunk in iterator:
            chunk = tail + chunk
            if b"\r" in chunk or self.consume is None:
                yield from self.decoder.iter_bytes(chain((chunk,), iterator))
                return
            frames = chunk.split(b"\n\n")
            tail = frames.pop()
            for i, frame in enumerate(frames):
                event = _delta(frame) if self.consume is not None else None
                if event is not None:
                    if self.add(event):
                        return
                    continue
                if self.flush():
                    return
                if (
                    frame.startswith(b"id:")
                    or b"\nid:" in frame
                    or self.consume is None
                ):
                    rest = b"\n\n".join([*frames[i:], tail])
                    yield from self.decoder.iter_bytes(chain((rest,), iterator))
                    return
                yield from self.decoder.iter_bytes(iter((frame + b"\n\n",)))
            if self.flush():
                return
        if tail:
            yield from self.decoder.iter_bytes(iter((tail,)))
