"""Fold ordinary Responses deltas without looking ahead into a blocking read."""

import json
import ssl
import threading
import time
from itertools import chain

from httpcore import ReadError, ReadTimeout
from httpcore._backends.sync import SyncStream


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


class CodexSyncStream(SyncStream):
    def start_tls(self, *args, **kwargs):
        stream = super().start_tls(*args, **kwargs)
        if type(stream) is SyncStream:
            return _TLSStream(stream.get_extra_info("socket"))
        return stream


class _StopRead(Exception):
    pass


class _TLSStream(SyncStream):
    """Notify only the current response reader before it would block.

    HTTP chunk boundaries need not line up with socket reads. A readable
    descriptor can hold an incomplete TLS record, so only a successful
    nonblocking recv lets us defer a pending callback across another pull.
    """

    def __init__(self, sock):
        super().__init__(sock)
        self.reader = threading.local()
        self._read_error = None

    def get_extra_info(self, info):
        if info == "is_readable" and self._read_error is not None:
            return True
        return super().get_extra_info(info)

    def _read_ready(self, batch, max_bytes, timeout):
        try:
            try:
                first = super().read(max_bytes, 0.0)
            except ReadError as exc:
                if isinstance(
                    exc.__cause__, (ssl.SSLWantReadError, ssl.SSLWantWriteError)
                ):
                    return None
                raise
            if not first:
                return first
            parts = [first]
            remaining = max_bytes - len(first)
            while (
                remaining > 0
                and len(parts) < 32
                and time.monotonic() < batch.deadline
                and not batch.interrupted()
            ):
                try:
                    data = self._sock.recv(remaining)
                except (ssl.SSLWantReadError, ssl.SSLWantWriteError):
                    break
                except OSError as exc:
                    self._read_error = exc.with_traceback(None)
                    break
                if not data:
                    break
                parts.append(data)
                remaining -= len(data)
            return b"".join(parts)
        finally:
            self._sock.settimeout(timeout)

    def read(self, max_bytes, timeout=None):
        if self._read_error is not None:
            exc, self._read_error = self._read_error, None
            error = ReadTimeout if isinstance(exc, TimeoutError) else ReadError
            raise error(exc) from exc
        batch = getattr(self.reader, "batch", None)
        if batch is None or batch.consume is None:
            return super().read(max_bytes, timeout)
        if batch.interrupted():
            batch.flush()
            raise _StopRead
        if batch.pending is not None and time.monotonic() >= batch.deadline:
            if batch.flush() or batch.interrupted():
                raise _StopRead
        if batch.pending is not None:
            data = self._read_ready(batch, max_bytes, timeout)
            if data is not None:
                return data
            if batch.flush():
                raise _StopRead
            if batch.blocked >= 3:
                batch.pause()
            if batch.interrupted():
                raise _StopRead
        start = time.monotonic()
        data = super().read(max_bytes, timeout)
        elapsed = time.monotonic() - start
        if elapsed > 0.060:
            batch.blocked = 0
        elif elapsed >= 0.0005:
            batch.blocked += 1
        return data


class DeltaBatch:
    """A request-local SDK decoder for the unmanaged, synchronous stream only.

    Deliver ordinary deltas straight to the same fenced assembler. Keep each
    JSON value isolated; concatenating untrusted payloads into an array would
    accept invalid frames. Delegate structural, error and unfamiliar records
    to the SDK. Persistent SSE ids and non-LF framing hand back the whole tail.
    """

    def __init__(self, decoder, agent=None, interrupted=None, response=None):
        self.agent = agent
        self.interrupted = interrupted
        extensions = getattr(response, "extensions", {})
        network = extensions.get("network_stream")
        self.network = (
            network
            if type(network) is _TLSStream
            and extensions.get("http_version") == b"HTTP/1.1"
            else None
        )
        self.blocked = 0
        self.decoder = decoder
        self.consume = None
        self.pending = None
        self.key = None
        self.parts = []

    def pause(self):
        from agent.interrupt_control import interrupt_wakeup

        from agent.turn_boundary_handoff import carrying_child

        with interrupt_wakeup(self.agent) as wake:
            if (
                wake is not None
                and not self.interrupted()
                and not carrying_child(self.agent)
            ):
                wake.wait(0.075)

    def flush(self):
        if self.pending is None:
            return False
        event, self.pending = self.pending, None
        event["delta"] = "".join(self.parts)
        self.parts.clear()
        return self.consume(event, buffered=True)

    def add(self, event):
        if self.interrupted is not None and self.interrupted():
            self.flush()
            return True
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
        while True:
            if (
                self.consume is not None
                and self.interrupted is not None
                and self.interrupted()
            ):
                self.flush()
                return
            if self.network is not None:
                self.network.reader.batch = self
            try:
                chunk = next(iterator)
            except StopIteration:
                break
            except _StopRead:
                return
            except Exception:
                self.flush()
                raise
            finally:
                if self.network is not None:
                    del self.network.reader.batch
            chunk = tail + chunk
            if b"\r" in chunk or self.consume is None or len(chunk) > 262144:
                if self.flush():
                    return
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
                self.blocked = 0
                self.key = None
                if (
                    frame.startswith(b"id:")
                    or b"\nid:" in frame
                    or self.consume is None
                ):
                    rest = b"\n\n".join([*frames[i:], tail])
                    yield from self.decoder.iter_bytes(chain((rest,), iterator))
                    return
                yield from self.decoder.iter_bytes(iter((frame + b"\n\n",)))
            if self.network is None and self.flush():
                return
        if self.flush():
            return
        if tail:
            yield from self.decoder.iter_bytes(iter((tail,)))
