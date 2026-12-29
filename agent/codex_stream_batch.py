"""Fold ordinary Responses deltas without looking ahead into a blocking read."""

import json
import os
import re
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


_LIFECYCLE = {
    "response.created",
    "response.in_progress",
    "response.content_part.added",
    "response.content_part.done",
    "response.output_text.done",
    "response.reasoning_summary_part.added",
    "response.reasoning_summary_part.done",
    "response.reasoning_summary_text.done",
    "response.reasoning_text.done",
}

_DATA_PREFIX = re.compile(rb"(?:event: *+response\.[^\n\x80-\xff]*+\n)?data:[ \t\r]*+")
_JSON = json.JSONDecoder()


def _delta(frame):
    if (prefix := _DATA_PREFIX.match(frame)) is None:
        return None
    start = prefix.end()
    if not frame.startswith(b"{", start) or frame.find(b"\n", start) != -1:
        return None
    try:
        text = frame.decode("utf-8")
        data, end = _JSON.raw_decode(text, start)
    except (ValueError, RecursionError):
        return None
    if (end != len(text) and text[end:].strip(" \t\r")) or data.get("error"):
        return None
    kind = data.get("type")
    if type(kind) is not str:
        return None
    if kind in _LIFECYCLE:
        return data
    if kind not in _KINDS:
        return None
    delta = data.get("delta")
    if type(delta) is not str or not delta:
        return None
    if (
        type(data.get("item_id")) is not str
        or type(data.get("output_index")) is not int
        or type(data.get("summary_index", 0)) is not int
        or type(data.get("content_index", 0)) is not int
    ):
        return None
    return data


_DELTA_FIELD = re.compile(r'"delta"\s*:\s*"')
_SEQUENCE_FIELD = re.compile(r'"sequence_number"\s*:\s*(0|[1-9][0-9]*)')
_PADDING_FIELD = re.compile(r'"obfuscation"\s*:\s*"')
_UINT = re.compile(r"0|[1-9][0-9]{0,18}")


def _layout(frame, *, optional_sequence=False):
    """Freeze the exact envelope of a validated record except for unambiguous scalar slots."""
    text = frame.decode("utf-8")
    start = _DATA_PREFIX.match(frame).end()
    delta = _DELTA_FIELD.search(text, start)
    if not delta:
        return None
    left = delta.end()
    _, right = json.decoder.scanstring(text, left)
    text = text[:left] + text[right - 1:]
    right = left + 1
    if (
        "\\" in text
        or text.count("{", start) != 1
        or text.count('"delta"', start) != 1
        or text.count('"sequence_number"', start) > 1
    ):
        return None
    seq = _SEQUENCE_FIELD.search(text, start)
    slots = [(left, right, "delta")]
    if seq:
        slots.append((seq.start(1), seq.end(), "sequence"))
    elif not optional_sequence:
        return None
    padding = _PADDING_FIELD.search(text, start)
    if padding and text.count('"obfuscation"', start) == 1:
        slots.append((padding.end(), text.index('"', padding.end()) + 1, "padding"))
    pieces = []
    at = 0
    for begin, end, kind in sorted(slots):
        pieces.append((text[at:begin], kind))
        at = end
    return pieces, text[at:]


def _continuation(frame, layout):
    pieces, suffix = layout
    try:
        text = frame.decode("utf-8")
        at = 0
        for literal, kind in pieces:
            if not text.startswith(literal, at):
                return None
            at += len(literal)
            if kind == "sequence":
                seq = _UINT.match(text, at)
                if not seq:
                    return None
                at = seq.end()
            else:
                value, at = json.decoder.scanstring(text, at)
                if kind == "delta":
                    delta = value
        if text[at:] == suffix:
            return delta
    except ValueError:
        pass
    return None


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


class _ReadTick:
    """Allow one fenced delivery only while the owner is in a blocking pull."""

    def __init__(self, batch):
        from agent.lane_events import schedule

        self.batch = batch
        self.lock = threading.Lock()
        self.reading = self.expired = False
        self.error = None
        self.tls = getattr(batch.agent, "_stream_writer_tls", None)
        self.token = getattr(self.tls, "token", None)
        delay = max(0, batch.deadline - time.monotonic())
        self.handle = schedule(self.deliver, delay, kind="provider_activity")

    def deliver(self):
        with self.lock:
            self.expired = True
            if not self.reading:
                return False
            previous = getattr(self.tls, "token", None)
            try:
                if self.token is not None:
                    self.tls.token = self.token
                if self.batch.flush():
                    self.error = _StopRead()
            except BaseException as exc:
                self.error = exc
            finally:
                if self.token is not None:
                    if previous is None:
                        del self.tls.token
                    else:
                        self.tls.token = previous
        return False

    def pull(self, iterator):
        with self.lock:
            if self.expired or time.monotonic() >= self.batch.deadline:
                if self.batch.flush() or self.batch.interrupted():
                    raise _StopRead
            else:
                self.reading = True
        try:
            return next(iterator)
        finally:
            with self.lock:
                self.reading = False
                if self.error is not None:
                    raise self.error


class DeltaBatch:
    """A request-local SDK decoder for the unmanaged, synchronous stream only.

    Deliver ordinary deltas straight to the same fenced assembler. Keep each
    JSON value isolated; concatenating untrusted payloads into an array would
    accept invalid frames. Delegate output items, terminal, error and unfamiliar records
    to the SDK. Persistent SSE ids and non-LF framing hand back the whole tail.
    """

    def __init__(self, decoder, agent=None, interrupted=None, response=None):
        self.compact = os.environ.get("TALARIA_NATIVE_ROUND") == "on"
        self.template = None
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
        self.timed = self.compact and self.network is None and interrupted is not None
        self.tick = None
        self.blocked = 0
        self.decoder = decoder
        self.consume = None
        self.pending = None
        self.key = None
        self.parts = []
        self.layout = None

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
        if self.tick is not None:
            self.tick.handle.cancel()
            self.tick = None
        event, self.pending = self.pending, None
        event["delta"] = "".join(self.parts)
        self.parts.clear()
        return self.consume(event, buffered=True)

    def add(self, event, frame=None):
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
            self.layout = None
            return self.consume(event)
        if self.pending is None:
            self.pending, self.deadline = event, now + 0.075
            if self.layout is None and frame is not None:
                self.layout = _layout(frame, optional_sequence=self.compact)
                if self.compact and self.layout:
                    self.template = {k: event[k] for k in (
                        "type", "item_id", "output_index", "content_index", "summary_index"
                    ) if k in event}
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
                if self.timed and self.pending is not None:
                    if self.tick is None:
                        try:
                            self.tick = _ReadTick(self)
                        except (RuntimeError, OSError):
                            self.timed = False
                            if self.flush() or self.interrupted():
                                return
                    chunk = self.tick.pull(iterator) if self.tick is not None else next(iterator)
                else:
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
            fallback = self.consume is None or len(chunk) > 262144
            if not fallback and b"\r" in chunk:
                if self.compact and chunk.count(b"\r") == chunk.count(b"\r\n") + chunk.endswith(b"\r"):
                    chunk = chunk.replace(b"\r\n", b"\n")
                else:
                    fallback = True
            if fallback:
                if self.flush():
                    return
                yield from self.decoder.iter_bytes(chain((chunk,), iterator))
                return
            frames = chunk.split(b"\n\n")
            tail = frames.pop()
            for i, frame in enumerate(frames):
                if (
                    (self.pending is not None or self.compact)
                    and self.layout
                    and self.key is not None
                    and self.consume is not None
                ):
                    part = _continuation(frame, self.layout)
                    if (
                        part
                        and len(self.parts) < 128
                        and (self.pending is None or time.monotonic() < self.deadline)
                    ):
                        if self.interrupted is not None and self.interrupted():
                            self.flush()
                            return
                        if self.pending is None:
                            self.pending = self.template.copy()
                            self.deadline = time.monotonic() + 0.075
                        self.parts.append(part)
                        continue
                event = _delta(frame) if self.consume is not None else None
                if event is not None and event["type"] in _KINDS:
                    if self.add(event, frame):
                        return
                    continue
                if self.flush():
                    return
                self.blocked = 0
                self.key = None
                if event is not None:
                    if self.consume(event):
                        return
                    continue
                if (
                    frame.startswith(b"id:")
                    or b"\nid:" in frame
                    or self.consume is None
                ):
                    rest = b"\n\n".join([*frames[i:], tail])
                    yield from self.decoder.iter_bytes(chain((rest,), iterator))
                    return
                yield from self.decoder.iter_bytes(iter((frame + b"\n\n",)))
            if self.network is None and not self.timed and self.flush():
                return
        if self.flush():
            return
        if tail:
            yield from self.decoder.iter_bytes(iter((tail,)))