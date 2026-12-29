from contextlib import suppress
from contextvars import copy_context
from threading import Lock
from time import monotonic

from agent.lane_events import schedule
from agent.stream_delivery import StreamDeliveryMixin
from agent.stream_single_writer import stream_writer_is_current
from agent.turn_boundary_handoff import carrying_child


_BATCH_SECONDS = 0.025
_BATCH_PARTS = 32
_BATCH_CHARS = 1024
_EAGER_DELTAS = 3


def can_batch_ui(agent):
    return (isinstance(agent, StreamDeliveryMixin)
            and getattr(agent, "stream_delta_callback", None) is not None
            and getattr(agent, "_stream_callback", None) is None
            and not getattr(agent, "_hold_stream", False))


class ChatDeltaBatch:
    def __init__(self, call, attempt):
        self.call = call
        self.attempt = attempt
        self.eager = _EAGER_DELTAS
        self.parts = []
        self.chars = 0
        self.context = None
        self.lock = Lock()
        self.timer = None
        self.timer_token = None
        self.timer_deadline = 0.0
        self.error = None
        self.unavailable = False

    def __enter__(self):
        return self

    def __exit__(self, exc_type, exc, traceback):
        with self.lock:
            self._cancel_timer()
            if exc_type is not None:
                with suppress(Exception):
                    self._flush()
            else:
                self._raise_timer_error()
                self._flush()

    def _active(self):
        call = self.call
        return (not call.agent._interrupt_requested and not call._request_cancelled["value"]
                and not carrying_child(call.agent) and call._stream_attempt_is_active(self.attempt)
                and stream_writer_is_current(call.agent, call._writer_token))

    def _compatible(self, text):
        agent = self.call.agent
        if (self.unavailable or not getattr(agent, "_streamed_assistant_text_parts", None)
                or getattr(agent, "_stream_needs_break", False)
                or getattr(agent, "_stream_delta_observers", None) is not False or "<" in text
                or len(text) >= _BATCH_CHARS):
            return False
        think = getattr(agent, "_stream_think_scrubber", None)
        context = getattr(agent, "_stream_context_scrubber", None)
        return (think is not None and not think._buf and not think._in_block
                and context is not None and not context._buf and not context._in_span)

    def text(self, text):
        if self.eager:
            self.eager -= 1
            self.call._emit_text(text)
            return
        with self.lock:
            self._raise_timer_error()
            now = monotonic()
            if self.timer is not None and now >= self.timer_deadline:
                self._cancel_timer()
                self._flush()
            if not self._compatible(text):
                self._flush()
                if self._active():
                    self.call._emit_text(text)
                return
            if self.chars + len(text) > _BATCH_CHARS:
                self._flush()
            if not self.parts:
                self.context = copy_context()
                if self.timer is None:
                    token = self.timer_token = object()
                    self.timer_deadline = now + _BATCH_SECONDS
                    try:
                        self.timer = schedule(lambda: self._deliver_due(token), _BATCH_SECONDS,
                                              kind="provider_activity")
                    except (OSError, RuntimeError):
                        self.unavailable = True
                        self.timer_token = self.context = None
                        self.call._emit_text(text)
                        return
            self.parts.append(text)
            self.chars += len(text)
            if len(self.parts) >= _BATCH_PARTS or self.chars >= _BATCH_CHARS:
                self._flush()

    def flush(self):
        with self.lock:
            self._raise_timer_error()
            self._flush()

    def _raise_timer_error(self):
        if self.error is not None:
            raise self.error

    def _cancel_timer(self):
        self.timer_token = None
        if self.timer is not None:
            self.timer.cancel()
            self.timer = None

    def _deliver_due(self, token):
        with self.lock:
            if token is self.timer_token:
                self.timer = self.timer_token = None
                try:
                    self._flush(timed=True)
                except BaseException as exc:
                    self.error = exc
        return False

    def _flush(self, *, timed=False):
        if not self.parts:
            return
        parts, context = self.parts, self.context
        self.parts, self.chars, self.context = [], 0, None
        if not self._active():
            return
        text = "".join(parts)
        if not timed:
            self.call._emit_text(text)
            return
        tls = self.call.agent._stream_writer_tls
        previous = getattr(tls, "token", None)
        tls.token = self.call._writer_token
        try:
            context.run(self.call._emit_text, text)
        finally:
            if previous is None:
                del tls.token
            else:
                tls.token = previous
