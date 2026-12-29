import json
import random
import ssl
import threading
from types import SimpleNamespace

import httpx
import openai
import pytest
from openai._streaming import SSEDecoder

from agent import codex_runtime
from tests.agent.test_codex_round_cpu import mixed_events


class CustomDecoder(SSEDecoder):
    pass


class Chunks(httpx.SyncByteStream):
    def __init__(self, chunks):
        self.chunks = chunks

    def __iter__(self):
        yield from self.chunks


def wire(event):
    return (
        "event: "
        + event["type"]
        + "\ndata: "
        + json.dumps(event, ensure_ascii=False)
        + "\n\n"
    ).encode()


def observe(client, chunks, stop=None):
    seen = []
    calls = []
    agent = SimpleNamespace(
        provider="openai-codex",
        _interrupt_requested=False,
        _client_log_context=lambda: "fixture",
        _touch_activity=calls.append,
    )

    def forward(kind, text):
        if seen and seen[-1][0] == kind:
            seen[-1][1] += text
        else:
            seen.append([kind, text])
        if kind == stop:
            agent._interrupt_requested = True

    agent._fire_stream_delta = lambda text: forward("text", text)
    agent._fire_reasoning_delta = lambda text: forward("reason", text)
    agent.interim_assistant_callback = lambda *a, **kw: None
    agent._fire_streamed_codex_commentary = lambda text, **kw: forward("sealed", text)
    agent.stream_delta_callback = lambda text: forward("live", text)
    agent._stream_callback = None
    agent._deliver_to_stream_callbacks = lambda text: forward("live", text) or True
    agent._strip_think_blocks = agent._visible_commentary = lambda text: text.strip()
    responses = []

    def reply(request):
        response = httpx.Response(
            200, headers={"content-type": "text/event-stream"}, stream=Chunks(chunks)
        )
        responses.append(response)
        return response

    client._client._transport = httpx.MockTransport(reply)
    try:
        result = codex_runtime.run_codex_stream(
            agent, dict(model="fixture", input="fixture"), client
        )
    except (
        openai.APIError,
        RuntimeError,
        ValueError,
        TypeError,
        InterruptedError,
    ) as exc:
        result = type(exc), str(exc), getattr(exc, "body", None)
    assert len(responses) == 1 and responses[0].is_closed
    return (result, seen, "".join(agent._codex_streamed_text_parts)), len(calls)


@pytest.mark.skipif(openai.__version__ != "2.54.0", reason="pinned SDK stream")
@pytest.mark.parametrize("stop", [False, True])
def test_undrained_stream_releases_sdk_body_without_reading_ahead(monkeypatch, stop):
    import gc
    import weakref

    streams = []
    reads = []
    create = codex_runtime.create_stream

    interrupted = []

    def remember(agent, client, kwargs):
        def interrupt(_):
            agent._interrupt_requested = True
            interrupted.append(True)

        if stop:
            agent._touch_activity = interrupt
        agent._codex_round_cache = {}
        kwargs["input"] = [{"role": "user", "content": "x" * 8192} for _ in range(8)]
        stream = create(agent, client, kwargs)
        assert len(stream._options.content) >= 65536
        streams.append(weakref.ref(stream._options))
        return stream

    def chunks():
        for i, event in enumerate(mixed_events()):
            yield (b"id: 1\n" if stop else b"") + wire(dict(event, sequence_number=i))
        reads.append("past terminal")

    monkeypatch.setattr(codex_runtime, "create_stream", remember)
    monkeypatch.setattr(codex_runtime, "_stream_drain_timeout", lambda: 0)
    with openai.OpenAI(
        api_key="fixture",
        base_url="http://127.0.0.1/v1",
        max_retries=0,
        http_client=httpx.Client(transport=httpx.MockTransport(lambda _: None)),
    ) as client:
        enabled = gc.isenabled()
        gc.disable()
        try:
            (result, seen, _), _ = observe(client, chunks())
            released = len(streams) == 1 and streams[0]() is None
        finally:
            if enabled:
                gc.enable()
        if stop:
            assert interrupted and not seen
        else:
            assert result.output_text == " word" * 120
        assert not reads
        assert released


def test_fragmented_batches_match_sdk(monkeypatch):
    rnd = random.Random(346)
    events = [dict(e, sequence_number=i) for i, e in enumerate(mixed_events())]
    with openai.OpenAI(
        api_key="fixture",
        base_url="http://127.0.0.1/v1",
        max_retries=0,
        http_client=httpx.Client(transport=httpx.MockTransport(lambda _: None)),
    ) as client:
        stock = client._make_sse_decoder
        for i in range(72):
            data = list(events)
            data[3] = dict(data[3], delta="✓🦊\n")
            data[5] = dict(data[5], item_id="other", summary_index=3)
            data[104] = dict(data[104], delta="\n   ")
            data[225] = dict(data[225], item_id="rotated")
            if i % 3 == 0:
                data[101] = dict(
                    data[101], item=dict(data[101]["item"], phase="analysis")
                )
            if i % 3 == 1:
                data[101] = dict(
                    data[101], item=dict(data[101]["item"], phase="commentary")
                )
                data.insert(
                    222,
                    dict(
                        type="response.output_item.done",
                        item=dict(data[101]["item"], status="completed"),
                        output_index=1,
                    ),
                )
            if i % 4 == 0:
                data.insert(
                    -1,
                    dict(
                        type="response.function_call_arguments.done",
                        item_id="fc",
                        output_index=2,
                        arguments="{}",
                    ),
                )
            if i % 6 == 0:
                data[-1] = dict(
                    type="response.incomplete",
                    response=dict(status="incomplete", output=[]),
                )
            if i % 7 == 0:
                data = data[: rnd.randrange(1, len(data))]
            body = b"".join(map(wire, data))
            if i % 8 == 0:
                body = body.replace(b"\n", b"\r\n")
            if i % 9 == 0:
                body = b": comment\n\n" + body
            if i % 10 == 0 and len(data) > 3:
                body = body.replace(
                    wire(data[3]), b'data: {"type":\ndata: "future"}\n\n', 1
                )
            if i % 11 == 0 and len(data) > 5:
                body = body[: body.find(wire(data[5]))] + b"data: broken\n\n"
            if i % 13 == 0 and len(data) > 5:
                body = (
                    body[: body.find(wire(data[5]))]
                    + b'data: {"error":{"message":"oops"}}\n\n'
                )
            size = rnd.choice([1, 85, 400, 4096, 65536, len(body)])
            chunks = [body[j : j + size] for j in range(0, len(body), size)]
            stop = rnd.choice([None, None, None, "text", "reason"])
            monkeypatch.setattr(client, "_make_sse_decoder", CustomDecoder)
            expected, _ = observe(client, chunks, stop)
            monkeypatch.setattr(client, "_make_sse_decoder", stock)
            actual, _ = observe(client, chunks, stop)
            assert actual == expected, (i, size, stop)


def test_carry_does_not_rearm_a_read_pause(monkeypatch):
    from agent.codex_stream_batch import DeltaBatch
    from agent.interrupt_control import InterruptControlMixin
    from agent.turn_boundary_handoff import mark_restarting_child, request

    agent = InterruptControlMixin()
    batch = DeltaBatch(SSEDecoder(), agent, lambda: False)
    mark_restarting_child(agent)
    request(agent, tool_round=False)
    waits = []
    monkeypatch.setattr(
        threading.Event, "wait", lambda self, timeout: waits.append(timeout)
    )
    batch.pause()
    assert not waits
    assert not agent._interrupt_waiters


def test_tls_backlog_stops_at_retirement():
    from agent.codex_stream_batch import DeltaBatch, _TLSStream

    reads = []

    class Socket:
        def settimeout(self, timeout):
            self.timeout = timeout

        def recv(self, size):
            reads.append(size)
            return b"abc"

    def check():
        if len(reads) == 2:
            raise TimeoutError("retired")
        return False

    sock = Socket()
    network = _TLSStream(sock)
    batch = DeltaBatch(SSEDecoder(), interrupted=check)
    network.reader.batch = batch
    batch.consume = lambda *args, **kwargs: False
    batch.pending = {"delta": "a"}
    batch.deadline = float("inf")
    with pytest.raises(TimeoutError, match="retired"):
        network.read(9, timeout=30)
    assert reads == [9, 6]
    assert sock.timeout == 30


@pytest.mark.parametrize("stop", ["blocked", "eof", "error", "cancel", "limit"])
def test_tls_pending_batch_reads_available_records_only(stop, monkeypatch):
    import httpcore

    monkeypatch.setattr("httpcore._backends.sync.is_socket_readable", lambda sock: False)

    from agent.codex_stream_batch import DeltaBatch, _StopRead, _TLSStream

    calls = []
    timeouts = []

    class Socket:
        def settimeout(self, timeout):
            timeouts.append(timeout)

        def recv(self, size):
            calls.append(size)
            if len(calls) <= 2:
                return b"abc"
            if stop == "blocked":
                raise ssl.SSLWantReadError()
            if stop == "eof":
                return b""
            if stop == "error" and len(calls) == 3:
                raise ConnectionResetError("peer reset")
            pytest.fail("unexpected extra pull")

    network = _TLSStream(Socket())
    batch = DeltaBatch(
        SSEDecoder(), interrupted=lambda: stop == "cancel" and len(calls) >= 2
    )
    network.reader.batch = batch
    batch.consume = lambda *args, **kwargs: False
    batch.pending = {"delta": "a"}
    batch.deadline = float("inf")
    assert network.read(6 if stop == "limit" else 9, timeout=30) == b"abcabc"
    assert timeouts == [0, 30]
    if stop == "error":
        del network.reader.batch
        assert network.get_extra_info("is_readable")
        with pytest.raises(httpcore.ReadError, match="peer reset"):
            network.read(9, timeout=30)
    elif stop == "cancel":
        with pytest.raises(_StopRead):
            network.read(9, timeout=30)
    assert len(calls) == (2 if stop in ("cancel", "limit") else 3)


def test_drain_keeps_sdk_events_after_terminal():
    from agent.codex_stream_batch import DeltaBatch

    events = list(mixed_events())
    decoder = DeltaBatch(SSEDecoder())
    decoder.consume = lambda _: False
    stream = decoder.iter_bytes(iter([wire(events[-1]) + wire(events[1])]))
    assert next(stream).json()["type"] == "response.completed"
    decoder.consume = None
    assert [item.json() for item in stream] == [events[1]]


@pytest.mark.parametrize(
    "end",
    [
        "complete",
        "cancel",
        "retire",
        "error",
        "slow",
        "burst",
        "buffered",
        "disconnect",
    ],
)
def test_tls_read_windows(monkeypatch, end):
    from agent import codex_stream_batch, process_bootstrap
    from agent.interrupt_control import InterruptControlMixin, wake_interrupt_waiters

    agent = InterruptControlMixin()
    agent.provider = "openai-codex"
    agent._interrupt_requested = False
    agent._active_codex_stream_request_token = object()
    now, reads, output, waits, blocked = [0.0], [], [], [], []
    agent._fire_stream_delta = lambda text: output.append((now[0], text))
    agent._fire_reasoning_delta = lambda text: pytest.fail(text)
    agent._touch_activity = lambda _: None
    agent._client_log_context = lambda: "fixture"
    gap = {"slow": 0.300, "burst": 0.0}.get(end, 0.012)
    delta = dict(
        type="response.output_text.delta",
        output_index=0,
        item_id="msg",
        content_index=0,
        logprobs=[],
    )
    payloads = [wire(dict(delta, delta=str(i), sequence_number=i)) for i in range(80)]
    terminal = wire(
        dict(
            type="response.completed",
            response=dict(id="r", status="completed", output=[]),
        )
    )
    payloads.append(
        b'data: {"error":{"message":"oops"}}\n\n' if end == "error" else terminal
    )

    class Socket:
        def settimeout(self, timeout):
            self.timeout = timeout

        def recv(self, size):
            if agent._interrupt_requested:
                pytest.fail("read after cancellation")
            if len(reads) == len(payloads):
                return b""
            due = (len(reads) + 1) * gap
            if due > now[0]:
                if self.timeout == 0:
                    raise ssl.SSLWantReadError()
                blocked.append(len(reads))
                now[0] = due
            data = payloads[len(reads)]
            reads.append(now[0])
            return data

    sock = Socket()
    monkeypatch.setattr(
        process_bootstrap, "_happy_eyeballs_create_connection", lambda *a, **k: sock
    )
    network = process_bootstrap._HappyEyeballsSyncBackend().connect_tcp("fixture", 443)
    network = network.start_tls(SimpleNamespace(wrap_socket=lambda *a, **k: sock))

    def source():
        while len(reads) < len(payloads):
            if len(reads) == 2:
                if end == "buffered":
                    agent._interrupt_requested = True
                elif end == "disconnect":
                    raise openai.APIError(
                        "disconnect",
                        httpx.Request("POST", "https://127.0.0.1/"),
                        body=None,
                    )
            yield network.read(65536, timeout=30)

    original = threading.Event.wait

    def wait(event, timeout=None):
        if event not in getattr(agent, "_interrupt_waiters", ()):
            return original(event, timeout)
        waits.append(timeout)
        if end in ("cancel", "retire"):
            agent._interrupt_requested = True
            if end == "retire":
                agent._active_codex_stream_request_token = None
            wake_interrupt_waiters(agent)
            return event.is_set()
        now[0] += timeout
        return False

    def reply(request):
        return httpx.Response(
            200,
            headers={"content-type": "text/event-stream"},
            stream=Chunks(source()),
            extensions={"http_version": b"HTTP/1.1", "network_stream": network},
        )

    monkeypatch.setattr(threading.Event, "wait", wait)
    monkeypatch.setattr(
        codex_stream_batch, "time", SimpleNamespace(monotonic=lambda: now[0])
    )
    with openai.OpenAI(
        api_key="fixture",
        base_url="https://127.0.0.1/v1",
        max_retries=0,
        http_client=httpx.Client(transport=httpx.MockTransport(reply)),
    ) as client:

        def run():
            return codex_runtime.run_codex_stream(
                agent, dict(model="fixture", input="fixture"), client
            )

        if end in ("error", "disconnect"):
            with pytest.raises(openai.APIError, match="oops|disconnect"):
                run()
        elif end == "retire":
            with pytest.raises(TimeoutError, match="retired"):
                run()
        else:
            result = run()
            assert result.output_text == "".join(t for _, t in output)
    assert output[0] == (gap, "0")
    assert not getattr(agent, "_interrupt_waiters", None)
    assert "".join(t for _, t in output) == "".join(
        map(str, range(min(len(reads), 80)))
    )
    if end in ("buffered", "disconnect"):
        assert len(reads) == 2 and sock.timeout == 30
        return
    if end in ("slow", "burst"):
        assert not waits
    else:
        assert waits and all(0 < delay <= 0.100 for delay in waits)
        assert len(blocked) < 30 and len(output) < 30
        assert now[0] <= len(reads) * gap + 0.100
    if end in ("cancel", "retire"):
        assert len(waits) == 1 and len(reads) < 80
    else:
        assert len(reads) == 81
    assert sock.timeout == 30
