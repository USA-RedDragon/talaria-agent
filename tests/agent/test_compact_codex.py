import pytest
from openai._streaming import SSEDecoder

from agent import codex_stream_batch as batch
from tests.agent.test_codex_stream_batch import wire


def _text(i, sequence=True):
    event = dict(
        type="response.output_text.delta",
        item_id="msg",
        output_index=0,
        content_index=1,
        logprobs=[],
        delta=f'"\n🦊{i}',
        obfuscation=f"pad{i}",
    )
    if sequence:
        event["sequence_number"] = i
    return event


@pytest.mark.parametrize("sequence", [True, False])
@pytest.mark.parametrize("ending", [b"\n", b"\r\n"])
def test_reuse_layout_across_reads_and_ticks(monkeypatch, sequence, ending):
    events = [_text(i, sequence) for i in range(300)]
    data = [wire(e).replace(b"\n", ending) for e in events]
    decoded = []
    parse = batch._delta

    def trace(frame):
        decoded.append(frame)
        return parse(frame)

    monkeypatch.setattr(batch, "_delta", trace)
    for mode in (None, "on"):
        if mode:
            monkeypatch.setenv("TALARIA_NATIVE_ROUND", mode)
        else:
            monkeypatch.delenv("TALARIA_NATIVE_ROUND", raising=False)
        decoded.clear()
        reader = batch.DeltaBatch(SSEDecoder())
        visible = []
        reader.consume = lambda event, **kw: visible.append(event["delta"])
        for other in reader.iter_bytes(iter(data)):
            visible.append(other.json()["delta"])
        assert visible == [e["delta"] for e in events]
        if mode:
            assert 0 < len(decoded) <= 2
        elif ending == b"\n":
            assert len(decoded) == len(events)


@pytest.mark.parametrize("provider", ["openai-codex", "openai"])
def test_dense_channels_and_interleaved_calls(monkeypatch, provider):
    from types import SimpleNamespace

    from agent import codex_runtime
    from tests.agent.test_codex_round_cpu import mixed_events
    from tests.agent.test_codex_stream_cpu import _client

    records = list(mixed_events())
    events = records[:222]
    parts = ['{"text":"', '🦊\\"', " x " * 200, '"}']
    for i in range(24):
        item = dict(
            type="function_call",
            name="read",
            id=f"item{i}",
            call_id=f"id{i}",
            arguments="",
        )
        events.append(
            dict(type="response.output_item.added", output_index=i + 2, item=item)
        )
    for part in parts:
        for i in range(24):
            events.append(
                dict(
                    type="response.function_call_arguments.delta",
                    output_index=i + 2,
                    item_id=f"item{i}",
                    delta=part,
                )
            )
    events.append(records[-1])
    body = b"".join(wire(dict(e, sequence_number=i)) for i, e in enumerate(events))
    results = []
    for mode in ("off", "on"):
        monkeypatch.setenv("TALARIA_NATIVE_ROUND", mode)
        text, reason = [], []
        agent = SimpleNamespace(
            provider=provider,
            _interrupt_requested=False,
            _touch_activity=lambda _: None,
            _client_log_context=lambda: "test",
            _fire_stream_delta=text.append,
            _fire_reasoning_delta=reason.append,
        )
        with _client(body) as client:
            result = codex_runtime.run_codex_stream(
                agent, dict(model="fixture", input="test"), client
            )
        assert [c.call_id for c in result.output[1:]] == [f"id{i}" for i in range(24)]
        assert [c.arguments for c in result.output[1:]] == ["".join(parts)] * 24
        results.append((result, "".join(text), "".join(reason)))
        if mode == "on":
            assert len(text) < 10 and len(reason) < 10
    assert results[0] == results[1]


def test_large_tool_fragments_join_once(monkeypatch):
    from agent.codex_runtime import _consume_codex_event_stream

    copies = []

    class Part(str):
        def __radd__(self, prefix):
            copies.append(len(prefix))
            return prefix + str(self)

    def stream():
        yield dict(
            type="response.output_item.added",
            output_index=0,
            item=dict(
                type="function_call",
                name="read",
                id="fc",
                call_id="call",
                arguments="old",
            ),
        )
        yield dict(
            type="response.function_call_arguments.done", item_id="fc", arguments="{"
        )
        for _ in range(1024):
            yield dict(
                type="response.function_call_arguments.delta",
                item_id="fc",
                delta=Part(" abc"),
            )
        yield dict(type="response.completed", response=dict(output=[]))

    for mode in ("off", "on"):
        copies.clear()
        monkeypatch.setenv("TALARIA_NATIVE_ROUND", mode)
        result = _consume_codex_event_stream(
            stream(), model="test", batch=batch.DeltaBatch(SSEDecoder())
        )
        assert result.output[0].arguments == "{" + " abc" * 1024
        assert len(copies) == (0 if mode == "on" else 1024)


@pytest.mark.parametrize("mode", ["off", "on"])
def test_uninstrumented_provider_stall_flushes_pending_tick(monkeypatch, mode):
    import threading
    from types import SimpleNamespace

    monkeypatch.setenv("TALARIA_NATIVE_ROUND", mode)
    seen = []
    delivered = threading.Event()
    tls = threading.local()
    tls.token = 871
    reader = batch.DeltaBatch(
        SSEDecoder(), SimpleNamespace(_stream_writer_tls=tls), lambda: False
    )

    def consume(event, **kwargs):
        seen.append((event["delta"], getattr(tls, "token", None)))
        if len(seen) >= 2:
            delivered.set()

    def chunks():
        yield wire(_text(0))
        assert seen == [(_text(0)["delta"], 871)]
        for i in range(1, 14):
            yield wire(_text(i))
        assert delivered.wait(2)
        assert len(seen) == (2 if mode == "on" else 14)
        yield wire(_text(14))

    reader.consume = consume
    assert not list(reader.iter_bytes(chunks()))
    assert "".join(text for text, _ in seen) == "".join(
        _text(i)["delta"] for i in range(15)
    )
    assert all(token == 871 for _, token in seen)


@pytest.mark.parametrize("mode", ["off", "on"])
def test_carry_abandons_pending_read_and_replays_once(tmp_path, monkeypatch, mode):
    import threading

    import httpx
    import openai
    from agent import turn_boundary_handoff as handoff
    from tests.agent import test_turn_boundary_handoff as turns
    from tests.agent.test_codex_stream_batch import Chunks

    monkeypatch.setenv("TALARIA_NATIVE_ROUND", mode)
    monkeypatch.setattr("agent.title_generator.maybe_auto_title", lambda *a, **kw: None)
    agent = turns._agent(turns._db(tmp_path), "s1")
    agent.api_mode, agent.provider = "codex_responses", "openai-codex"
    agent.model, agent.platform = "gpt-6.3-astra", "subagent"
    agent._api_max_retries, agent._auto_recovery_cycles = 1, 0
    aborted = threading.Event()
    delivered, requests = [], []

    def chunks():
        for i in range(5):
            yield wire(_text(i))
        handoff.mark_restarting_child(agent)
        handoff.request(agent, tool_round=False)
        assert aborted.wait(5)
        raise TimeoutError("retired read")

    def respond(req):
        requests.append(req.content)
        return httpx.Response(
            200, headers={"content-type": "text/event-stream"}, stream=Chunks(chunks())
        )

    with openai.OpenAI(
        api_key="fixture",
        base_url="http://127.0.0.1/v1",
        max_retries=0,
        http_client=httpx.Client(transport=httpx.MockTransport(respond)),
    ) as client:
        monkeypatch.setattr(agent, "_create_request_openai_client", lambda **kw: client)
        monkeypatch.setattr(
            agent, "_abort_request_openai_client", lambda *a, **kw: aborted.set()
        )
        monkeypatch.setattr(agent, "_fire_stream_delta", delivered.append)
        result = turns._run(agent, "search something")
    assert result.get("handed_off") and aborted.is_set() and len(requests) == 1
    assert delivered and delivered[0] == _text(0)["delta"]
    assert [row["role"] for row in turns._rows(tmp_path)] == ["user"]
    assert turns._resume(tmp_path)[1]["final_response"] == "done"
    assert [row["role"] for row in turns._rows(tmp_path)] == ["user", "assistant"]


@pytest.mark.parametrize("end", ["reconnect", "error", "cancel"])
def test_partial_stream_keeps_attempt_boundaries(monkeypatch, end):
    from types import SimpleNamespace

    import httpx
    import openai
    from agent.codex_runtime import run_codex_stream
    from tests.agent.test_codex_stream_batch import Chunks

    observed = []
    for mode in ("off", "on"):
        monkeypatch.setenv("TALARIA_NATIVE_ROUND", mode)
        text, requests = [], []
        agent = SimpleNamespace(
            provider="openai-codex",
            _interrupt_requested=False,
            _touch_activity=lambda _: None,
            _client_log_context=lambda: "test",
            _fire_stream_delta=text.append,
            _fire_reasoning_delta=lambda _: None,
        )

        def chunks():
            if len(requests) == 1:
                for i in range(12):
                    yield wire(_text(i)).replace(b"\n", b"\r\n")
                if end == "error":
                    yield b'data: {"error":{"message":"fixture failure"}}\n\n'
                elif end == "cancel":
                    agent._interrupt_requested = True
                    yield wire(_text(99))
                else:
                    raise httpx.ReadError("reopen")
            else:
                yield wire(_text(42))
                yield wire(
                    dict(
                        type="response.completed",
                        response=dict(status="completed", output=[]),
                    )
                )

        def respond(req):
            requests.append(req.content)
            return httpx.Response(
                200,
                headers={"content-type": "text/event-stream"},
                stream=Chunks(chunks()),
            )

        with openai.OpenAI(
            api_key="fixture",
            base_url="http://127.0.0.1/v1",
            max_retries=0,
            http_client=httpx.Client(transport=httpx.MockTransport(respond)),
        ) as client:
            try:
                result = run_codex_stream(
                    agent, dict(model="fixture", input="test"), client
                )
            except openai.APIError as exc:
                assert end == "error" and "fixture failure" in str(exc)
                result = exc.body
        assert len(requests) == (2 if end == "reconnect" else 1)
        if end == "reconnect":
            assert result.output_text == _text(42)["delta"]
        assert "".join(text) == "".join(_text(i)["delta"] for i in range(12)) + (
            _text(42)["delta"] if end == "reconnect" else ""
        )
        observed.append((requests, result, "".join(text)))
    assert observed[0] == observed[1]


def test_mixed_line_endings_survive_sdk_fallback(monkeypatch):
    monkeypatch.setenv("TALARIA_NATIVE_ROUND", "on")
    stream = wire(_text(0))[:-2] + b"\r\r\n" + wire(_text(1))
    cut = stream.index(b"\r") + 1
    for chunks in ([stream], [stream[:cut], stream[cut:]]):
        reader = batch.DeltaBatch(SSEDecoder())
        seen = []
        reader.consume = lambda event, **kw: seen.append(event["delta"])
        for event in reader.iter_bytes(iter(chunks)):
            seen.append(event.json()["delta"])
        assert seen == [_text(0)["delta"], _text(1)["delta"]]


def test_no_timer_falls_back_to_pull_flush(monkeypatch):
    def offline(*args, **kwargs):
        raise RuntimeError("scheduler unavailable")

    monkeypatch.setenv("TALARIA_NATIVE_ROUND", "on")
    monkeypatch.setattr("agent.lane_events.schedule", offline)
    reader = batch.DeltaBatch(SSEDecoder(), interrupted=lambda: False)
    seen = []
    reader.consume = lambda event, **kw: seen.append(event["delta"])

    def chunks():
        for i in range(5):
            yield wire(_text(i))
            assert seen == [_text(n)["delta"] for n in range(i + 1)]

    assert not list(reader.iter_bytes(chunks()))
