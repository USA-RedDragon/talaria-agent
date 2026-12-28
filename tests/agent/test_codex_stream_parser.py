import json
from types import SimpleNamespace

import pytest
from openai._streaming import SSEDecoder

from agent import codex_stream_batch
from tests.agent.test_codex_round_cpu import mixed_events


def test_ordinary_delta_frames_bypass_generic_json_loads(monkeypatch):
    events = [
        dict(event, sequence_number=i)
        for i, event in enumerate(mixed_events())
        if event["type"].endswith(".delta")
    ]
    assert len(events) == 350
    frames = [
        f"event: {event['type']}\ndata: {json.dumps(event)}".encode()
        for event in events
    ]
    calls = []
    load = json.loads

    def record(value):
        calls.append(value)
        return load(value)

    monkeypatch.setattr(json, "loads", record)
    assert [codex_stream_batch._delta(frame) for frame in frames] == events
    assert len(calls) == 0


@pytest.mark.parametrize(
    "prefix", [b"data:", b"event: response.output_text.delta\ndata: \t"]
)
@pytest.mark.parametrize("delta", [" ", "é 🦊\u2028", '\t\n\r"\\', "\ud800"])
def test_delta_frame_preserves_json_strings_and_extra_fields(prefix, delta):
    expected = dict(
        type="response.output_text.delta",
        item_id="msg_🦊",
        output_index=0,
        delta=delta,
        content_index=2,
        sequence_number=1,
        extra={"item_id": "not the event item", "delta": ["not text"]},
    )
    payload = json.dumps(expected, ensure_ascii=delta == "\ud800").encode()
    assert codex_stream_batch._delta(prefix + payload + b" \t") == expected


@pytest.mark.parametrize(
    "suffix",
    [b"{}", b" x", b"\f", b"\xc2\xa0", b"\xff", b", {}", b"\ndata: {}"],
)
def test_invalid_suffix_does_not_bypass_stock_decoder(suffix):
    delta = b'{"type":"response.output_text.delta","item_id":"x","output_index":0,"delta":"y"}'
    assert codex_stream_batch._delta(b"data: " + delta + suffix) is None


def test_delta_batches_keep_exact_order_and_first_fragment(monkeypatch):
    monkeypatch.setattr(
        codex_stream_batch, "time", SimpleNamespace(monotonic=lambda: 0)
    )
    events = [dict(event, sequence_number=i) for i, event in enumerate(mixed_events())]
    batch = codex_stream_batch.DeltaBatch(SSEDecoder())
    seen = []
    batch.consume = lambda event, buffered=False: seen.append((event, buffered))

    def chunks():
        first, second, *rest = (
            f"event: {event['type']}\ndata: {json.dumps(event)}\n\n".encode()
            for event in events
        )
        yield first + second
        assert seen == [(events[0], False), (events[1], False)]
        yield b"".join(rest)

    for event in batch.iter_bytes(iter(chunks())):
        seen.append((event.json(), False))

    expected = [(events[0], False), (events[1], False)]
    expected += [
        (dict(events[2], delta=" fact" * 49), True),
        (events[51], False),
        (dict(events[52], delta=" fact" * 49), True),
        (events[101], False),
        (events[102], False),
        (dict(events[103], delta=" word" * 119), True),
        (events[222], False),
        (events[223], False),
        (dict(events[224], delta="abcd" * 128), True),
        (dict(events[352], delta='"}'), True),
        (events[353], False),
    ]
    assert seen == expected


@pytest.mark.parametrize("sequence_first", [False, True])
def test_repeated_deltas_materialize_only_at_boundaries(monkeypatch, sequence_first):
    monkeypatch.setattr(
        codex_stream_batch, "time", SimpleNamespace(monotonic=lambda: 0)
    )
    source = codex_stream_batch._delta
    objects = []

    def count(frame):
        objects.append(frame)
        return source(frame)

    monkeypatch.setattr(codex_stream_batch, "_delta", count)
    batch = codex_stream_batch.DeltaBatch(SSEDecoder())
    seen = []
    batch.consume = lambda event, buffered=False: seen.append(event)
    events = []
    for i in range(110):
        event = dict(
            type="response.output_text.delta",
            item_id="msg",
            output_index=0,
            content_index=0,
        )
        if sequence_first:
            event["sequence_number"] = i
        event["delta"] = 'λ "\\🦊\n' if i % 3 == 2 else " word"
        event["sequence_number"] = i
        event["logprobs"] = []
        events.append(event)
    chunk = b"".join(
        b"data: " + json.dumps(event, ensure_ascii=False).encode() + b"\n\n"
        for event in events
    )
    assert not list(batch.iter_bytes(iter([chunk])))
    assert seen == [
        events[0],
        dict(events[1], delta="".join(e["delta"] for e in events[1:])),
    ]
    assert len(objects) <= 2


@pytest.mark.parametrize("order", ["dso", "dos", "sod", "sdo", "ods", "osd"])
def test_padded_arguments_use_the_validated_envelope(order, monkeypatch):
    monkeypatch.setattr(codex_stream_batch, "time", SimpleNamespace(monotonic=lambda: 0))
    events = []
    for i in range(80):
        fields = {
            "d": ("delta", '{"file":"x\\y"}\n' if i % 2 else " λ"),
            "s": ("sequence_number", i),
            "o": ("obfuscation", f"p{i}"),
        }
        event = dict(type="response.function_call_arguments.delta", item_id="fc", output_index=0)
        event.update(fields[key] for key in order)
        events.append(event)
    frames = [b"data: " + json.dumps(e).encode() for e in events]
    layout = codex_stream_batch._layout(frames[1])
    assert layout
    for bad in [b'"bad\\!"', b'"x", "error":1', b'null', b'"\x00"']:
        assert not codex_stream_batch._continuation(frames[2].replace(b'"p2"', bad), layout)
    assert not codex_stream_batch._continuation(frames[2].replace(b'"fc"', b'"other"'), layout)
    original = codex_stream_batch._delta
    calls = []

    def parse(frame):
        calls.append(frame)
        return original(frame)

    monkeypatch.setattr(codex_stream_batch, "_delta", parse)
    batch = codex_stream_batch.DeltaBatch(SSEDecoder())
    seen = []
    batch.consume = lambda event, buffered=False: seen.append(event)
    assert not list(batch.iter_bytes(iter([b"\n\n".join(frames) + b"\n\n"])))
    assert seen == [events[0], dict(events[1], delta="".join(e["delta"] for e in events[1:]))]
    assert calls == frames[:2]


@pytest.mark.parametrize("sequence_first", [False, True])
def test_continuation_requires_the_entire_valid_envelope(sequence_first):
    data = dict(type="response.output_text.delta", item_id="msg", output_index=0)
    data.update(
        dict(sequence_number=8, delta="word")
        if sequence_first
        else dict(delta="word", sequence_number=8)
    )
    frame = b"data: " + json.dumps(data).encode()
    layout = codex_stream_batch._layout(frame)
    assert layout and codex_stream_batch._continuation(frame, layout) == "word"
    for i in range(len(frame)):
        assert not codex_stream_batch._continuation(frame[:i], layout)
    for bad in [b"00", b"+2", b"2.0", b"", b"true", b"9e", b'2, "error": 1']:
        assert not codex_stream_batch._continuation(frame.replace(b"8", bad), layout)
    for bad in [b"", b"\x00", b"\n", b"\xff", b"\\!", b'override", "delta":"error']:
        assert not codex_stream_batch._continuation(frame.replace(b"word", bad), layout)
    assert not codex_stream_batch._continuation(frame + b"{}", layout)
    assert not codex_stream_batch._continuation(frame.replace(b"msg", b"other"), layout)
    for extra in [
        b'"delta":"again"',
        b'"nested":{"delta":"a"}',
        b'"\\u0064elta":"extra"',
    ]:
        assert codex_stream_batch._layout(frame[:-1] + b", " + extra + b"}") is None

def test_lifecycle_events_reach_consumer_without_sdk_round_trip():
    batch = codex_stream_batch.DeltaBatch(SSEDecoder())
    seen = []
    batch.consume = lambda event, buffered=False: seen.append((event, buffered))
    first = dict(type="response.output_text.delta", item_id="m", output_index=0, delta="a")
    second = dict(first, delta="b")
    created = dict(type="response.created", response={"id": "r"})
    done = dict(type="response.output_text.done", text="ab")
    events = [created, first, second, done, first]
    chunk = b"".join(b"data: " + json.dumps(e).encode() + b"\n\n" for e in events)
    assert not list(batch.iter_bytes(iter([chunk])))
    assert seen == [(created, False), (first, False), (second, True), (done, False), (first, False)]
    error = dict(done, error={"message": "bad"})
    wire = b"data: " + json.dumps(error).encode() + b"\n\n"
    assert [event.json() for event in batch.iter_bytes(iter([wire]))] == [error]