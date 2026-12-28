"""Real SDK parsing at the Responses wire boundary, without provider traffic."""
import json
from types import SimpleNamespace
from typing import get_args

import httpx
import openai
import pytest
from openai.types.responses import ResponseStreamEvent

from agent import codex_runtime, codex_stream_batch, phase_cpu


def _wire(events):
    for event in events:
        yield f"event: {event['type']}\ndata: {json.dumps(event)}\n\n".encode()
    yield b"data: [DONE]\n\n"


def test_codex_common_events_do_not_validate_every_union_member(monkeypatch):
    from openai import _models

    common = dict(item_id="item", output_index=0, delta="word", sequence_number=1)
    events = [
        dict(common, type="response.output_text.delta", content_index=0, logprobs=[], extra="kept"),
        dict(common, type="response.output_text.delta", content_index=0),  # omitted logprobs
        dict(common, type="response.reasoning_summary_text.delta", summary_index=0),
        dict(common, type="response.reasoning_text.delta", content_index=0),
        dict(common, type="response.function_call_arguments.delta"),
        dict(type="response.function_call_arguments.done", item_id="fc", name="read", output_index=1,
             arguments="{}", sequence_number=5),
        dict(type="response.output_item.done", output_index=1, sequence_number=6,
             item=dict(type="function_call", call_id="call", name="read", arguments="{}", id="fc")),
        dict(type="response.completed", sequence_number=7, response=dict(id="r", status="completed", output=[])),
    ]
    responses = []

    def handle(request):
        responses.append(httpx.Response(200, headers={"content-type": "text/event-stream"},
                                        stream=httpx.ByteStream(b"".join(_wire(events)))))
        return responses[-1]

    validated = []
    validate = _models.validate_type

    def counted(*, type_, value):
        # construct_type removes Annotated metadata before its full-union attempt.
        if type_ is get_args(ResponseStreamEvent)[0]:
            validated.append(value["type"])
        return validate(type_=type_, value=value)

    monkeypatch.setattr(_models, "validate_type", counted)
    seen = []
    original = codex_runtime._codex_event_has_content
    monkeypatch.setattr(codex_runtime, "_codex_event_has_content", lambda event: seen.append(event) or original(event))
    text = []
    agent = SimpleNamespace(_interrupt_requested=False, _touch_activity=lambda _: None,
                            _fire_stream_delta=text.append, _fire_reasoning_delta=lambda _: None,
                            _client_log_context=lambda: "fixture")
    kwargs = dict(model="fixture", input="fixture")
    with openai.OpenAI(api_key="fixture", base_url="http://127.0.0.1/v1",
                       http_client=httpx.Client(transport=httpx.MockTransport(handle))) as client:
        expected = list(client.responses.create(**kwargs, stream=True))
        assert validated == [event["type"] for event in events]
        validated.clear()
        result = codex_runtime.run_codex_stream(agent, kwargs, client=client)
    assert len(responses) == 2 and all(response.is_closed for response in responses)
    assert result.id == "r" and text == ["word", "word"]
    assert [(type(e), e.model_dump(), e.model_fields_set) for e in seen] == [
        (type(e), e.model_dump(), e.model_fields_set) for e in expected
    ]
    assert validated == []


def test_codex_structural_models_match_stock_sdk_on_partial_and_complete_rows():
    from tests.agent.test_codex_round_cpu import events, mixed_events

    common = dict(item_id="m", output_index=1, content_index=0, summary_index=0, extra="preserved")
    sources = [*events(), *mixed_events()]
    sources.extend(dict(common, type=kind, **fields) for kind, fields in [
        ("response.in_progress", {"response": sources[0]["response"]}),
        ("response.reasoning_summary_text.done", {"text": "summary"}),
        ("response.reasoning_text.done", {"text": "finished"}),
        ("response.function_call_arguments.done", {"arguments": "{}", "name": "scan"}),
        *((f"response.content_part.{action}", {"part": {"type": "output_text", "text": "word", "annotations": []}})
          for action in ("added", "done")),
        *((f"response.reasoning_summary_part.{action}", {"part": {"type": "summary_text", "text": "fact"}})
          for action in ("added", "done")),
    ])
    frames = [dict(event, sequence_number=i) for i, event in enumerate(sources) if not event["type"].endswith(".delta")]
    frames.extend({"type": kind, "unexpected": [None]} for kind in sorted({event["type"] for event in frames}))

    def projection(stream):
        return [(type(event), event.model_dump(warnings=False), event.model_fields_set) for event in stream]

    with _client(b"".join(_wire(frames))) as client:
        expected = projection(_stream(client))
        assert len(expected) == len(frames)
        assert projection(codex_runtime._codex_delta_stream(_stream(client))) == expected


def _stream(client):
    return client.responses.create(model="fixture", input="fixture", stream=True)


def _client(body, *, strict=False):
    def send(request):
        return httpx.Response(200, headers={"content-type": "text/event-stream"}, stream=httpx.ByteStream(body))

    return openai.OpenAI(api_key="fixture", base_url="http://127.0.0.1/v1", _strict_response_validation=strict,
                         http_client=httpx.Client(transport=httpx.MockTransport(send)))


@pytest.mark.parametrize("batch", [False, True], ids=["sdk-pull", "inline-batch"])
def test_receive_partitions_parser_and_dispatch_cpu(monkeypatch, batch):
    from openai._streaming import SSEDecoder

    parent = "provider.receive.openai_codex"
    cpu = 0
    parse_calls = []
    deltas = []

    def measured_parser(parse):
        def invoke(*args):
            nonlocal cpu
            cpu += 10
            parse_calls.append(1)
            return parse(*args)
        return invoke

    def dispatch(text):
        nonlocal cpu
        cpu += 100
        deltas.append(text)

    monkeypatch.setattr(phase_cpu, "thread_time_ns", lambda: cpu)
    monkeypatch.setattr(SSEDecoder, "decode", measured_parser(SSEDecoder.decode))
    if batch:
        monkeypatch.setattr(codex_stream_batch, "_delta", measured_parser(codex_stream_batch._delta))
        monkeypatch.setattr(codex_stream_batch, "time", SimpleNamespace(monotonic=lambda: 0))
    else:
        monkeypatch.setattr(codex_runtime, "_batch_codex_stream", lambda *_: None)
    common = dict(type="response.output_text.delta", item_id="item", output_index=0, content_index=0, logprobs=[])
    events = [dict(common, sequence_number=i, delta=text) for i, text in enumerate(("A", "B", "C"))]
    events.append(dict(type="response.completed", response=dict(id="r", status="completed", output=[])))
    agent = SimpleNamespace(provider="openai-codex", _interrupt_requested=False, _touch_activity=lambda _: None,
                            _fire_stream_delta=dispatch, _fire_reasoning_delta=lambda _: None,
                            _client_log_context=lambda: "fixture")
    before = phase_cpu.snapshot()
    with _client(b"".join(_wire(events))) as client:
        result = codex_runtime.run_codex_stream(agent, dict(model="fixture", input="fixture"), client=client)
    after = phase_cpu.snapshot()

    def change(label, field):
        return after.get(label, {}).get(field, 0) - before.get(label, {}).get(field, 0)

    assert result.output_text == "ABC"
    assert deltas == (["A", "BC"] if batch else ["A", "B", "C"])
    assert parse_calls
    assert change(parent, "count") == 1
    assert change(f"{parent}.delta_dispatch", "cpu_ns") == 100 * len(deltas)
    assert change(f"{parent}.sse_parse", "cpu_ns") == 10 * len(parse_calls)


def test_receive_measures_terminal_usage_extraction_once(monkeypatch):
    label = "provider.receive.openai_codex.usage"
    cpu = 0
    field = codex_runtime._event_field

    def terminal_field(obj, name, *args):
        nonlocal cpu
        if name in {"usage", "service_tier"} and getattr(obj, "id", None) == "r":
            cpu += 100
        return field(obj, name, *args)

    monkeypatch.setattr(phase_cpu, "thread_time_ns", lambda: cpu)
    monkeypatch.setattr(codex_runtime, "_event_field", terminal_field)
    agent = SimpleNamespace(provider="openai-codex", _interrupt_requested=False, _touch_activity=lambda _: None,
                            _fire_stream_delta=lambda _: None, _fire_reasoning_delta=lambda _: None,
                            _client_log_context=lambda: "fixture")
    usage = dict(input_tokens=6, output_tokens=2, total_tokens=8)
    events = [dict(type="response.completed", response=dict(id="r", status="completed", output=[],
                                                          service_tier="default", usage=usage))]
    before = phase_cpu.snapshot()
    with _client(b"".join(_wire(events))) as client:
        result = codex_runtime.run_codex_stream(agent, dict(model="fixture", input="fixture"), client=client)
    after = phase_cpu.snapshot()
    assert result.usage.total_tokens == 8
    assert result.service_tier == "default"
    assert after.get(label, {}).get("count", 0) - before.get(label, {}).get("count", 0) == 1
    assert after[label]["cpu_ns"] - before.get(label, {}).get("cpu_ns", 0) == 200


def test_receive_measures_synchronous_hub_publish_exclusive_of_fanout_and_carry(monkeypatch):
    from io import StringIO

    from gateway.config import Platform
    from gateway.run_turn_runner import TurnRunner
    from gateway.session_authority import SessionAuthority
    from gateway.session_events import SessionEvents
    from gateway.turn_carry import _write_frame

    cpu = 0
    monkeypatch.setattr(phase_cpu, "thread_time_ns", lambda: cpu)
    stream = SessionEvents()
    seen = []
    note_reply = stream.note_reply

    def retain(*args):
        nonlocal cpu
        cpu += 100
        return note_reply(*args)

    def observe(frame):
        nonlocal cpu
        cpu += 200
        seen.append(frame["params"])

    class CarryFile(StringIO):
        def write(self, text):
            nonlocal cpu
            cpu += 300
            return super().write(text)

    carry = SimpleNamespace(events=CarryFile())
    stream.note_reply = retain
    stream.observers.add(observe)
    stream.mirror = lambda params: _write_frame(carry, params)
    authority = SessionAuthority.__new__(SessionAuthority)
    authority.sessions = {"fixture": SimpleNamespace(event_stream=stream)}
    authority.executing = {"fixture": 1}
    runner = TurnRunner.__new__(TurnRunner)
    runner._approval_owner = (authority, "fixture", 1)
    runner._ctx = SimpleNamespace(source=SimpleNamespace(platform=Platform.LOCAL), _run_still_current=lambda: True)
    delta, _ = runner._reply_callbacks()
    agent = SimpleNamespace(provider="openai-codex", _interrupt_requested=False, _touch_activity=lambda _: None,
                            _fire_stream_delta=delta, _fire_reasoning_delta=lambda _: None,
                            _client_log_context=lambda: "fixture")
    events = [dict(type="response.output_text.delta", item_id="item", output_index=0, content_index=0,
                   sequence_number=1, delta="Visible text", logprobs=[]),
              dict(type="response.completed", response=dict(id="r", status="completed", output=[]))]
    before = phase_cpu.snapshot()
    with _client(b"".join(_wire(events))) as client:
        result = codex_runtime.run_codex_stream(agent, dict(model="fixture", input="fixture"), client=client)
    after = phase_cpu.snapshot()

    def charge(label):
        return after.get(label, {}).get("cpu_ns", 0) - before.get(label, {}).get("cpu_ns", 0)

    assert result.output_text == stream.reply_for(1) == "Visible text"
    assert [(frame["type"], frame["payload"]["text"]) for frame in seen] == [("message.delta", "Visible text")]
    assert json.loads(carry.events.getvalue()) == seen[0]
    assert charge("provider.receive.openai_codex.hub_publish") == 100
    assert charge("gateway.events.fanout") == 200
    assert charge("gateway.restart_carry.frame_write") == 300


@pytest.mark.parametrize("drift", ["version", "missing_version", "missing_client", "missing_cast", "missing_strict",
                                   "other_cast", "missing_model", "missing_builder", "missing_validator", "strict"])
def test_sdk_drift_and_strict_validation_keep_stock_stream(monkeypatch, drift):
    import openai.types.responses as models

    with _client(b"data: [DONE]\n\n", strict=drift == "strict") as client, _stream(client) as stream:
        if drift == "version":
            monkeypatch.setattr(openai, "__version__", "2.55.0")
        elif drift == "missing_version":
            monkeypatch.delattr(openai, "__version__")
        elif drift == "missing_client":
            monkeypatch.delattr(stream, "_client")
        elif drift == "missing_cast":
            monkeypatch.delattr(stream, "_cast_to")
        elif drift == "missing_strict":
            monkeypatch.delattr(client, "_strict_response_validation")
        elif drift == "other_cast":
            monkeypatch.setattr(stream, "_cast_to", object)
        elif drift == "missing_model":
            monkeypatch.delattr(models, "ResponseTextDeltaEvent")
        elif drift == "missing_builder":
            monkeypatch.delattr(openai._models, "construct_type")
        elif drift == "missing_validator":
            monkeypatch.setattr(models.ResponseTextDeltaEvent, "model_validate", None)
        before = vars(stream).copy()
        assert codex_runtime._codex_delta_stream(stream) is stream
        assert vars(stream) == before


@pytest.mark.parametrize("body", [
    b'data: {"type":"response.output_text.delta","delta":[42],"logprobs":[{"token":"t"}]}\n\n',
    b'data: {"type":"response.future.delta","delta":"ok","future":{"field":3}}\n\n',
    b'data: {"type":"response.custom_tool_call_input.delta","delta":"tool"}\n\n',
    b'data: {"type":"response.failed","response":{"status":"failed"}}\n\n',
    b'data: {"type":["bad"]}\n\n',
    b'data: {"type":"error","error":{"message":"fixture error"}}\n\n',
    b'data: invalid JSON\n\n',
])
@pytest.mark.parametrize("strict", [False, True])
def test_unusual_frame_values_and_exceptions_match_sdk(body, strict):
    def observe(client, adapt):
        stream = adapt(_stream(client))
        try:
            return [(type(e), e.model_dump(warnings=False), e.model_fields_set) for e in stream]
        except (openai.APIError, ValueError, TypeError) as exc:
            return type(exc), str(exc), getattr(exc, "body", None)
        finally:
            assert stream.response.is_closed

    with _client(body, strict=strict) as client:
        stock = observe(client, lambda stream: stream)
        assert observe(client, codex_runtime._codex_delta_stream) == stock
