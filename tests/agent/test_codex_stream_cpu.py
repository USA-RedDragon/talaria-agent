"""Real SDK parsing at the Responses wire boundary, without provider traffic."""
import json
from types import SimpleNamespace
from typing import get_args

import httpx
import openai
import pytest
from openai.types.responses import ResponseStreamEvent

from agent import codex_runtime


def _wire(events):
    for event in events:
        yield f"event: {event['type']}\ndata: {json.dumps(event)}\n\n".encode()
    yield b"data: [DONE]\n\n"


def test_codex_deltas_do_not_validate_every_union_member(monkeypatch):
    from openai import _models

    common = dict(item_id="item", output_index=0, delta="word", sequence_number=1)
    events = [
        dict(common, type="response.output_text.delta", content_index=0, logprobs=[], extra="kept"),
        dict(common, type="response.output_text.delta", content_index=0),  # omitted logprobs
        dict(common, type="response.reasoning_summary_text.delta", summary_index=0),
        dict(common, type="response.reasoning_text.delta", content_index=0),
        dict(common, type="response.function_call_arguments.delta"),
        dict(type="response.completed", sequence_number=6, response=dict(id="r", status="completed", output=[])),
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
    assert validated == ["response.completed"]


def _stream(client):
    return client.responses.create(model="fixture", input="fixture", stream=True)


def _client(body, *, strict=False):
    def send(request):
        return httpx.Response(200, headers={"content-type": "text/event-stream"}, stream=httpx.ByteStream(body))

    return openai.OpenAI(api_key="fixture", base_url="http://127.0.0.1/v1", _strict_response_validation=strict,
                         http_client=httpx.Client(transport=httpx.MockTransport(send)))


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

@pytest.mark.parametrize('kind,platform,gap,batch', [
    ('function_call_arguments', 'subagent', 0.025, True),
    ('function_call_arguments', 'subagent', 0.0, False),
    ('function_call_arguments', 'subagent', 0.5, False),
    ('function_call_arguments', 'gui', 0.025, False),
    ('output_text', 'subagent', 0.025, False),
])
def test_delegated_argument_stream_batches_blocking_reads(monkeypatch, kind, platform, gap, batch):
    from agent.interrupt_control import InterruptControlMixin

    class Agent(InterruptControlMixin):
        provider = 'openai-codex'
        _interrupt_requested = False

        def _touch_activity(self, message):
            activity.append(now[0])

        def _client_log_context(self):
            return 'test'

    agent = Agent()
    agent.platform = platform
    now, activity, output, waits, blocked = [0.0], [], [], [], []
    agent._fire_stream_delta = output.append
    agent._fire_reasoning_delta = output.append
    original_wait = codex_runtime.threading.Event.wait

    def wait(event, timeout=None):
        if event in getattr(agent, '_interrupt_waiters', ()):
            waits.append((len(activity), timeout))
            now[0] += timeout
            return False
        return original_wait(event, timeout)

    def records():
        for n in range(80):
            due = (n + 1) * gap
            if due > now[0]:
                blocked.append(n)
                now[0] = due
            yield dict(type=f'response.{kind}.delta', delta='a', output_index=0, item_id='item')
        yield dict(type='response.completed', response=dict(id='r', status='completed', output=[]))

    monkeypatch.setattr(codex_runtime, 'time', SimpleNamespace(time=lambda: now[0], monotonic=lambda: now[0]))
    monkeypatch.setattr(codex_runtime.threading.Event, 'wait', wait)
    client = SimpleNamespace(responses=SimpleNamespace(create=lambda **kw: records()))
    result = codex_runtime.run_codex_stream(agent, {'model': 'fixture'}, client=client)
    assert result.status == 'completed' and len(activity) == 81
    assert not getattr(agent, '_interrupt_waiters', None)
    if batch:
        assert len(blocked) < 40
        assert waits[0][0] >= 3 and all(0 < timeout <= .125 for _, timeout in waits)
        assert activity[0] == gap and now[0] <= 80 * gap + .125
    else:
        assert not waits
    if kind == 'output_text':
        assert output == ['a'] * 80


@pytest.mark.parametrize('retired', [True, False])
def test_argument_window_stops_before_another_pull(monkeypatch, retired):
    from agent.interrupt_control import InterruptControlMixin, wake_interrupt_waiters

    agent = InterruptControlMixin()
    agent._interrupt_requested = False
    now, entered = [0.0], []

    def source():
        for i in range(3):
            now[0] += .020
            yield dict(type='response.function_call_arguments.delta', delta=str(i))
        pytest.fail('pulled again after cancellation')

    def stop(wake, timeout):
        assert wake in agent._interrupt_waiters
        entered.append(timeout)
        agent._interrupt_requested = True
        wake_interrupt_waiters(agent)
        return wake.is_set()

    def check():
        if retired and agent._interrupt_requested:
            raise TimeoutError('retired')
        return agent._interrupt_requested

    monkeypatch.setattr(codex_runtime, 'time', SimpleNamespace(monotonic=lambda: now[0]))
    monkeypatch.setattr(codex_runtime.threading.Event, 'wait', stop)
    reader = codex_runtime._argument_read_windows(agent, source(), check)
    assert ''.join(next(reader)['delta'] for _ in range(3)) == '012'
    with pytest.raises(TimeoutError if retired else StopIteration):
        next(reader)
    assert len(entered) == 1 and not agent._interrupt_waiters
