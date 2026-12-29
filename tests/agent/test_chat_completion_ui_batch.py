import json
from contextvars import ContextVar
from itertools import groupby
from threading import Event, Thread
from time import monotonic
from types import SimpleNamespace

import pytest
from openai.types.chat import ChatCompletionChunk

from agent.chat_completion_helpers import interruptible_streaming_api_call
from agent.interrupt_control import wake_interrupt_waiters
from run_agent import AIAgent


_INTRO = ("First", " words", " now")


def _chunk(delta=None, finish=None, *, usage=None, sdk=False):
    data = dict(
        id="chatcmpl-fixture", model="fixture", created=0, object="chat.completion.chunk",
        choices=[] if delta is None else [dict(index=0, delta=delta, finish_reason=finish)],
        usage=usage,
    )
    if sdk:
        return ChatCompletionChunk.model_validate(data)
    data["choices"] = [SimpleNamespace(
        index=0, delta=SimpleNamespace(**choice["delta"]), finish_reason=finish,
    ) for choice in data["choices"]]
    return SimpleNamespace(**data)


@pytest.fixture
def make_call(monkeypatch):
    def make(provider, chunks, events, *, platform=None, on_text=None):
        agent = AIAgent(
            api_key="fixture", base_url="https://fixture.invalid/v1", model="fixture",
            quiet_mode=True, skip_context_files=True, skip_memory=True,
        )
        agent.api_mode = "chat_completions"
        agent.provider = provider
        if platform:
            agent.platform = platform
        def display(text):
            events.append(("text", text))
            if on_text:
                on_text(agent, text)
        agent.stream_delta_callback = display
        agent.reasoning_callback = lambda text: events.append(("reasoning", text))
        agent.tool_gen_callback = lambda name: events.append(("tool", name))
        agent.tool_start_callback = lambda call_id, name, args: events.append(("server_start", (call_id, name, args)))
        agent.tool_complete_callback = lambda call_id, name, args, result: events.append(("server_end", (call_id, name, args, result)))
        client = SimpleNamespace(chat=SimpleNamespace(completions=SimpleNamespace(create=lambda **_: iter(chunks))))
        monkeypatch.setattr(agent, "_create_request_openai_client", lambda **_: client)
        monkeypatch.setattr(agent, "_close_request_openai_client", lambda *a, **kw: None)
        monkeypatch.setattr(agent, "_abort_request_openai_client", lambda *a, **kw: None)
        return agent, lambda: interruptible_streaming_api_call(
            agent, {"model": "fixture"}, on_first_delta=lambda: events.append(("first", None)),
        )
    return make


def _group(events):
    grouped = []
    for kind, group in groupby(events, key=lambda event: event[0]):
        values = [value for _, value in group]
        grouped.append((kind, "".join(values) if kind in {"text", "reasoning"} else values))
    return grouped


@pytest.mark.parametrize(("provider", "sdk"), [("openai", True), ("claude-pool", False)])
def test_batches_plain_text_without_changing_response(monkeypatch, make_call, provider, sdk):
    words = [f" token {i}✓" for i in range(256)]
    chunks = [*(_chunk({"content": word}, sdk=sdk) for word in words), _chunk({}, "stop", sdk=sdk)]
    captures = []
    for flag in ("off", "on"):
        monkeypatch.setenv("TALARIA_NATIVE_ROUND", flag)
        events = []
        agent, call = make_call(provider, chunks, events)
        response = call()
        captures.append((response, events, agent._current_streamed_assistant_text))
    off, on = captures
    assert on[0] == off[0]
    assert on[2] == off[2] == "".join(words)
    assert _group(on[1]) == _group(off[1])
    assert on[1][1:4] == [("text", word) for word in words[:3]]
    assert len(off[1]) == len(words) + 1
    assert len(on[1]) < len(off[1]) // 4


@pytest.mark.parametrize(("platform", "scheduler"), [(None, "on"), ("cron", "off")])
def test_delivers_pending_text_while_provider_is_blocked(monkeypatch, make_call, platform, scheduler):
    monkeypatch.setenv("TALARIA_NATIVE_ROUND", "on")
    monkeypatch.setenv("TALARIA_LANE_EVENTS", scheduler)
    context = ContextVar("chat_ui_fixture", default=None)
    shown = Event()
    observed = []

    def display(_agent, text):
        if text not in _INTRO:
            observed.append((context.get(), text, monotonic()))
            shown.set()

    reading = []

    def chunks():
        context.set("provider-context")
        yield from (_chunk({"content": text}) for text in _INTRO)
        yield _chunk({"content": " second"})
        yield _chunk({"content": " third"})
        reading.append(monotonic())
        assert shown.wait(0.2)
        yield _chunk({}, "stop")

    _, call = make_call("claude-pool", chunks(), [], platform=platform, on_text=display)
    assert call().choices[0].message.content == "First words now second third"
    assert [(value, text) for value, text, _ in observed] == [("provider-context", " second third")]
    assert 0 <= observed[0][2] - reading[0] < 0.2


def test_interrupt_aborts_provider_while_timed_ui_callback_is_blocked(monkeypatch, make_call):
    monkeypatch.setenv("TALARIA_NATIVE_ROUND", "on")
    monkeypatch.setenv("TALARIA_LANE_EVENTS", "on")
    callback_entered, release_callback, provider_aborted = Event(), Event(), Event()
    result = []

    def chunks():
        yield from (_chunk({"content": text}) for text in _INTRO)
        yield _chunk({"content": " second"})
        yield _chunk({"content": " third"})
        provider_aborted.wait(2)
        raise ConnectionError("closed after interrupt")

    def display(_agent, text):
        if text == " second third":
            callback_entered.set()
            release_callback.wait(2)

    agent, call = make_call("claude-pool", chunks(), [], on_text=display)
    monkeypatch.setattr(agent, "_abort_request_openai_client", lambda *a, **kw: provider_aborted.set())

    def turn():
        try:
            result.append(call())
        except Exception as exc:
            result.append(exc)

    thread = Thread(target=turn)
    thread.start()
    try:
        assert callback_entered.wait(1)
        agent._interrupt_requested = True
        wake_interrupt_waiters(agent)
        aborted_while_callback_blocked = provider_aborted.wait(0.5)
    finally:
        release_callback.set()
        thread.join(3)
    assert not thread.is_alive()
    assert aborted_while_callback_blocked
    assert len(result) == 1 and isinstance(result[0], InterruptedError)


def _tool(index, *, call_id=None, name=None, args=None):
    return SimpleNamespace(index=index, id=call_id, type="function",
                           function=SimpleNamespace(name=name, arguments=args))


def test_preserves_visible_order_and_exact_interleaved_tool_calls(monkeypatch, make_call):
    usage = dict(prompt_tokens=17, completion_tokens=23, total_tokens=40)
    server_start = dict(phase="start", id="provider-call", name="web_search", args={"q": "fixture"})
    server_end = dict(phase="complete", id="provider-call", name="web_search", result="fixture result")
    chunks = [
        _chunk({"content": "Heading"}),
        _chunk({"content": " has"}),
        _chunk({"content": " some"}),
        _chunk({"content": " ordinary"}),
        _chunk({"content": " text"}),
        _chunk({"model_extra": {"server_tool_events": [server_start]}}),
        _chunk({"content": " after"}),
        _chunk({"content": " start"}),
        _chunk({"model_extra": {"server_tool_events": [server_end]}}),
        _chunk({"content": "\n<thi"}),
        _chunk({"content": "nk>hidden reasoning</th"}),
        _chunk({"content": "ink>"}),
        _chunk({"content": "\n<memory-"}),
        _chunk({"content": "context>\nprivate recall\n"}),
        _chunk({"content": "</memory-context>visible"}),
        _chunk({"content": " after", "reasoning_content": "Structured reasoning. "}),
        _chunk({"content": " fences"}),
        _chunk({"content": ":"}),
        _chunk({"content": " grounded"}),
        _chunk({"tool_calls": [_tool(1, call_id="callB", name="second", args='{"x":')]}),
        _chunk({"tool_calls": [_tool(0, call_id="callA", name="first", args='{"value":"')]}),
        _chunk({"tool_calls": [_tool(1, args='17}'), _tool(0, args='✓"}')]}),
        _chunk({}, "tool_calls"),
        _chunk(usage=usage),
    ]
    captures = []
    for flag in ("off", "on"):
        monkeypatch.setenv("TALARIA_NATIVE_ROUND", flag)
        events = []
        agent, call = make_call("claude-pool", chunks, events)
        response = call()
        captures.append((response, _group(events), agent._server_tool_records, agent._current_streamed_assistant_text))
    assert captures[0] == captures[1]
    response, ordered, server_tools, visible = captures[1]
    assert "visible after fences: grounded" in visible
    assert "private recall" not in visible and "hidden reasoning" not in visible
    assert [kind for kind, _ in ordered if kind in {"server_start", "server_end", "tool"}] == [
        "server_start", "server_end", "tool",
    ]
    assert ordered[-1] == ("tool", ["second", "first"])
    assert [record["result"] for record in server_tools] == ["fixture result"]
    assert response.usage == usage
    choice = response.choices[0]
    assert choice.finish_reason == "tool_calls"
    assert [(tc.id, tc.function.name, tc.function.arguments) for tc in choice.message.tool_calls] == [
        ("callA", "first", '{"value":"✓"}'), ("callB", "second", '{"x":17}'),
    ]


@pytest.mark.parametrize("fault", ["transport", "decode"])
def test_pending_text_becomes_the_same_partial_on_failure(monkeypatch, make_call, fault):
    def chunks():
        yield from (_chunk({"content": text}) for text in _INTRO)
        yield _chunk({"content": " pending"})
        yield _chunk({"content": " before error"})
        if fault == "decode":
            raise json.JSONDecodeError("provider frame", "not a JSON frame", 0)
        raise ConnectionError("connection ended")

    outcomes = []
    for flag in ("off", "on"):
        monkeypatch.setenv("TALARIA_NATIVE_ROUND", flag)
        events = []
        agent, call = make_call("claude-pool", chunks(), events)
        terminal = agent._emit_stream_end

        def end_stream(**fields):
            events.append(("end", fields))
            terminal(**fields)

        monkeypatch.setattr(agent, "_emit_stream_end", end_stream)
        response = call()
        outcomes.append((response, _group(events), agent._current_streamed_assistant_text))
    assert outcomes[0] == outcomes[1]
    response, events, visible = outcomes[1]
    assert visible == "First words now pending before error"
    assert response.choices[0].message.content == visible
    assert events[1] == ("text", visible)
    assert events[2][0] == "end" and events[2][1][0]["finished"] is False


def test_stream_reader_flushes_an_overdue_batch_when_scheduler_has_not_run(monkeypatch, make_call):
    from agent import chat_completion_ui_batch

    monkeypatch.setenv("TALARIA_NATIVE_ROUND", "on")
    clock = [0.0]
    scheduled = []
    cancelled = []
    events = []
    observed = []

    def schedule(callback, interval, *, kind):
        scheduled.append((callback, interval, kind))
        return SimpleNamespace(cancel=lambda: cancelled.append(callback))

    monkeypatch.setattr(chat_completion_ui_batch, "schedule", schedule)
    monkeypatch.setattr(chat_completion_ui_batch, "monotonic", lambda: clock[0], raising=False)

    def chunks():
        yield from (_chunk({"content": text}) for text in _INTRO)
        yield _chunk({"content": " buffering"})
        yield _chunk({"content": " again"})
        observed.append(events[-1])
        clock[0] += 0.1
        yield _chunk({"content": " next"})
        observed.append(events[-1])
        observed.append(scheduled[0][0]())
        observed.append(events[-1])
        yield _chunk({}, "stop")

    _, call = make_call("claude-pool", chunks(), events)
    assert call().choices[0].message.content == "First words now buffering again next"
    assert observed == [("text", _INTRO[-1]), ("text", " buffering again"), False, ("text", " buffering again")]
    assert [callback for callback, _, _ in scheduled] == cancelled
    assert all(0 < interval <= 0.075 and kind == "provider_activity" for _, interval, kind in scheduled)
    assert events[-1] == ("text", " next")
