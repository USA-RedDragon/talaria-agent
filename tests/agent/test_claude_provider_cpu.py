from types import SimpleNamespace

import pytest

from agent.chat_completion_helpers import _dispatch_nonstreaming_api_request
from agent.phase_cpu import snapshot

_CLAUDE_ROUTES = [
    ("claude-pool", "claude_pool"),
    ("claude-subscription-directsdk-experimental", "claude_directsdk"),
]
_MESSAGES = [{"role": "user", "content": "hi"}]


def _count(counters, label):
    return counters.get(label, {}).get("count", 0)


def _client(create):
    return SimpleNamespace(
        chat=SimpleNamespace(completions=SimpleNamespace(create=create))
    )


@pytest.fixture
def fixture_agent():
    from run_agent import AIAgent

    agent = AIAgent(
        api_key="fixture-key",
        base_url="http://127.0.0.1:1/v1",
        model="fixture-model",
        provider="custom",
        quiet_mode=True,
        skip_context_files=True,
        skip_memory=True,
        enabled_toolsets=[],
    )
    try:
        yield agent
    finally:
        agent.close()


@pytest.mark.parametrize(
    ("provider", "label"), [*_CLAUDE_ROUTES, ("fixture-other", None)]
)
def test_plugin_stream_measures_create_then_raw_pulls(
    fixture_agent, monkeypatch, provider, label
):
    agent = fixture_agent
    agent.provider = provider
    observed = []

    class LazyStream:
        def __iter__(self):
            for content, finish in [("ok", None), (None, "stop")]:
                observed.append(snapshot())
                delta = SimpleNamespace(content=content, tool_calls=None)
                choice = SimpleNamespace(index=0, delta=delta, finish_reason=finish)
                yield SimpleNamespace(choices=[choice], model=agent.model, usage=None)

    def create(**kwargs):
        assert kwargs["stream"] is True
        assert kwargs["messages"] == _MESSAGES
        return LazyStream()

    monkeypatch.setattr(
        agent, "_create_request_openai_client", lambda **_kwargs: _client(create)
    )
    monkeypatch.setattr(
        agent, "_close_request_openai_client", lambda *_args, **_kwargs: None
    )
    before = snapshot()
    response = agent._interruptible_streaming_api_call(
        {"model": agent.model, "messages": _MESSAGES}
    )

    assert response.choices[0].message.content == "ok"
    assert len(observed) == 2
    after = snapshot()
    if label is None:
        assert {k: v for k, v in after.items() if k.startswith("provider.")} == {
            k: v for k, v in before.items() if k.startswith("provider.")
        }
        return
    send = f"provider.send.{label}"
    receive = f"provider.receive.{label}"
    assert _count(observed[0], send) - _count(before, send) == 1
    assert _count(observed[0], receive) - _count(before, receive) == 0
    assert _count(observed[1], receive) - _count(before, receive) == 1
    assert _count(after, receive) - _count(before, receive) == 3


@pytest.mark.parametrize(("provider", "label"), _CLAUDE_ROUTES)
def test_plugin_buffered_call_measures_only_opaque_create(monkeypatch, provider, label):
    agent = SimpleNamespace(provider=provider, api_mode="chat_completions")
    response = SimpleNamespace(
        choices=[SimpleNamespace(message=SimpleNamespace(content="buffered"))]
    )
    kwargs = {"model": "fixture-model", "messages": _MESSAGES}

    def create(**request):
        assert request == kwargs
        return response

    monkeypatch.setattr(
        "agent.host_routing.policy.prepare_agent_wire",
        lambda _agent, client, request: (client, request),
    )
    before = snapshot()
    assert (
        _dispatch_nonstreaming_api_request(
            agent, kwargs, make_client=lambda _reason: _client(create)
        )
        is response
    )
    after = snapshot()
    assert (
        _count(after, f"provider.send.{label}")
        - _count(before, f"provider.send.{label}")
        == 1
    )
    assert (
        _count(after, f"provider.receive.{label}")
        - _count(before, f"provider.receive.{label}")
        == 0
    )


def test_plugin_returning_buffered_completion_from_stream_create_does_not_record_receive(
    fixture_agent, monkeypatch
):
    agent = fixture_agent
    agent.provider = "claude-pool"
    message = SimpleNamespace(role="assistant", content="buffered", tool_calls=None)
    choice = SimpleNamespace(message=message, finish_reason="stop")
    completion = SimpleNamespace(choices=[choice], model=agent.model)
    monkeypatch.setattr(
        agent,
        "_create_request_openai_client",
        lambda **_kwargs: _client(lambda **_request: completion),
    )
    monkeypatch.setattr(
        agent, "_close_request_openai_client", lambda *_args, **_kwargs: None
    )
    before = snapshot()

    response = agent._interruptible_streaming_api_call(
        {"model": agent.model, "messages": _MESSAGES}
    )

    assert response.choices[0].message.content == "buffered"
    after = snapshot()
    assert _count(after, "model.stream.worker") - _count(before, "model.stream.worker") == 1
    assert (
        _count(after, "provider.send.claude_pool")
        - _count(before, "provider.send.claude_pool")
        == 1
    )
    assert (
        _count(after, "provider.receive.claude_pool")
        - _count(before, "provider.receive.claude_pool")
        == 0
    )
