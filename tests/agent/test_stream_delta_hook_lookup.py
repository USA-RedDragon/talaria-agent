"""The token path resolves plugin stream observers once per model response, not per delta."""

from unittest.mock import patch

from tests.agent.test_first_chunk_at_hook import agent


def _counting(callbacks):
    calls = []

    def lookup(name):
        calls.append(name)
        return callbacks()

    return calls, lookup


def _stream(agent, n, kind="text"):
    agent._reset_stream_delivery_tracking()
    for i in range(n):
        if kind == "text":
            agent._fire_stream_delta(f"w{i} ")
        else:
            agent._fire_reasoning_delta(f"r{i} ")


def test_a_thousand_deltas_look_up_observers_once(agent):
    seen = []
    agent.stream_delta_callback = seen.append
    calls, lookup = _counting(lambda: ())
    with patch("hermes_cli.plugins.iter_hook_callbacks", side_effect=lookup):
        _stream(agent, 1000)
    assert "".join(seen) == "".join(f"w{i} " for i in range(1000))
    assert calls.count("on_stream_delta") <= 1, len(calls)


def test_registered_observer_gets_every_delta_and_a_new_stream_sees_a_new_one(agent):
    agent.stream_delta_callback = lambda _t: None
    registered = []
    queued = []

    def callbacks():
        return tuple(registered)

    def enqueue(event, **fields):
        queued.append((event, fields.get("delta")))
        return True

    _, lookup = _counting(callbacks)
    with patch("hermes_cli.plugins.iter_hook_callbacks", side_effect=lookup), \
            patch("agent.plugin_stream_hooks.enqueue_plugin_stream_hook", side_effect=enqueue):
        _stream(agent, 3)
        assert queued == []
        registered.append(lambda **_: None)
        _stream(agent, 3)
    assert queued == [("on_stream_delta", f"w{i} ") for i in range(3)]


def test_reasoning_deltas_reach_a_registered_observer(agent):
    agent.reasoning_callback = lambda _t: None
    queued = []

    def enqueue(event, **fields):
        queued.append((event, fields.get("kind")))
        return True

    with patch("hermes_cli.plugins.iter_hook_callbacks", return_value=(lambda **_: None,)), \
            patch("agent.plugin_stream_hooks.stream_reasoning_deltas_enabled", return_value=True), \
            patch("agent.plugin_stream_hooks.enqueue_plugin_stream_hook", side_effect=enqueue):
        _stream(agent, 2, kind="reasoning")
    assert queued and all(e == ("on_stream_delta", "reasoning") for e in queued)
