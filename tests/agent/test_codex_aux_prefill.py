import logging
from types import SimpleNamespace

import pytest

from agent import auxiliary_client as aux


def guard(monkeypatch, *, task="compression", provider="openai-codex", timeout=300, override=None):
    clock = SimpleNamespace(now=0)
    monkeypatch.setattr(aux, "time", SimpleNamespace(monotonic=lambda: clock.now))
    with aux._relay_aux_call_scope((task,), {}):
        aux._set_relay_auxiliary_route(provider, "model", "codex_responses")
        return clock, aux._CodexStreamGuard(None, timeout, override)


def test_bounded_prefill_ticks_host_once_for_reasoning_start(monkeypatch, caplog):
    clock, stream = guard(monkeypatch)
    ticks = []
    with aux.aux_progress_hook(lambda: ticks.append(clock.now)):
        assert stream.effective_deadline() == 60
        clock.now = 2
        stream.on_event({"type": "response.created"})
        assert stream.effective_deadline() == 180
        clock.now = 3
        stream.on_event(SimpleNamespace(type="response.in_progress"))
        clock.now = 15
        stream.on_event({"type": "response.output_item.added", "item": {"type": "reasoning"}})
        clock.now = 65
        stream.on_event({"type": "response.output_item.added", "item": {"type": "reasoning"}})
        clock.now = 70
        stream.on_event({"type": "response.in_progress"})
        assert stream.effective_deadline() == 180
        assert ticks == [15] and not stream.saw_content.is_set()
        clock.now = 75
        stream.on_event({"type": "response.reasoning_summary_text.delta", "delta": "private"})
        assert stream.effective_deadline() == 135
        clock.now = 80
        stream.on_event({"type": "response.created"})
        assert stream.effective_deadline() == 135
        clock.now = 85
        stream.on_event({"type": "response.output_text.delta", "delta": "private"})
        assert ticks == [15, 75, 85]
        with caplog.at_level(logging.INFO, logger=aux.__name__):
            stream.finish()
        assert "created_ms=2000 in_progress_ms=3000 reasoning_ms=15000 first_output_ms=85000 total_ms=85000" in caplog.text
        assert "first_event_ms=2000" in caplog.text
        assert "private" not in caplog.text


@pytest.mark.parametrize("options,limit", [
    ({"task": "title"}, 60), ({"provider": "custom"}, 60), ({"override": 42}, 42), ({"timeout": 75}, 75),
])
def test_prefill_respects_task_route_and_operator_deadlines(monkeypatch, options, limit):
    clock, stream = guard(monkeypatch, **options)
    clock.now = 1
    stream.on_event({"type": "response.in_progress"})
    assert stream.effective_deadline() == limit


def test_created_alone_cannot_keep_stream_alive(monkeypatch):
    clock, stream = guard(monkeypatch)
    for clock.now in (1, 50, 100, 179):
        stream.on_event({"type": "response.created"})
    clock.now = 180
    with pytest.raises(TimeoutError, match="within 180.0s"):
        stream.on_event({"type": "response.in_progress"})


def test_late_ack_cannot_revive_a_silent_request(monkeypatch):
    clock, stream = guard(monkeypatch)
    clock.now = 60
    with pytest.raises(TimeoutError, match="within 60.0s"):
        stream.on_event({"type": "response.created"})


def test_keepalives_cannot_extend_prefill_or_overrun_host(monkeypatch):
    with aux.aux_stream_deadline(90):
        clock, stream = guard(monkeypatch)
    clock.now = 2
    stream.on_event({"type": "ping"})
    assert stream.effective_deadline() == 60
    stream.on_event({"type": "response.output_item.added", "item": {"type": "reasoning"}})
    assert stream.effective_deadline() == 90
    clock.now = 90
    with pytest.raises(TimeoutError, match="hard ceiling"):
        stream.on_event({"type": "response.in_progress"})
