"""A stream stamps the agent's activity at most every 250 ms, and every chunk still counts."""

import time

import pytest

from agent import chat_completion_helpers as h
from agent.activity_tracking import ActivityTrackingMixin


class _Agent(ActivityTrackingMixin):
    session_id = None
    _session_db = None

    def __init__(self):
        self.touches = []

    def _touch_activity(self, desc, **kw):
        self.touches.append(desc)
        super()._touch_activity(desc, **kw)


class _Delta:
    content = "abcd"
    reasoning_content = None
    reasoning = None
    tool_calls = None


class _Choice:
    delta = _Delta()


class _Chunk:
    choices = [_Choice()]


@pytest.fixture
def clock(monkeypatch):
    now = [1_000.0]
    monkeypatch.setattr(time, "time", lambda: now[0])
    return now


def _call(agent):
    call = h._StreamingCall.__new__(h._StreamingCall)
    call.agent = agent
    call.last_chunk_time = {"t": 0.0}
    return call


def test_a_burst_of_chunks_stamps_activity_once(clock):
    agent, diag = _Agent(), {}
    call = _call(agent)
    for _ in range(100):
        clock[0] += 0.002
        call._count_chunk(diag, _Chunk())
    assert agent.touches == ["receiving stream response"]
    assert diag["chunks"] == 100
    assert diag["bytes"] == 100 * (40 + 4)
    assert call.last_chunk_time["t"] == clock[0]


def test_a_long_stream_stamps_every_quarter_second(clock):
    agent = _Agent()
    call = _call(agent)
    for _ in range(100):
        clock[0] += 0.01
        call._count_chunk({}, _Chunk())
    assert 4 <= len(agent.touches) <= 5
    assert agent._last_activity_ts == pytest.approx(clock[0], abs=0.25)


def test_another_activity_is_overwritten_by_the_next_chunk(clock):
    agent = _Agent()
    call = _call(agent)
    call._count_chunk({}, _Chunk())
    agent._touch_activity("waiting for provider response (streaming)")
    clock[0] += 0.001
    call._count_chunk({}, _Chunk())
    assert agent._last_activity_desc == "receiving stream response"
    assert agent._last_activity_ts == clock[0]
