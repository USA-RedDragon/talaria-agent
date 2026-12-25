"""The durable context generation is read from the store once per turn, and a bump is seen at once."""

from types import SimpleNamespace

import pytest

from agent import prompt_cache_clock as clock
from agent.prompt_cache_clock import CacheEvent, cache_window, cache_window_payload, context_witness, note_generation_bump

_ROUTE = ("openrouter", "https://openrouter.ai/api/v1", "anthropic/claude-sonnet-4.6")


class _CountingUsage:
    def __init__(self, generations):
        self.generations = dict(generations)
        self.reads = []

    def prompt_cache_generation(self, session_id):
        self.reads.append(session_id)
        return self.generations[session_id]


def _event(session_id, generation):
    return CacheEvent(
        route=_ROUTE, destination=_ROUTE, route_class="openrouter_claude", requested_ttl="1h", sent_at=1_000.0,
        read_tokens=0, write_tokens=4800, tier="1h", confidence="declared", reason="openrouter_honours_ttl",
        coverage={"1h": 4_600.0}, guaranteed_until=4_600.0, estimated_until=4_600.0, session_id=session_id,
        generation=generation)


def _agent(session_id, generation, turn="turn-1"):
    return SimpleNamespace(
        provider=_ROUTE[0], base_url=_ROUTE[1], model=_ROUTE[2], api_mode="chat_completions", session_id=session_id,
        _cache_ttl="1h", _use_prompt_caching=True, _prompt_cache_clock=_event(session_id, generation),
        _prompt_cache_clock_restored=True, _prompt_cache_turn=turn,
        context_compressor=SimpleNamespace(compression_count=0))


@pytest.fixture
def usage(monkeypatch):
    store = _CountingUsage({"s1": 0, "s2": 7})
    monkeypatch.setattr(clock, "_clock_store", lambda agent: store)
    return store


def _turn_call_sites(agent):
    cache_window(agent)
    cache_window(agent)
    context_witness(agent)
    context_witness(agent)
    cache_window_payload(agent)
    cache_window(agent)


def test_one_turn_reads_the_generation_once(usage):
    agent = _agent("s1", 0)
    _turn_call_sites(agent)
    assert usage.reads == ["s1"]


def test_bump_inside_a_turn_is_observed(usage):
    agent = _agent("s1", 0)
    assert cache_window(agent).reason == "openrouter_honours_ttl"
    usage.generations["s1"] = 3
    note_generation_bump("s1")
    assert cache_window(agent).reason == "compacted"
    assert context_witness(agent)[1] == 3
    assert usage.reads == ["s1", "s1"]


def test_bump_between_turns_is_observed(usage):
    agent = _agent("s1", 0)
    assert cache_window(agent).reason == "openrouter_honours_ttl"
    usage.generations["s1"] = 2
    agent._prompt_cache_turn = "turn-2"
    assert cache_window(agent).reason == "compacted"
    assert usage.reads == ["s1", "s1"]


def test_a_bump_from_another_agent_on_the_session_is_observed(usage):
    first, second = _agent("s1", 0), _agent("s1", 0)
    cache_window(first)
    usage.generations["s1"] = 1
    note_generation_bump("s1")
    assert context_witness(first)[1] == 1
    assert context_witness(second)[1] == 1


def test_sessions_never_share_a_remembered_generation(usage):
    first, second = _agent("s1", 0), _agent("s2", 7)
    assert context_witness(first)[1] == 0
    assert context_witness(second)[1] == 7
    note_generation_bump("s1")
    assert context_witness(second)[1] == 7
    assert usage.reads == ["s1", "s2"]


def test_outside_a_turn_every_call_reads(usage):
    agent = _agent("s1", 0, turn=None)
    cache_window(agent)
    cache_window(agent)
    assert usage.reads == ["s1", "s1"]


def test_turn_start_persist_keeps_the_turn_memo(usage):
    from agent.agent_runtime_helpers import note_turn_persisted
    from agent.prompt_cache_lifecycle import end_turn_prompt_cache_warming
    from agent.turn_context import _bind_turn_identity

    agent = _agent("s1", 0, turn=None)
    agent._persist_disabled = True
    _bind_turn_identity(agent, "task", None, None, None, None)
    note_turn_persisted(agent)
    _turn_call_sites(agent)
    assert usage.reads == ["s1"]
    end_turn_prompt_cache_warming(agent)
    cache_window(agent)
    cache_window(agent)
    assert usage.reads == ["s1", "s1", "s1"]
