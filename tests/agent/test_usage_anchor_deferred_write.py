"""Per-call usage anchors reach the session row once, at the session's next persist; clears land at once."""

from types import SimpleNamespace

import pytest

from agent.session_persistence import SessionPersistenceMixin
from agent.usage_anchor import (
    USAGE_ANCHOR_MODEL_CONFIG_KEY, _serialize, capture_usage_anchor, read_usage_anchor, set_usage_anchor,
)


class _Agent(SessionPersistenceMixin):
    def __init__(self, db, sid):
        self.session_id, self._session_db, self.persistence = sid, db, db
        self._persist_disabled = False
        self._usage_anchor = self._turn_base_usage_anchor = None
        self.flushed = []

    def _drop_trailing_empty_response_scaffolding(self, messages):
        pass

    def _flush_messages_to_session_db(self, messages, conversation_history=None):
        self.flushed.append(len(messages))


@pytest.fixture
def store(tmp_path):
    from persistence_assembly import open_persistence, profile_scope
    from tests.fixtures.storage_seed import seed_session

    db = open_persistence(profile_scope(home=tmp_path))
    seed_session(db, "s1", "cli")
    yield db
    db.close()


def _history(n):
    return [{"role": "user" if i % 2 == 0 else "assistant", "content": f"m{i}"} for i in range(n)]


def _count_writes(monkeypatch, db):
    writes = []
    real = db.sessions.patch_model_config

    def spy(session_id, patch):
        writes.append(patch)
        return real(session_id, patch)

    monkeypatch.setattr(db.sessions, "patch_model_config", spy)
    return writes


def test_a_turns_anchors_are_written_once_at_persist(store, monkeypatch):
    writes = _count_writes(monkeypatch, store)
    agent = _Agent(store, "s1")
    anchors = [capture_usage_anchor(1_000 * (i + 1), 10, _history(i + 2)) for i in range(5)]
    for i, anchor in enumerate(anchors):
        set_usage_anchor(agent, anchor, turn_base=i == 0, defer=True)
    assert writes == []
    assert agent._usage_anchor is anchors[-1] and agent._turn_base_usage_anchor is anchors[0]
    agent._persist_session(_history(6))
    agent._persist_session(_history(6))
    assert writes == [{USAGE_ANCHOR_MODEL_CONFIG_KEY: _serialize(anchors[-1])}]
    assert read_usage_anchor(store, "s1", persistence=store) == _serialize(anchors[-1])


def test_a_clear_is_written_at_once_and_drops_the_deferred_anchor(store, monkeypatch):
    agent = _Agent(store, "s1")
    set_usage_anchor(agent, capture_usage_anchor(5_000, 10, _history(2)))
    set_usage_anchor(agent, capture_usage_anchor(6_000, 10, _history(4)), defer=True)
    writes = _count_writes(monkeypatch, store)
    set_usage_anchor(agent, None)
    assert writes == [{USAGE_ANCHOR_MODEL_CONFIG_KEY: None}]
    agent._persist_session(_history(4))
    assert len(writes) == 1
    assert read_usage_anchor(store, "s1", persistence=store) is None


def test_an_immediate_write_is_unchanged(store, monkeypatch):
    writes = _count_writes(monkeypatch, store)
    agent = _Agent(store, "s1")
    anchor = capture_usage_anchor(7_000, 10, _history(2))
    set_usage_anchor(agent, anchor)
    assert writes == [{USAGE_ANCHOR_MODEL_CONFIG_KEY: _serialize(anchor)}]


def test_record_response_usage_defers_the_anchor_write(monkeypatch):
    from agent import turn_usage

    calls = []
    monkeypatch.setattr(turn_usage, "set_usage_anchor", lambda agent, anchor, **kw: calls.append(kw))
    monkeypatch.setattr(turn_usage, "capture_usage_anchor", lambda *a, **k: {"prompt_tokens": 1})
    monkeypatch.setattr(turn_usage, "calibrate_from_usage", lambda *a, **k: None)
    usage = SimpleNamespace(prompt_tokens=100, completion_tokens=5, total_tokens=105)
    compressor = SimpleNamespace(update_from_response=lambda u: None, threshold_tokens=0)
    agent = SimpleNamespace(
        context_compressor=compressor, session_api_calls=0, provider="openrouter", api_mode="chat_completions",
        model="m", base_url="https://openrouter.ai/api/v1", api_key="", _session_db=None, session_id=None,
        verbose_logging=False, quiet_mode=True, session_estimated_cost_usd=0.0)
    for name in ("session_prompt_tokens", "session_completion_tokens", "session_total_tokens", "session_input_tokens",
                 "session_output_tokens", "session_cache_read_tokens", "session_cache_write_tokens",
                 "session_reasoning_tokens"):
        setattr(agent, name, 0)
    turn_usage.record_response_usage(agent, SimpleNamespace(usage=usage), messages=_history(2), api_call_count=1,
                                     api_duration=0.1, compression_attempts=0, max_compression_attempts=3)
    assert calls == [{"turn_base": True, "defer": True}]
