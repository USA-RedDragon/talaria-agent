"""The compaction stall of 2026-12-01 (talaria-platform, 02:38-02:42Z).

Two turns that used server-side web search reported usage summed over the model's two internal sampling
passes (1,443,372 and 1,465,785 prompt tokens for a ~720K context), so the meter read 1M/1M and
compaction fired at 72% of the window. The preflight and pre-API compressors then found the hygiene
worker's lock and sat out, yet each told the hub "compacted", which drew two false summary cards. The
one real summary took 124 s: five chunk digests four at a time (two rounds) on Opus, then the merge.
"""

import os
import threading
from types import SimpleNamespace
from unittest.mock import patch

import pytest

from agent.context_compressor import ContextCompressor
from tests.fixtures.legacy_seed import create_session, owner_store

ITERATIONS = [
    {"input_tokens": 4, "output_tokens": 120, "cache_read_input_tokens": 716_780,
     "cache_creation_input_tokens": 11_473, "type": "message"},
    {"input_tokens": 2, "output_tokens": 890, "cache_read_input_tokens": 728_253,
     "cache_creation_input_tokens": 9_273, "type": "message"},
]
LAST_ITERATION_PROMPT = 2 + 728_253 + 9_273


def _agent(tmp_path, monkeypatch):
    monkeypatch.setenv("HERMES_HOME", str(tmp_path))
    from run_agent import AIAgent
    with patch("agent.context_compressor.get_model_context_length", return_value=1_000_000):
        agent = AIAgent(api_key="k", base_url="https://inference-api.nousresearch.com/v1", provider="nous",
                        api_mode="chat_completions", model="anthropic/claude-opus-5.5", session_id="t",
                        platform="cli", quiet_mode=True, skip_context_files=True, skip_memory=True,
                        save_trajectories=False, enabled_toolsets=["file"])
    return agent


def _record(agent, usage):
    from agent import turn_usage
    turn_usage.record_response_usage(
        agent, SimpleNamespace(usage=usage, id="claude-native", model="claude-opus-5-5"),
        messages=[{"role": "user", "content": "hi"}], api_call_count=1, api_duration=17.7,
        compression_attempts=0, max_compression_attempts=3,
    )


def _summed_usage():
    prompt = sum(i["input_tokens"] + i["cache_read_input_tokens"] + i["cache_creation_input_tokens"]
                 for i in ITERATIONS)
    return prompt, SimpleNamespace(prompt_tokens=prompt, completion_tokens=1010, total_tokens=prompt + 1010,
                                   prompt_tokens_details=SimpleNamespace(cached_tokens=1_445_033),
                                   completion_tokens_details=None)


def test_server_tool_iterations_count_once_for_the_context(tmp_path, monkeypatch):
    agent = _agent(tmp_path, monkeypatch)
    billed, usage = _summed_usage()
    usage.native_usage = {"input_tokens": 6, "cache_read_input_tokens": 1_445_033,
                          "cache_creation_input_tokens": 20_746, "output_tokens": 1010,
                          "server_tool_use": {"web_search_requests": 1}, "iterations": ITERATIONS}
    try:
        _record(agent, usage)
        compressor = agent.context_compressor
        assert compressor.last_prompt_tokens == LAST_ITERATION_PROMPT
        compressor.threshold_tokens = 800_000
        assert not compressor.should_compress()
        assert agent._last_prompt_size_tokens == LAST_ITERATION_PROMPT
        assert agent.session_prompt_tokens == billed
    finally:
        agent.close()


def test_anthropic_usage_iterations_objects(tmp_path, monkeypatch):
    agent = _agent(tmp_path, monkeypatch)
    _billed, usage = _summed_usage()
    usage.iterations = [SimpleNamespace(**i) for i in ITERATIONS]
    try:
        _record(agent, usage)
        assert agent.context_compressor.last_prompt_tokens == LAST_ITERATION_PROMPT
    finally:
        agent.close()


def test_single_iteration_usage_is_unchanged(tmp_path, monkeypatch):
    agent = _agent(tmp_path, monkeypatch)
    usage = SimpleNamespace(prompt_tokens=738_579, completion_tokens=555, total_tokens=739_134,
                            prompt_tokens_details=SimpleNamespace(cached_tokens=728_253),
                            completion_tokens_details=None,
                            native_usage={"iterations": [ITERATIONS[1]]})
    try:
        _record(agent, usage)
        assert agent.context_compressor.last_prompt_tokens == 738_579
    finally:
        agent.close()


def test_lock_contended_compaction_tells_viewers_nothing_was_summarized(tmp_path):
    from agent.conversation_compression import COMPACTION_DONE_STATUS

    db = owner_store(tmp_path)
    create_session(db, "S", source="cli")
    assert db.coordination.try_acquire_compression_lock(session_id="S", holder="hygiene-worker", ttl_seconds=60)
    with patch.dict(os.environ, {"OPENROUTER_API_KEY": "test-key"}):
        from run_agent import AIAgent

        agent = AIAgent(api_key="test-key", base_url="https://openrouter.ai/api/v1", model="test/model",
                        quiet_mode=True, persistence=db, session_id="S", skip_context_files=True,
                        skip_memory=True)
    events: list[tuple[str, str]] = []
    agent.status_callback = lambda kind, text: events.append((kind, text))
    try:
        for _turn in range(2):
            agent._compress_context([{"role": "user", "content": f"m{i}"} for i in range(20)], "sys", force=True)
            assert agent._compression_skipped_due_to_lock
    finally:
        agent.close()
    kinds = [kind for kind, _text in events]
    assert "compacted" not in kinds
    assert all(text != COMPACTION_DONE_STATUS for _kind, text in events)
    assert kinds.count("compaction_skipped") == 2


def test_skipped_status_stays_out_of_messaging_chats():
    from agent.conversation_compression import COMPACTION_SKIPPED_STATUS
    from gateway.config import Platform
    from gateway.run import _prepare_gateway_status_message

    assert _prepare_gateway_status_message(Platform.TELEGRAM, "compaction_skipped", COMPACTION_SKIPPED_STATUS) is None


def _relift_region(n: int) -> list[dict]:
    body = "lorem ipsum " * 52
    roles = ("user", "assistant", "tool")
    return [{"role": roles[i % 3], "content": f"rec-{i:04d}- step {i} {body}",
             **({"tool_call_id": f"tc{i}"} if i % 3 == 2 else {})} for i in range(n)]


def _response(text: str):
    return SimpleNamespace(choices=[SimpleNamespace(message=SimpleNamespace(content=text, tool_calls=None),
                                                    finish_reason="stop")])


def _compressor(**overrides):
    kwargs = dict(model="claude-opus-5-5[1m]", provider="claude-pool", threshold_percent=0.80,
                  protect_first_n=2, protect_last_n=20, quiet_mode=True, tail_mode="lean")
    kwargs.update(overrides)
    with patch("agent.context_compressor.get_model_context_length", return_value=1_000_000):
        c = ContextCompressor(**kwargs)
        _ = c.context_length
    c._session_id = "sess-stall"
    return c


def test_every_chunk_digest_runs_in_one_round():
    c = _compressor()
    turns = _relift_region(1100)
    in_flight = {"now": 0, "peak": 0}
    digest_targets: list[int] = []
    lock = threading.Lock()
    gate = threading.Barrier(5, timeout=5)

    def fake(**kwargs):
        prompt = kwargs["messages"][0]["content"]
        is_digest = "This is part " in prompt
        with lock:
            in_flight["now"] += 1
            in_flight["peak"] = max(in_flight["peak"], in_flight["now"])
        try:
            if is_digest:
                digest_targets.append(int(prompt.split("Stay under about ", 1)[1].split(" ", 1)[0].replace(",", "")))
                gate.wait()
            return _response("## Goal\nShip it.\n")
        finally:
            with lock:
                in_flight["now"] -= 1

    c._begin_compression_telemetry(current_tokens=1_000_000)
    with patch("agent.context_compressor.call_llm", side_effect=fake):
        assert c._generate_summary(turns) is not None
    assert len(digest_targets) == 5
    assert in_flight["peak"] == 5
    assert max(digest_targets) <= ContextCompressor._SUMMARY_DIGEST_MAX_CHARS


@pytest.mark.parametrize(("cfg", "final_model", "digest_model"), [
    ({}, "claude-opus-5-5[1m]", "claude-opus-5-5[1m]"),
    ({"main_model": "claude-sonnet-5-5"}, "claude-sonnet-5-5", "claude-sonnet-5-5"),
    ({"main_model": "claude-sonnet-5-5", "digest_model": "claude-haiku-5-5"}, "claude-sonnet-5-5",
     "claude-haiku-5-5"),
])
def test_main_route_summaries_can_use_a_faster_model_of_the_same_provider(monkeypatch, cfg, final_model,
                                                                          digest_model):
    monkeypatch.setattr("agent.auxiliary_task_config._get_auxiliary_task_config",
                        lambda task: {"main_model_providers": ["claude-pool"], **cfg})
    c = _compressor()
    turns = _relift_region(1100)
    calls: list[tuple[bool, dict]] = []
    lock = threading.Lock()

    def fake(**kwargs):
        with lock:
            calls.append(("This is part " in kwargs["messages"][0]["content"], kwargs))
        return _response("## Goal\nShip it.\n")

    with patch("agent.context_compressor.call_llm", side_effect=fake):
        assert c._generate_summary(turns) is not None
    digests = [kw for is_digest, kw in calls if is_digest]
    finals = [kw for is_digest, kw in calls if not is_digest]
    assert digests and finals
    assert {kw["model"] for kw in digests} == {digest_model}
    assert {kw["model"] for kw in finals} == {final_model}
    assert {kw["provider"] for _d, kw in calls} == {"claude-pool"}


def test_one_compaction_lands_well_under_the_threshold():
    """Jacob's settings on a 1M window: one compaction of a ~1M-token chat ends inside 30-40% of the window
    at most, so it is not followed by another."""
    c = _compressor()
    c.summary_style = "compact"
    big = "x" * 12_000
    messages = [{"role": "system", "content": "system prompt " * 2_000}]
    for i in range(330):
        messages.append({"role": "user", "content": f"step {i}: {big}"})
        messages.append({"role": "assistant", "content": None, "tool_calls": [
            {"id": f"c{i}", "type": "function", "function": {"name": "terminal", "arguments": "{}"}}]})
        messages.append({"role": "tool", "tool_call_id": f"c{i}", "content": big * 2})
        messages.append({"role": "assistant", "content": f"done {i} " + big})

    from agent.model_metadata import estimate_messages_tokens_rough
    before = estimate_messages_tokens_rough(messages)
    assert before >= c.threshold_tokens

    with patch("agent.context_compressor.call_llm", side_effect=lambda **_kw: _response("## Goal\nShip it.\n")):
        compressed = c.compress(messages, current_tokens=before)
    after = estimate_messages_tokens_rough(compressed)
    assert after <= 0.40 * c.context_length
    assert after < c.threshold_tokens
    assert not c.should_compress(after)
