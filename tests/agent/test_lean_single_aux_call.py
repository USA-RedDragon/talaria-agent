"""Lean compaction's auxiliary LLM requests per attempt.

Contract (#96603 — an unbounded per-chunk digest loop made up to 28 extra aux
calls and pushed compactions to 7-11 minutes on slow aux routes; even sampling
then hid most of a large region from the summarizer):

(a) a region within the summary input budget gets exactly one ``call_llm``;
(b) the final response's detailed-session-log section lands in the summary;
(c) an oversized region is digested in a bounded number of budget-sized chunks
    plus one final call, with no record elided;
(d) the LLM-free anchor index and the session_search recovery footer are
    still appended.
"""

from unittest.mock import patch, MagicMock

import pytest

from agent.context_compressor import (
    ContextCompressor,
    _LEAN_ANCHOR_HEADING,
    _LEAN_RECOVERY_HEADING,
    _LEAN_SESSION_LOG_HEADING,
)


def _mk_compressor(**overrides):
    kwargs = dict(
        model="test/model",
        threshold_percent=0.85,
        protect_first_n=2,
        protect_last_n=2,
        quiet_mode=True,
        tail_mode="lean",
    )
    kwargs.update(overrides)
    with patch(
        "agent.context_compressor.get_model_context_length", return_value=100_000
    ):
        c = ContextCompressor(**kwargs)
        _ = c.context_length
    c._session_id = "sess-lean-1call"
    return c


def _llm_response(text):
    resp = MagicMock()
    resp.choices = [MagicMock()]
    resp.choices[0].message = MagicMock()
    resp.choices[0].message.content = text
    return resp


def _big_region(n_rounds=60, tool_chars=6_000):
    """Synthetic compacted region: user + assistant/tool rounds, ~360K chars."""
    turns = [
        {"role": "user", "content": "Please fix PR #12345 in agent/foo.py"},
    ]
    for i in range(n_rounds):
        turns.append({
            "role": "assistant",
            "content": f"Working on step {i}: editing agent/foo.py line {i}",
        })
        turns.append({
            "role": "tool",
            "tool_call_id": f"tc{i}",
            "tool_name": "terminal",
            "content": f"round {i} output: " + ("x" * tool_chars),
        })
    return turns


SUMMARY_BODY = (
    "## Historical Task Snapshot\nUser asked: 'Please fix PR #12345 in agent/foo.py'\n\n"
    "## Goal\nFix the bug.\n\n"
    "## Completed Actions\n1. EDIT agent/foo.py — done [tool: patch]\n\n"
    f"{_LEAN_SESSION_LOG_HEADING}\n- Edited agent/foo.py; PR #12345; ran pytest.\n"
)


class TestLeanSingleAuxiliaryCall:
    def test_exactly_one_call_llm_when_region_fits_budget(self):
        c = _mk_compressor()
        turns = _big_region(n_rounds=20)
        with patch(
            "agent.context_compressor.call_llm",
            return_value=_llm_response(SUMMARY_BODY),
        ) as main_call, patch(
            "agent.auxiliary_client.call_llm",
            return_value=_llm_response(SUMMARY_BODY),
        ) as aux_call:
            summary = c._generate_summary(turns)
        assert summary is not None
        assert main_call.call_count + aux_call.call_count == 1

    def test_session_log_heading_lands_in_summary(self):
        c = _mk_compressor()
        turns = _big_region(n_rounds=5)
        with patch(
            "agent.context_compressor.call_llm",
            return_value=_llm_response(SUMMARY_BODY),
        ):
            summary = c._generate_summary(turns)
        assert _LEAN_SESSION_LOG_HEADING in summary


    def test_anchor_index_and_recovery_footer_present(self):
        c = _mk_compressor()
        turns = _big_region(n_rounds=5)
        with patch(
            "agent.context_compressor.call_llm",
            return_value=_llm_response(SUMMARY_BODY),
        ):
            summary = c._generate_summary(turns)
        assert _LEAN_ANCHOR_HEADING in summary
        assert _LEAN_RECOVERY_HEADING in summary
        assert "session_search" in summary

    def test_oversized_region_digested_in_bounded_chunks(self):
        c = _mk_compressor()
        turns = _big_region(n_rounds=120, tool_chars=6_000)  # ~720K chars raw
        with patch(
            "agent.context_compressor.call_llm",
            return_value=_llm_response(SUMMARY_BODY),
        ) as mock_call:
            c._generate_summary(turns)
        prompts = [call.kwargs["messages"][0]["content"] for call in mock_call.call_args_list]
        total = sum(len(t["content"]) for t in turns)
        assert 2 < len(prompts) <= -(-total // c._SUMMARY_INPUT_MAX_CHARS) + 2
        for prompt in prompts:
            assert len(prompt) <= c._SUMMARY_INPUT_MAX_CHARS + 20_000
            assert "chars elided" not in prompt
        for i in range(120):
            assert sum(f"round {i} output: " in p for p in prompts) == 1


class TestSampledSummaryInput:
    def test_small_input_passes_through(self):
        records = ["[USER]: abc" * 100] * 3
        assert ContextCompressor._sample_summary_records(records)[0] == "\n\n".join(records)

    def test_sampling_is_bounded_ordered_and_marked(self):
        # Distinct decade markers let us verify oldest-to-newest order and
        # uniform coverage across the whole region.
        records = [f"<seg{i:02d}>" + ("x" * 50_000) for i in range(10)]
        out, _coverage = ContextCompressor._sample_summary_records(records)
        assert len(out) <= ContextCompressor._SUMMARY_INPUT_MAX_CHARS
        assert "chars elided" in out
        seen = [i for i in range(10) if f"<seg{i:02d}>" in out]
        # Coverage reaches past the head AND includes the newest end.
        assert seen == sorted(seen)
        assert any(i >= 5 for i in seen)
        # The newest record anchors the last slice, so its token must be present outright.
        assert "<seg09>" in out

    def test_legacy_mode_covers_every_record_too(self):
        c = _mk_compressor(tail_mode="legacy")
        turns = _big_region(n_rounds=120, tool_chars=6_000)
        with patch(
            "agent.context_compressor.call_llm",
            return_value=_llm_response("## Historical Task Snapshot\nNone."),
        ) as mock_call:
            c._generate_summary(turns)
        prompts = [call.kwargs["messages"][0]["content"] for call in mock_call.call_args_list]
        assert len(prompts) > 2
        assert not any("summary input truncated" in p for p in prompts)
        for i in range(120):
            assert sum(f"round {i} output: " in p for p in prompts) == 1


def test_anchor_index_skips_absent_categories(monkeypatch):
    import random
    import time
    from statistics import median

    from agent import context_compressor as cc

    candidates = [
        "fix/a.b", "feat/abc", "docs/abc", "refactor/abc", "chore/abc", "salvage/abc", "ent/abc",
        "XError", "Exception", "ENOSPC", "EACCES", "SIGKILL", "Traceback", "src/app.py", "abc123456",
        "#1234", "@reviewer", "https://example.test/path",
    ]
    rng = random.Random(399)
    for item in candidates:
        rows = [{"role": "tool", "content": item + " " + item}]
        assert item in cc._build_anchor_index(rows)
    for _ in range(128):
        rows = [
            {"role": "tool", "content": " ".join(rng.choices(candidates, k=5))}
            for _ in range(rng.randrange(1, 30))
        ]
        with monkeypatch.context() as mp:
            mp.setitem(vars(cc), "_ANCHOR_HINTS", {})
            expected = cc._build_anchor_index(rows)
        assert cc._build_anchor_index(rows) == expected

    rows = [{"role": "tool", "content": "test_cases/module.py::test_param PASSED 🟢\n" * 13000}]
    costs = {True: [], False: []}
    for fast in [True, False, False, True] * 2:
        with monkeypatch.context() as mp:
            if not fast:
                mp.setitem(vars(cc), "_ANCHOR_HINTS", {})
            start = time.thread_time_ns()
            result = cc._build_anchor_index(rows)
            costs[fast].append(time.thread_time_ns() - start)
            assert "test_cases/module.py(x13000)" in result
    assert median(costs[True]) < 0.90 * median(costs[False]), costs


if __name__ == "__main__":
    pytest.main([__file__, "-q"])
