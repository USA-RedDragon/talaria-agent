"""Every record of the compacted middle reaches a summarizer call; none is elided.

A long chat's middle region (~1,600 records, ~1M chars) used to be even-sampled into one
160K-char request, so the summarizer saw ~15% of it and records 999-1253 never reached any
call. The region is now digested in ordered chunks sized to the summary input budget and the
digests are merged by the final summary call.
"""

import math
import re
from unittest.mock import MagicMock, patch

import pytest

from agent.context_compressor import (
    ContextCompressor,
    _LEAN_USER_MESSAGES_HEADING,
    pin_summary_route,
)

NEEDLE = "RELIFT-NEEDLE-7Q4Z"
NEEDLE_INDEXES = (1000, 1137, 1250)
RECORD_ID_RE = re.compile(r"rec-(\d{4})-")
PART_RE = re.compile(r"This is part (\d+) of \d+")


def _record_text(i: int) -> str:
    extra = f" {NEEDLE} decided to stop delegating lane {i}" if i in NEEDLE_INDEXES else ""
    return f"rec-{i:04d}- step {i}{extra} " + ("lorem ipsum " * 52)


def _relift_region(n: int = 1618) -> list[dict]:
    turns: list[dict] = []
    for i in range(n):
        kind = i % 3
        if kind == 0:
            turns.append({"role": "user", "content": "please " + _record_text(i)})
        elif kind == 1:
            turns.append({"role": "assistant", "content": _record_text(i)})
        else:
            turns.append({"role": "tool", "tool_call_id": f"tc{i}", "content": _record_text(i)})
    return turns


def _response(text: str):
    resp = MagicMock()
    resp.choices = [MagicMock()]
    resp.choices[0].message = MagicMock()
    resp.choices[0].message.content = text
    resp.choices[0].finish_reason = "stop"
    return resp


SUMMARY_BODY = "## Historical Task Snapshot\nUser asked: 'please continue'\n\n## Goal\nShip it.\n"


class _Recorder:
    def __init__(self):
        self.prompts: list[str] = []
        self.kwargs: list[dict] = []

    def __call__(self, **kwargs):
        prompt = "\n".join(str(m.get("content")) for m in kwargs["messages"])
        self.prompts.append(prompt)
        self.kwargs.append(kwargs)
        ids = sorted({int(m) for m in RECORD_ID_RE.findall(prompt)})
        echoed = f" {NEEDLE}" if NEEDLE in prompt else ""
        span = f"rec {ids[0]}-{ids[-1]}" if ids else "digests"
        return _response(f"{SUMMARY_BODY}\nDigest of {span}.{echoed}")


def _compressor(**overrides):
    kwargs = dict(model="test/model", threshold_percent=0.85, protect_first_n=2, protect_last_n=2,
                  quiet_mode=True, tail_mode="lean")
    kwargs.update(overrides)
    with patch("agent.context_compressor.get_model_context_length", return_value=1_000_000):
        c = ContextCompressor(**kwargs)
        _ = c.context_length
    c._session_id = "sess-full-coverage"
    return c


def _run(c, turns):
    telemetry = c._begin_compression_telemetry(current_tokens=1_000_000)
    rec = _Recorder()
    with patch("agent.context_compressor.call_llm", side_effect=rec):
        summary = c._generate_summary(turns)
    return summary, rec, telemetry


@pytest.fixture(scope="module")
def relift_turns():
    turns = _relift_region()
    total = sum(len(t["content"]) for t in turns)
    assert 900_000 < total < 1_300_000
    return turns


@pytest.mark.parametrize("style", ["legacy", "structured"])
def test_every_record_reaches_a_summarizer_call(relift_turns, style):
    c = _compressor()
    c.summary_style = style
    summary, rec, telemetry = _run(c, relift_turns)
    assert summary is not None

    seen = set()
    for prompt in rec.prompts:
        seen.update(int(m) for m in RECORD_ID_RE.findall(prompt))
    assert seen == set(range(len(relift_turns)))
    assert any(NEEDLE in p for p in rec.prompts if PART_RE.search(p))
    assert NEEDLE in rec.prompts[-1]
    assert NEEDLE in summary
    for prompt in rec.prompts:
        assert "chars elided" not in prompt
        assert "summary input truncated" not in prompt

    cap = c._SUMMARY_INPUT_MAX_CHARS
    chunk_prompts = [p for p in rec.prompts if PART_RE.search(p)]
    assert not any(PART_RE.search(p) for p in rec.prompts[len(chunk_prompts):])
    assert 2 <= len(chunk_prompts) <= math.ceil(sum(len(t["content"]) for t in relift_turns) / cap) + 2
    for prompt in rec.prompts:
        assert len(prompt) <= cap + 30_000
    parts = sorted(
        (int(PART_RE.search(p).group(1)), sorted({int(m) for m in RECORD_ID_RE.findall(p)})) for p in chunk_prompts
    )
    assert [n for n, _ids in parts] == list(range(1, len(parts) + 1))
    flat = [i for _n, ids in parts for i in ids]
    assert flat == list(range(len(relift_turns)))
    final = rec.prompts[-1]
    starts = [int(m.replace(",", "")) for m in re.findall(r"\[DIGEST of records ([\d,]+)-", final)]
    assert starts == sorted(starts) and len(starts) == len(parts)

    assert telemetry["summary_input_record_count"] == len(relift_turns)
    assert telemetry["summary_input_sampled_record_count"] == len(relift_turns)
    assert telemetry["summary_input_elided_record_count"] == 0
    assert telemetry["summary_input_sampled_chars"] == telemetry["summary_input_chars"]
    assert telemetry["summary_input_omitted_chars"] == 0
    assert telemetry["chunking"] is True
    assert telemetry["chunk_count"] == len(chunk_prompts)


def test_structured_sections_still_attached(relift_turns):
    c = _compressor()
    summary, _rec, _t = _run(c, relift_turns)
    assert _LEAN_USER_MESSAGES_HEADING in summary
    assert "please rec-1617-" in summary


def test_small_region_is_one_call_with_full_coverage():
    c = _compressor()
    turns = _relift_region(30)
    _summary, rec, telemetry = _run(c, turns)
    assert len(rec.prompts) == 1
    assert telemetry["summary_input_elided_record_count"] == 0
    assert telemetry["summary_input_sampled_chars"] == telemetry["summary_input_chars"]
    assert telemetry["chunking"] is False


def test_digests_fold_in_rounds_when_they_exceed_the_budget():
    class Small(ContextCompressor):
        _SUMMARY_INPUT_MAX_CHARS = 20_000

    with patch("agent.context_compressor.get_model_context_length", return_value=1_000_000):
        c = Small(model="test/model", quiet_mode=True, tail_mode="lean")
    turns = _relift_region(300)
    turns[151]["content"] += f" {NEEDLE}"
    big_digest = "D" * 6_000
    prompts: list[str] = []

    def fake(**kwargs):
        prompt = "\n".join(str(m.get("content")) for m in kwargs["messages"])
        prompts.append(prompt)
        return _response(f"{SUMMARY_BODY}{big_digest} {NEEDLE if NEEDLE in prompt else ''}")

    with patch("agent.context_compressor.call_llm", side_effect=fake):
        summary = c._generate_summary(turns)
    assert summary is not None
    seen = {int(m) for p in prompts for m in RECORD_ID_RE.findall(p)}
    assert seen == set(range(300))
    for prompt in prompts:
        assert len(prompt) <= Small._SUMMARY_INPUT_MAX_CHARS + 30_000
    assert NEEDLE in prompts[-1]
    fold_prompts = [p for p in prompts[:-1] if "DIGEST of records" in p]
    assert fold_prompts
    assert all(not RECORD_ID_RE.search(p) for p in fold_prompts)
    assert "[DIGEST of records 1-" in prompts[-1] and "-300 of 300]" in prompts[-1]
    assert len(prompts) < 60


def test_pinned_route_reaches_every_chunk_call_and_the_final_call(relift_turns):
    c = _compressor()
    rec = _Recorder()
    route = {"provider": "custom", "model": "pinned-model", "base_url": "http://pinned.invalid/v1"}
    with pin_summary_route(route), patch("agent.context_compressor.call_llm", side_effect=rec):
        assert c._generate_summary(relift_turns) is not None
    assert len(rec.kwargs) > 2
    assert all(kw.get("model") == "pinned-model" for kw in rec.kwargs)


def test_failed_chunk_call_fails_the_attempt_without_partial_summary(relift_turns):
    c = _compressor()
    calls = {"n": 0}

    def flaky(**kwargs):
        calls["n"] += 1
        if calls["n"] == 2:
            raise ConnectionError("connection reset by peer")
        return _response(SUMMARY_BODY)

    with patch("agent.context_compressor.call_llm", side_effect=flaky):
        assert c._generate_summary(relift_turns) is None


def test_chunk_calls_run_concurrently_with_the_callers_aux_hooks_and_protection(relift_turns):
    import threading

    from agent import auxiliary_client as aux

    c = _compressor()
    ticks: list[str] = []
    seen: list[tuple[str, bool, object]] = []
    in_flight = {"now": 0, "peak": 0}
    lock = threading.Lock()
    barrier = threading.Barrier(2, timeout=1)
    deadline = 10**9

    def fake(**kwargs):
        with lock:
            in_flight["now"] += 1
            in_flight["peak"] = max(in_flight["peak"], in_flight["now"])
        try:
            if threading.current_thread() is not threading.main_thread():
                try:
                    barrier.wait()
                except threading.BrokenBarrierError:
                    pass
            aux._notify_aux_progress()
            seen.append((threading.current_thread().name, aux._aux_interrupt_protected(),
                         aux._current_aux_stream_deadline()))
            return _response(SUMMARY_BODY)
        finally:
            with lock:
                in_flight["now"] -= 1

    c._begin_compression_telemetry(current_tokens=1_000_000)
    with aux.aux_progress_hook(lambda: ticks.append(threading.current_thread().name)), \
            aux.aux_stream_deadline(deadline), patch("agent.context_compressor.call_llm", side_effect=fake):
        assert c._generate_summary(relift_turns) is not None
    assert in_flight["peak"] >= 2
    assert len(ticks) == len(seen)
    workers = [s for s in seen if s[0].startswith("compaction-digest")]
    assert workers and all(protected and dl == deadline for _name, protected, dl in workers)
