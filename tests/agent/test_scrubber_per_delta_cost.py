"""Per-delta cost of the streaming scrubbers stays flat, and their output does not change.

The partial-tag hold-back ran on every streamed delta and tried every suffix length against every
tag (about 400 Python-level prefix checks per delta) even when the delta had no ``<`` at all. A
suffix that can be a tag prefix has to start with a tag's first character, so only those suffixes
are checked now. The reference implementations below are the old code, kept to prove the results
are the same.
"""

from __future__ import annotations

import random

import pytest

from agent.memory_context import StreamingContextScrubber
from agent.think_scrubber import THINK_CLOSE_TAGS, THINK_OPEN_TAGS, StreamingThinkScrubber


class _CountingStr(str):
    calls = 0

    def startswith(self, *args, **kwargs):  # noqa: D102
        type(self).calls += 1
        return super().startswith(*args, **kwargs)

    def lower(self):  # noqa: D102 - keep counting through the scrubbers' own lowercasing
        return type(self)(super().lower())


def _reference_think_suffix(buf: str, tags: tuple[str, ...]) -> int:
    buf_lower = buf.lower()
    max_tag_len = max(len(tag) for tag in THINK_OPEN_TAGS + THINK_CLOSE_TAGS)
    for i in range(min(len(buf_lower), max_tag_len - 1), 0, -1):
        suffix = buf_lower[-i:]
        if any(len(tag) > i and tag.startswith(suffix) for tag in tags):
            return i
    return 0


def _reference_context_suffix(buf: str, tag: str) -> int:
    tag_lower, buf_lower = tag.lower(), buf.lower()
    span = range(min(len(buf_lower), len(tag_lower) - 1), 0, -1)
    return next((i for i in span if tag_lower.startswith(buf_lower[-i:])), 0)


def test_think_suffix_skips_text_without_a_tag_start() -> None:
    _CountingStr.calls = 0
    tags = tuple(_CountingStr(t) for t in THINK_OPEN_TAGS + THINK_CLOSE_TAGS)
    assert StreamingThinkScrubber._max_partial_suffix("plain prose with no tag start at all", tags) == 0
    assert _CountingStr.calls == 0


def test_think_suffix_checks_only_tag_start_positions() -> None:
    _CountingStr.calls = 0
    tags = tuple(_CountingStr(t) for t in THINK_OPEN_TAGS + THINK_CLOSE_TAGS)
    assert StreamingThinkScrubber._max_partial_suffix("some prose then <thi", tags) == 4
    # One candidate suffix ("<thi"), each tag checked at most once.
    assert _CountingStr.calls <= len(tags)


def test_context_suffix_skips_text_without_a_tag_start() -> None:
    _CountingStr.calls = 0
    tag = _CountingStr("<memory-context>")
    assert StreamingContextScrubber._max_partial_suffix("plain prose, nothing to hold", tag) == 0
    assert _CountingStr.calls == 0


_ALPHABET = ["<", "/", ">", "\n", " ", "a", "x", "İ", "K", "ſ", "</", "<t", "<th", "<thi", "<think",
             "<think>", "</think>", "<THINK", "<mm:", "<mm:think>", "<思", "<思考>", "</思考>", "<reasoning",
             "<memory-", "<memory-context", "<memory-context>", "</memory-context>", "<MEMORY-CON"]


@pytest.mark.parametrize("seed", range(4))
def test_suffix_matches_reference_on_random_buffers(seed: int) -> None:
    rng = random.Random(seed)
    all_tags = THINK_OPEN_TAGS + THINK_CLOSE_TAGS
    for _ in range(3000):
        buf = "".join(rng.choice(_ALPHABET) for _ in range(rng.randint(0, 8)))
        for tags in (all_tags, THINK_OPEN_TAGS, THINK_CLOSE_TAGS):
            assert StreamingThinkScrubber._max_partial_suffix(buf, tags) == _reference_think_suffix(buf, tags), buf
        for tag in ("<memory-context>", "</memory-context>"):
            assert StreamingContextScrubber._max_partial_suffix(buf, tag) == _reference_context_suffix(buf, tag), buf


@pytest.mark.parametrize("seed", range(4))
def test_scrubbers_output_unchanged_on_random_streams(seed: int, monkeypatch) -> None:
    rng = random.Random(seed)
    streams = [[rng.choice(_ALPHABET) for _ in range(rng.randint(1, 30))] for _ in range(300)]

    def drive() -> list[tuple[str, str, str]]:
        results = []
        for deltas in streams:
            think, ctx = StreamingThinkScrubber(), StreamingContextScrubber()
            visible, hidden = [], []
            for delta in deltas:
                out = think.feed(delta)
                hidden.append(think.last_hidden)
                visible.append(ctx.feed(out))
            tail = think.flush()
            visible.append(ctx.feed(tail) + ctx.flush())
            results.append(("".join(visible), "".join(hidden), repr(visible)))
        return results

    fast = drive()
    monkeypatch.setattr(StreamingThinkScrubber, "_max_partial_suffix", classmethod(
        lambda cls, buf, tags: _reference_think_suffix(buf, tags)))
    monkeypatch.setattr(StreamingContextScrubber, "_max_partial_suffix", staticmethod(_reference_context_suffix))
    assert fast == drive()
