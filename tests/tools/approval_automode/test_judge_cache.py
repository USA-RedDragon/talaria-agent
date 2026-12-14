"""A self-hosted judge reuses its cached prompt across a chat's consecutive reviews, whichever stage ran.

llama-server reuses a slot's cached prompt only up to the first token that differs. 2026-12-13, live: ~9K of every
review's ~20K prompt tokens were read again (24 of 106 reviews reused the transcript), because (1) the stage line
closed the system prompt, so stage 1 and stage 2 of a chat diverged before the transcript and a stage-2 review and
the next stage-1 review each read everything, and (2) every subagent of a chat shared the chat's slot key, so their
different transcripts evicted each other on one slot while the other slots idled. Real prompt builders and the real
slot choice; only the model call (``call_llm``) is faked.
"""

from __future__ import annotations

import json
import random
from types import SimpleNamespace

import pytest

from tools import approval_automode as A
from tools import approval_judge_slots
from tools.approval_context import reset_current_session_key, set_current_session_key

WORDS = ["build", "cargo", "test", "src/main.rs", "docs/notes.md", "kubectl", "logs", "grep", "error", "fix", "git",
         "python3", "scripts/run.py", "--release", "status", "diff", "commit", "README.md", "data/out.csv"]


def _text(rng: random.Random, lo: int = 8, hi: int = 60) -> str:
    return " ".join(rng.choice(WORDS) for _ in range(rng.randint(lo, hi)))


def _session(steps: int, seed: int = 7) -> list[dict]:
    """A chat shaped like a live one: terminal calls, a new user message every 25 steps, a yes now and then."""
    rng = random.Random(seed)
    at = 1.797e9
    msgs = [{"role": "user", "content": "Please port the renderer and run the tests; " + _text(rng), "timestamp": at}]
    for i in range(steps):
        at += 30
        if i % 25 == 24:
            msgs.append({"role": "user", "content": "keep going, also " + _text(rng), "timestamp": at})
        prose = "I propose to push the branch." if i % 12 == 11 else "Next I " + _text(rng)[:200]
        cid = f"call_{seed}_{i:04d}"
        msgs.append({"role": "assistant", "content": prose, "tool_calls": [{
            "id": cid, "type": "function", "function": {"name": "terminal",
                                                         "arguments": json.dumps({"command": _text(rng) + " > o.txt"})}}]})
        msgs.append({"role": "tool", "tool_call_id": cid, "content": json.dumps({"output": _text(rng), "exit_code": 0})})
        if i % 12 == 11:
            msgs.append({"role": "user", "content": "yes, go ahead", "timestamp": at + 5})
    return msgs


@pytest.fixture
def judge(monkeypatch):
    """The prompts one self-hosted judge receives: ``seen`` is a list of (slot, stage, system, user)."""
    import agent.auxiliary_client as aux

    seen: list[tuple[int, int, str, str]] = []

    def call_llm(**kwargs):
        system, *users = (m["content"] for m in kwargs["messages"])
        user = "".join(users)
        stage = 2 if kwargs["max_tokens"] == A.stage_budget(2) else 1
        seen.append((kwargs["extra_body"]["id_slot"], stage, system, user))
        reply = "<block>yes</block>" if stage == 1 else "<thinking>ok</thinking><block>no</block>"
        return SimpleNamespace(choices=[SimpleNamespace(message=SimpleNamespace(content=reply))], usage=None)

    monkeypatch.setattr(aux, "call_llm", call_llm)
    monkeypatch.setattr(A, "_config", lambda: {"judge_slots": 8})
    monkeypatch.setattr(A, "_served_window", lambda route: ("m", 786432))
    monkeypatch.setattr(A, "_stage_route", lambda stage: {"provider": "custom", "model": "m", "base_url": "http://j/v1"})
    monkeypatch.setattr(A, "_check_not_truncated", lambda *a, **k: None)
    monkeypatch.setattr(A.approval_judge_route, "note_used", lambda route: None)
    A.set_complete_override(None)
    approval_judge_slots.reset()
    yield seen
    approval_judge_slots.reset()


def _review(msgs, *, chat="chat-a", goal=None, root=None):
    review = A.build_input("terminal", {"command": "git push origin main"}, messages=msgs, root_messages=root,
                           delegated_goal=goal, cwd=None)
    token = set_current_session_key(chat)
    try:
        return A._review_input(review)
    finally:
        reset_current_session_key(token)


def _common(a: str, b: str) -> int:
    n = min(len(a), len(b))
    i = 0
    while i < n and a[i] == b[i]:
        i += 1
    return i


def test_both_stages_of_one_review_differ_only_in_their_closing_instruction(judge):
    _review(_session(40))
    (_, s1, *first), (_, s2, *second) = judge
    first, second = "".join(first), "".join(second)
    assert (s1, s2) == (1, 2)
    base = len(first) - len(A.STAGE1_SUFFIX)
    assert _common(first, second) >= base, "stage 2 diverges from stage 1 before the end of the prompt"


def test_the_system_prompt_is_the_same_for_both_stages(judge):
    _review(_session(40))
    assert len({system for _, _, system, _ in judge}) == 1


def test_consecutive_reviews_of_a_chat_reuse_the_transcript_for_either_stage(judge):
    """Each call reuses the system prompt and at least half of the previous call's user part on the same slot,
    whether the previous call was stage 1 or stage 2. Only the review where the transcript's start moves (once per
    ``TAIL_STEP`` entries) reads it again."""
    msgs = _session(260)
    for k in [k for k in range(60, len(msgs)) if msgs[k - 1]["role"] == "tool"]:
        _review(msgs[:k])
    last: dict[int, tuple[str, str]] = {}
    shares = []
    for slot, _stage, system, user in judge:
        if slot in last:
            shares.append((_common(last[slot][0] + last[slot][1], system + user) - len(system)) / len(user))
        last[slot] = (system, user)
    assert len({slot for slot, *_ in judge}) == 1, "one chat, one slot"
    assert len(shares) > 100
    low = [s for s in shares if s < 0.5]
    assert len(low) <= len(shares) / A.TAIL_STEP, f"{len(low)} of {len(shares)} calls re-read over half their transcript"


def test_subagents_of_one_chat_keep_a_slot_each(judge):
    """Subagents share their chat's session key but not its transcript: alternating reviews must not evict."""
    root = _session(30, seed=1)
    kids = {name: _session(40, seed=n) for n, name in ((2, "lane-a"), (3, "lane-b"), (4, "lane-c"))}
    for k in range(10, 40, 2):
        for name, msgs in kids.items():
            _review(msgs[:3 * k], goal=f"{name}: do the {name} task", root=root)
    slots_of: dict[str, set[int]] = {}
    for (slot, _stage, _system, user) in judge:
        name = next(n for n in kids if f"{n}: do the {n} task" in user)
        slots_of.setdefault(name, set()).add(slot)
    assert all(len(s) == 1 for s in slots_of.values()), slots_of
    assert len({next(iter(s)) for s in slots_of.values()}) == 3, "the lanes share a slot"
