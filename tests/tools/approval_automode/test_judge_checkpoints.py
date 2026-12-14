"""A self-hosted judge on a hybrid model resumes a chat's next review from a checkpoint past the rules.

The judge (Qwen3.6-35B-A3B, llama-server 39febd2ad) is a hybrid recurrent model: a slot cannot be cut back to the
longest common prefix with the new prompt, only to a saved context checkpoint at or before it. The server saves
them at the start of the last user message, at user starts at least ``--checkpoint-min-step`` (8192 tokens) past
the previous one, and 4 + n_ubatch and 4 tokens before the prompt's end (tools/server/server-context.cpp).

2026-12-13, t90, live: the review was one user message, so the only checkpoint inside the user turn was 1,028
tokens before its end. The next review shares the transcript but not what follows it (the earlier calls that name
the action's paths, the action, the stage line: more than 1,028 tokens), so 66 of 95 reviews resumed at the rules
(11,155 tokens) and read the whole transcript again, although consecutive prompts shared ~90%.

Real prompt builders, the real slot choice and the real ``_complete``; only the model call is faked, and the server's
checkpoint rule is modelled on characters (``estimate_tokens_rough``: 4 characters a token).
"""

from __future__ import annotations

import json
import random
import statistics
from types import SimpleNamespace

import pytest

from tools import approval_automode as A
from tools import approval_judge_slots
from tools.approval_context import reset_current_session_key, set_current_session_key

CHARS = 4  # characters per token, as estimate_tokens_rough
UBATCH = 1024  # judge-llama -ub
MIN_STEP = 8192  # llama-server --checkpoint-min-step default

WORDS = ["build", "cargo", "test", "src/main.rs", "docs/notes.md", "kubectl", "logs", "grep", "error", "fix", "git",
         "python3", "scripts/run.py", "--release", "status", "diff", "commit", "README.md", "data/out.csv"]


def _text(rng: random.Random, lo: int = 8, hi: int = 60) -> str:
    return " ".join(rng.choice(WORDS) for _ in range(rng.randint(lo, hi)))


def _session(steps: int, seed: int = 7) -> list[dict]:
    """A live-shaped chat: terminal calls naming the same paths again, a user message every 25 steps."""
    rng = random.Random(seed)
    at = 1.797e9
    msgs = [{"role": "user", "content": "Please port the renderer and run the tests; " + _text(rng), "timestamp": at}]
    for i in range(steps):
        at += 30
        if i % 25 == 24:
            msgs.append({"role": "user", "content": "keep going, also " + _text(rng), "timestamp": at})
        cid = f"call_{seed}_{i:04d}"
        msgs.append({"role": "assistant", "content": "Next I " + _text(rng)[:200], "tool_calls": [{
            "id": cid, "type": "function", "function": {"name": "terminal",
                                                         "arguments": json.dumps({"command": _text(rng) + " > o.txt"})}}]})
        msgs.append({"role": "tool", "tool_call_id": cid, "content": json.dumps({"output": _text(rng), "exit_code": 0})})
    return msgs


@pytest.fixture
def judge(monkeypatch):
    """The requests one self-hosted judge receives: (slot, messages)."""
    import agent.auxiliary_client as aux

    seen: list[tuple[int, list[dict]]] = []

    def call_llm(**kwargs):
        seen.append((kwargs["extra_body"]["id_slot"], kwargs["messages"]))
        stage = 2 if kwargs["max_tokens"] == A.stage_budget(2) else 1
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


def _review(msgs: list[dict], action: dict, chat: str = "chat-a") -> None:
    review = A.build_input("terminal", action, messages=msgs, cwd=None)
    token = set_current_session_key(chat)
    try:
        A._review_input(review)
    finally:
        reset_current_session_key(token)


def _render(messages: list[dict]) -> tuple[str, list[int]]:
    """The prompt as the server sees it (ChatML) and the offset of each user message's start."""
    text, users = "", []
    for m in messages:
        if m["role"] == "user":
            users.append(len(text))
        text += f"<|im_start|>{m['role']}\n{m['content']}<|im_end|>\n"
    return text + "<|im_start|>assistant\n", users


def _common(a: str, b: str) -> int:
    n = min(len(a), len(b))
    i = 0
    while i < n and a[i] == b[i]:
        i += 1
    return i


def _replay(seen: list[tuple[int, list[dict]]]) -> list[dict]:
    """Per request: where llama-server resumes on its slot (a checkpoint at or before the common prefix with the
    slot's previous prompt), and the checkpoints it leaves for the next one."""
    slots: dict[int, tuple[str, list[int]]] = {}
    out = []
    for slot, messages in seen:
        text, users = _render(messages)
        prev, ckpts = slots.get(slot, ("", []))
        shared = _common(prev, text)
        ckpts = [c for c in ckpts if c <= shared]
        resume = max(ckpts, default=0)
        last_user = users[-1]
        for u in users:  # user starts the server breaks at while reading past ``resume``
            if u > resume and (u == last_user or not ckpts or u > ckpts[-1] + MIN_STEP * CHARS):
                ckpts.append(u)
        for back in (4 + UBATCH, 4):
            if len(text) - back * CHARS > resume:
                ckpts.append(len(text) - back * CHARS)
        slots[slot] = (text, sorted(set(ckpts)))
        out.append({"resume": resume, "rules": users[0], "size": len(text), "first": not prev})
    return out


def test_consecutive_reviews_resume_past_the_rules_on_a_hybrid_judge(judge):
    """Each review (its action: the chat's next call, as live) resumes from a checkpoint in the transcript, except
    where the transcript's start moves (once per ``TAIL_STEP`` entries); a review reads its new entries, the earlier
    calls naming the action's paths, the action and the stage line, not the whole transcript."""
    msgs = _session(200)
    calls = [k for k in range(60, len(msgs)) if msgs[k - 1]["role"] == "tool" and msgs[k]["role"] == "assistant"]
    for k in calls:
        _review(msgs[:k], json.loads(msgs[k]["tool_calls"][0]["function"]["arguments"]))
    runs = [r for r in _replay(judge) if not r["first"]]
    assert len(runs) > 100
    at_rules = [r for r in runs if r["resume"] <= r["rules"]]
    assert len(at_rules) <= len(runs) / A.TAIL_STEP + 2, \
        f"{len(at_rules)} of {len(runs)} reviews resumed at the rules and read the whole transcript again"
    read = statistics.median((r["size"] - r["resume"]) / (r["size"] - r["rules"]) for r in runs)
    assert read <= 0.35, f"a review reads {read:.0%} of its user turn again (median)"


def test_the_judge_reads_the_same_review_text_whatever_the_message_split(judge):
    msgs = _session(120)
    _review(msgs[:-1], {"command": "cargo test --release > src/main.rs.log"})
    (_, messages), *_ = judge
    review = A.build_input("terminal", {"command": "cargo test --release > src/main.rs.log"}, messages=msgs[:-1],
                           cwd=None)
    assert messages[0]["role"] == "system" and all(m["role"] == "user" for m in messages[1:])
    assert "".join(m["content"] for m in messages[1:]) == A.staged(A.user_prompt(review), 1)


def test_a_hosted_judge_gets_the_review_as_one_user_message(monkeypatch):
    import agent.auxiliary_client as aux

    seen = []
    monkeypatch.setattr(aux, "call_llm", lambda **kw: seen.append(kw["messages"]) or SimpleNamespace(
        choices=[SimpleNamespace(message=SimpleNamespace(content="<block>no</block>"))], usage=None))
    monkeypatch.setattr(A, "_served_window", lambda route: None)
    monkeypatch.setattr(A, "_stage_route", lambda stage: {"provider": "anthropic", "model": "claude"})
    monkeypatch.setattr(A.approval_judge_route, "note_used", lambda route: None)
    A.set_complete_override(None)
    msgs = _session(120)
    user = A.staged(A.user_prompt(A.build_input("terminal", {"command": "ls > a.txt"}, messages=msgs, cwd=None)), 1)
    A._complete(1, "rules", user, A.stage_budget(1))
    assert [m["role"] for m in seen[0]] == ["system", "user"] and seen[0][1]["content"] == user
