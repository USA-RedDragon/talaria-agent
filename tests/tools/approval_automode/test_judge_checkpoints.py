"""A self-hosted judge on a hybrid model resumes a chat's next review from a checkpoint past the rules.

The judge (Qwen3.6-35B-A3B, llama-server 39febd2ad) is a hybrid recurrent model: a slot cannot be cut back to the
longest common prefix with the new prompt, only to a saved context checkpoint at or before it. The server saves
them at the start of the last user message (always), at other user starts more than ``--checkpoint-min-step``
(8192 tokens) past the newest checkpoint, and 4 + n_ubatch and 4 tokens before the prompt's end
(tools/server/server-context.cpp:4502-4588).

2026-12-13, t90, live: the review was one user message, so the only checkpoint inside the user turn was 1,028
tokens before its end. The next review shares the transcript but not what follows it (the earlier calls that name
the action's paths, the action, the stage line: more than 1,028 tokens), so 66 of 95 reviews resumed at the rules
(11,155 tokens) and read the whole transcript again, although consecutive prompts shared ~90%.

Real prompt builders, the real slot choice and the real ``_complete``; only the model call is faked, and the server is
``llama_slot_sim`` (the 39febd2ad rules, checked against the t90 and t91 journals).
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

from . import llama_slot_sim as sim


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


def _replay(seen: list[tuple[int, list[dict]]]) -> list[dict]:
    """Each request on the modelled server (llama_slot_sim): where its slot resumed, and the rules' end."""
    server = sim.Server()
    out = []
    for slot, messages in seen:
        first = not server.slots[slot].tokens
        r = server.request(slot, messages)
        out.append({"resume": r.cached, "rules": r.rules, "size": r.prompt, "first": first})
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