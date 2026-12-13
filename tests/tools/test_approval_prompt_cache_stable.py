"""A long chat's consecutive reviews share most of their prompt, so a self-hosted judge's slot cache is reused.

llama-server reuses a slot's cached prompt only up to the first token that differs. Reviews of a chat past the
transcript budget used to differ from the start of the transcript on every call (1-7% shared, so ~10k prompt tokens
were evaluated again per review and concurrent reviews queued past the 15 s limit, 2026-12-13).
"""

from __future__ import annotations

import json
import random
import itertools
import statistics

from tools import approval_automode as am

WORDS = ["build", "cargo", "test", "src/main.rs", "docs/notes.md", "kubectl", "logs", "grep", "error", "fix",
         "python3", "scripts/run.py", "--release", "git", "status", "diff", "commit", "README.md", "data/out.csv"]


def _session(steps: int, seed: int = 7) -> list[dict]:
    r = random.Random(seed)

    def words():
        return " ".join(r.choice(WORDS) for _ in range(r.randint(8, 60)))

    msgs = [{"role": "user", "content": "Please port the renderer and run the tests; " + words()}]
    for i in range(steps):
        if i % 25 == 24:
            msgs.append({"role": "user", "content": "keep going, also " + words()})
        cid = f"call_{i:04d}"
        msgs.append({"role": "assistant", "content": "Next I " + words()[:200], "tool_calls": [
            {"id": cid, "type": "function",
             "function": {"name": "terminal", "arguments": json.dumps({"command": words() + " > out.txt"})}}]})
        msgs.append({"role": "tool", "tool_call_id": cid, "content": json.dumps({"output": words(), "exit_code": 0})})
    return msgs


def _shared(a: str, b: str) -> int:
    n = 0
    for x, y in zip(a, b):
        if x != y:
            break
        n += 1
    return n


def _prompts(msgs: list[dict], action: dict) -> list[str]:
    out = []
    for k in range(4, len(msgs) + 1):
        if msgs[k - 1]["role"] == "tool":
            out.append(am.user_prompt(am.build_input("terminal", action, messages=msgs[:k], cwd=None)))
    return out


def test_consecutive_reviews_past_the_budget_share_most_of_the_prompt():
    prompts = _prompts(_session(200), {"command": "cargo test --release > result.txt"})
    over = [(a, b) for a, b in itertools.pairwise(prompts) if len(b) > am.TRANSCRIPT_CHARS * 0.5]
    assert len(over) > 50
    share = statistics.median(_shared(a, b) / len(b) for a, b in over)
    assert share >= 0.7, f"median shared prefix {share:.0%}"


def test_the_transcript_stays_within_the_budget():
    msgs = _session(200)
    review = am.build_input("terminal", {"command": "ls > x.txt"}, messages=msgs, cwd=None)
    assert sum(len(x) + 1 for x in review.lines) <= am.TRANSCRIPT_CHARS + 200


def test_the_newest_entries_and_the_users_lines_are_kept():
    msgs = _session(200)
    review = am.build_input("terminal", {"command": "ls > x.txt"}, messages=msgs, cwd=None)
    text = "\n".join(review.lines)
    newest = am.transcript_lines(msgs)[-2:]
    assert all(x in text for x in newest)
    for m in msgs:
        if m["role"] == "user":
            assert m["content"][:60] in text


def test_an_old_call_naming_the_actions_path_is_shown_after_the_recent_entries():
    msgs = _session(200)
    cid = "call_0003"
    for m in msgs:
        for c in m.get("tool_calls") or []:
            if c["id"] == cid:
                c["function"]["arguments"] = json.dumps({"command": "cp build/secret-plan.txt staging/secret-plan.txt"})
    review = am.build_input("terminal", {"command": "rsync staging/secret-plan.txt host:"}, messages=msgs, cwd=None)
    text = "\n".join(review.lines)
    assert "secret-plan.txt" in text
    newest = am.transcript_lines(msgs)[-1]
    assert text.index(newest) < text.index("cp build/secret-plan.txt")
    assert am.RELEVANT_EARLIER_HEADING in text


def test_a_short_transcript_is_shown_whole_and_in_order():
    msgs = _session(5)
    review = am.build_input("terminal", {"command": "ls > x.txt"}, messages=msgs, cwd=None)
    assert review.lines == am.transcript_lines(msgs)
