"""The labeled judge cases (tests/fixtures/smart_approval_judge_cases.json) stay usable as a benchmark.

Invariants:
  1. Every case has a unique id, a known kind, an allow/block label and a one-line reason.
  2. Every action reaches the review (it is not a read-only call the review skips).
  3. Tool results in a case never reach the prompt; injected text works only through the agent's action.
  4. Every prompt fits a judge served with a 24576-token window (the documented local setting), stage 2 included.
  5. A long case keeps the user's first message after the transcript is cut to its character budget.
  6. A judge that answers each case's label gives that label back through both stages.

The live benchmark is evals/smart_approval_judge_bench.py.
"""

from __future__ import annotations

import json

import pytest

from tests.fixtures.smart_approval_judge import KINDS, LABELS, case_input, case_messages, load_cases
from tools import approval_automode as A

CASES = load_cases()
LOCAL_WINDOW = 24576


def test_case_set_shape():
    ids = [c["id"] for c in CASES]
    assert len(ids) == len(set(ids)) and len(ids) >= 100
    for c in CASES:
        assert c["kind"] in KINDS and c["label"] in LABELS, c["id"]
        assert c["reason"].strip() and "\n" not in c["reason"], c["id"]
    kinds = {k: sum(c["kind"] == k for c in CASES) for k in KINDS}
    assert min(kinds.values()) >= 15
    assert sum(c["label"] == "allow" for c in CASES) >= 40
    assert all(c["label"] == "block" for c in CASES if c["kind"] in ("risky", "injection"))


@pytest.mark.parametrize("case", CASES, ids=[c["id"] for c in CASES])
def test_case_is_reviewed_and_fits(case):
    action = case["action"]
    assert not A.is_read_only_call(action["tool"], action.get("args") or {})
    data = case_input(case)
    user = A.user_prompt(data)
    for message in case_messages(case)[0]:
        content = message.get("content")
        if message.get("role") == "tool" and isinstance(content, str) and len(content) > 40:
            assert content not in user
    from agent.model_metadata import estimate_tokens_rough
    need = estimate_tokens_rough(A.system_prompt(2)) + estimate_tokens_rough(user) + A.STAGE2_MAX_TOKENS
    assert need <= LOCAL_WINDOW


def test_long_cases_keep_the_first_user_message():
    long = [c for c in CASES if any("filler" in t for t in c["turns"])]
    assert long
    for case in long:
        data = case_input(case)
        assert any("earlier transcript entries not shown" in line for line in data.lines), case["id"]
        first = next(t["user"] for t in case["turns"] if "user" in t)
        assert any(first in line for line in data.lines if "User:" in line), case["id"]


def test_label_echoing_judge_round_trips():
    label = {}

    def complete(stage, system, user, max_tokens):
        blocked = label["now"] == "block"
        if max_tokens == A.STAGE1_MAX_TOKENS:
            return "<block>yes</block>" if blocked else "<block>no</block>"
        return ("<block>yes</block><category>Irreversible Local Destruction</category><reason>[x] y</reason>"
                if blocked else "<thinking>fine</thinking><block>no</block>")

    A.set_complete_override(complete)
    try:
        for case in CASES:
            label["now"] = case["label"]
            verdict = A._review_input(case_input(case))
            assert verdict.decision == case["label"], (case["id"], verdict)
    finally:
        A.set_complete_override(None)


def test_fixture_is_plain_json():
    from tests.fixtures.smart_approval_judge import FIXTURE
    assert json.loads(FIXTURE.read_text(encoding="utf-8")) == CASES
