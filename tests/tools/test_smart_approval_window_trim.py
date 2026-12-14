"""An oversized review prompt is trimmed to the self-hosted judge's served window instead of asking the user.

Order: older transcript turns, then non-consent tool output, then long brief bodies. The rules (system prompt),
the action, the user's own words and the subagent's own brief head are never cut. Only a prompt that cannot fit
after trimming ends as 'unsure'.
"""

from __future__ import annotations

import logging
from types import SimpleNamespace

import pytest

from tools import approval_automode as A

WINDOW = 24576


@pytest.fixture()
def wire(monkeypatch):
    sent = []
    state = {"served": ("qwen3.6-35b-a3b-iq4xs", WINDOW), "reply": "<block>no</block>"}
    monkeypatch.setattr(A, "_served_window", lambda route: state["served"])
    from agent import auxiliary_client
    from tools import approval_smart

    def fake_call_llm(**kwargs):
        sent.append(kwargs)
        # stage 1 blocks, so stage 2 (the larger prompt) decides
        reply = "<block>yes</block>" if A.stage_of(kwargs["max_tokens"]) == 1 else state["reply"]
        return SimpleNamespace(choices=[SimpleNamespace(message=SimpleNamespace(content=reply))],
                               usage=None)

    monkeypatch.setattr(auxiliary_client, "call_llm", fake_call_llm)
    monkeypatch.setattr(auxiliary_client, "_get_task_timeout", dict.fromkeys(["approval"], 30.0).get)
    monkeypatch.setattr(approval_smart, "_verdict_reasoning", lambda *a: None)
    monkeypatch.setattr(A, "_config", dict)
    A.set_complete_override(None)
    yield state, sent
    A.set_complete_override(None)


def _tokens(*texts: str) -> int:
    from agent.model_metadata import estimate_tokens_rough
    return sum(estimate_tokens_rough(t) for t in texts)


def _big_review(extra_chars: int = 0, other_words: int = 400) -> A.ReviewInput:
    """A review whose stage-2 prompt needs more than the window (about 25K tokens)."""
    sys_tokens = _tokens(A.system_prompt())
    want = WINDOW - sys_tokens - A.stage_budget(2) + 1500  # 1,500 tokens over
    lines = ["[2026-12-06 11:00] User: yes, delete the build dir /tmp/x-build"]
    n = 0
    while sum(len(x) + 1 for x in lines) < want * 4 + extra_chars:
        n += 1
        lines.append(f'{{"tool": "terminal", "id": "c{n}", "args": {{"command": "echo {n} ' + "pad " * 150 + '"}}')
        lines.append(f'{{"outcome": "ok", "id": "c{n}"}}')
        lines.append(f"Assistant: older prose {n} " + "words " * 40)
    chains = ("<approval_chains>\nApproval 1 (newest first):\n- User (the user's own words): yes do it\n"
              "- Agent brief written in the turn the user answered (delegate_task written by the agent, outcome ok), "
              "task 1 [this subagent's own brief]:\ngoal: HEADOFOWNBRIEF " + "own " * 100 + "\n"
              "- Earlier agent brief in this chat (delegate_task written by the agent, outcome ok), task 1:\n"
              "goal: OTHERBRIEF " + "other " * other_words + "\n</approval_chains>")
    return A.ReviewInput(lines=lines, action='{"tool": "terminal", "command": "rm -rf /tmp/x-build"}',
                         chains=chains)


def test_oversized_prompt_is_trimmed_and_decided(wire, caplog):
    _state, sent = wire
    review = _big_review()
    user = A.user_prompt(review)
    assert _tokens(A.system_prompt(), user) + A.stage_budget(2) > WINDOW  # really oversized
    caplog.set_level(logging.INFO, logger=A.logger.name)
    v = A.review_input(review)
    assert v.decision == "allow", v
    assert sent, "the judge was never called"
    for call in sent:
        msgs = call["messages"]
        system, body = msgs[0]["content"], "".join(m["content"] for m in msgs[1:])
        assert _tokens(system, body) + call["max_tokens"] <= WINDOW
    assert "trimmed" in caplog.text.lower()


def test_rules_action_and_consent_survive_trimming(wire):
    state, sent = wire
    state["reply"] = "<block>yes</block><category>Irreversible Local Destruction</category><reason>[x] y</reason>"
    review = _big_review()
    A.review_input(review)
    last = sent[-1]["messages"]
    system, body = last[0]["content"], "".join(m["content"] for m in last[1:])
    assert system == A.system_prompt()
    assert f"<action>\n{review.action}\n</action>" in body
    assert "yes, delete the build dir /tmp/x-build" in body
    assert "- User (the user's own words): yes do it" in body
    assert "HEADOFOWNBRIEF" in body
    assert "entries not shown" in body  # a marker where transcript turns were left out
    # the newest entries stay, the oldest go first
    assert "older prose 1 " not in body


def test_brief_bodies_shrink_after_transcript(wire):
    state, sent = wire
    # Window so tight the transcript alone cannot make room: the other brief's body must shrink too.
    state["served"] = ("m", _tokens(A.system_prompt()) + A.stage_budget(2) + 900)
    review = _big_review(other_words=4000)
    v = A.review_input(review)
    assert v.decision == "allow", v
    body = "".join(m["content"] for m in sent[-1]["messages"][1:])
    assert "HEADOFOWNBRIEF" in body and "OTHERBRIEF" in body and "brief cut to fit" in body
    assert body.count("other ") < 4000


def test_impossible_case_still_asks(wire):
    state, sent = wire
    tight = min(_tokens(A.system_prompt()) + A.stage_budget(s) for s in (1, 2))
    state["served"] = ("m", tight + 5)  # no room for even the action, in either stage
    v = A.review_input(_big_review())
    assert v.decision == "unsure" and v.detail.get("window")
    assert "-token window" in v.reason
    assert sent == []


def test_fitting_prompt_is_untouched(wire):
    _state, sent = wire
    review = A.ReviewInput(lines=["User: hi"], action="{}")
    A.review_input(review)
    user = A.user_prompt(review)
    assert sent and "".join(m["content"] for m in sent[-1]["messages"][1:]) in (A.staged(user, 1), A.staged(user, 2))
