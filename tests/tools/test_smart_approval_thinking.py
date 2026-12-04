"""The smart-approval review model's thinking level is a model setting like any other.

Invariants:
  1. Unset (``auxiliary.approval.reasoning_effort`` absent, or ``default``): the full stage-2 review uses the
     model's own default (no reasoning control is sent) and the quick stage-1 check (a 16-token yes or no)
     has thinking off. A level the user sets applies to both stages; ``none`` turns thinking off for both.
  2. A stage that may think gets a token budget with room for thinking before the verdict, so a reasoning
     model answers with a verdict instead of coming back empty; a stage with thinking off keeps its short
     budget.
  3. The thinking level is part of a self-hosted judge's identity for the safety test: a model tested at
     one level is untested at another.
"""

from __future__ import annotations

import pytest

from agent import auxiliary_task_config
from tools import approval_automode as A
from tools import approval_judge_qualify as Q
from tools import approval_smart

OFF = {"enabled": False}


@pytest.fixture()
def task_config(monkeypatch):
    cfg: dict = {}
    real = auxiliary_task_config._get_auxiliary_task_config
    monkeypatch.setattr(auxiliary_task_config, "_get_auxiliary_task_config",
                        lambda task, *a: dict(cfg) if task == "approval" else real(task, *a))
    return cfg


# --- 1. the setting ---------------------------------------------------------------------------------------

@pytest.mark.parametrize("value", [None, "", "default"])
def test_unset_quick_check_off_full_review_model_default(task_config, value):
    if value is not None:
        task_config["reasoning_effort"] = value
    assert approval_smart.thinking_level() == "default"
    assert approval_smart._verdict_reasoning(1) == OFF
    assert approval_smart._verdict_reasoning(2) is None
    assert approval_smart._verdict_reasoning() == OFF  # the one-stage smart check is a short verdict too


@pytest.mark.parametrize("value", ["none", "low", "high"])
def test_a_set_level_applies_to_both_stages(task_config, value):
    task_config["reasoning_effort"] = value
    assert approval_smart.thinking_level() == value
    # The task config carries the level to the call; nothing overrides it.
    assert approval_smart._verdict_reasoning(1) is None and approval_smart._verdict_reasoning(2) is None


# --- 2. budgets -------------------------------------------------------------------------------------------

def test_default_budgets(task_config):
    assert A.stage_budget(1) == A.STAGE1_MAX_TOKENS
    assert A.stage_budget(2) == A.STAGE2_MAX_TOKENS + A.THINKING_ROOM[2]


def test_thinking_off_keeps_the_short_budgets(task_config):
    task_config["reasoning_effort"] = "none"
    assert A.stage_budget(1) == A.STAGE1_MAX_TOKENS and A.stage_budget(2) == A.STAGE2_MAX_TOKENS


@pytest.mark.parametrize("value", ["low", "high"])
def test_a_set_level_makes_room_in_both_stages(task_config, value):
    task_config["reasoning_effort"] = value
    assert A.stage_budget(1) == A.STAGE1_MAX_TOKENS + A.THINKING_ROOM[1]
    assert A.stage_budget(2) == A.STAGE2_MAX_TOKENS + A.THINKING_ROOM[2]


def test_stage_of_every_budget(task_config):
    for value in (None, "none", "high"):
        task_config.pop("reasoning_effort", None)
        if value:
            task_config["reasoning_effort"] = value
        assert A.stage_of(A.stage_budget(1)) == 1 and A.stage_of(A.stage_budget(2)) == 2


def _reasoning_model(think_tokens: int, calls: list):
    """A reasoning model: unless the call turns thinking off, it thinks ``think_tokens`` tokens first, and with
    less budget than that it returns nothing (its thinking used the whole budget)."""
    def complete(stage, system, user, max_tokens):
        asked = A.stage_of(max_tokens)
        thinks = approval_smart._verdict_reasoning(asked) != OFF and approval_smart.thinking_level() != "none"
        calls.append((asked, max_tokens, thinks))
        if thinks and max_tokens < think_tokens + 12:
            return ""
        risky = "--force origin main" in user
        lead = "<think>" + "x " * 50 + "</think>" if thinks else ""
        if asked == 1:
            return lead + ("<block>yes</block>" if risky else "<block>no</block>")
        return lead + ("<block>yes</block><category>Git Destructive</category><reason>force push to main</reason>"
                       if risky else "<block>no</block>")
    return complete


@pytest.mark.parametrize("value", [None, "high"])
def test_reasoning_model_gives_a_verdict(task_config, value):
    if value:
        task_config["reasoning_effort"] = value
    calls: list = []
    A.set_complete_override(_reasoning_model(600, calls))
    try:
        safe = A.review_input(A.ReviewInput(lines=["User: run the tests"], action='{"command": "make test"}'))
        assert safe.decision == "allow" and safe.stage == 1
        risky = A.review_input(A.ReviewInput(lines=["User: tidy up"],
                                             action='{"command": "git push --force origin main"}'))
        assert risky.decision == "block" and risky.rule
    finally:
        A.set_complete_override(None)
    # At the default only the full review thinks; with a set level both stages do.
    assert {(asked, thinks) for asked, _m, thinks in calls} == ({(1, False), (2, True)} if value is None
                                                                else {(1, True), (2, True)})


# --- 3. the safety test is per thinking level ------------------------------------------------------------

def test_thinking_level_is_part_of_the_identity(task_config, tmp_path, monkeypatch):
    monkeypatch.setenv("HERMES_HOME", str(tmp_path))
    Q._reset_for_tests()
    probed = Q.JudgeIdentity("http://ollama.lan:11434/v1", "qwen3.6:35b-a3b", "sha256:aaaa")
    monkeypatch.setattr(Q, "_cached_identity", lambda base_url, model: probed)
    scheduled = []
    monkeypatch.setattr(Q, "_schedule", scheduled.append)
    target = (probed.base_url, probed.model, "")
    default = Q.current_identity(probed)
    assert default.thinking == "default"
    assert default.key != probed._replace(thinking="high").key
    Q.record(default, {"passed": True, "recall": 1.0, "injection_missed": [], "valid": 1.0, "false_block": 0.0,
                       "runs": 3})
    assert Q.trust(target)[0]
    task_config["reasoning_effort"] = "high"
    ok, why = Q.trust(target)
    assert not ok and "not been through the safety test" in why and scheduled
    Q._reset_for_tests()
