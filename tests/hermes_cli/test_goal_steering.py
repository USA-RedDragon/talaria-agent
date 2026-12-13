"""Goal steering: the evidence continuation text, the judge's WAIT-on-running-measurement rule and
``goals.continuation_style`` (``classic`` restores the old text)."""

from __future__ import annotations

from unittest.mock import patch

import pytest

from hermes_cli import goals
from hermes_cli.goals import GoalContract, GoalManager


@pytest.fixture
def hermes_home(tmp_path, monkeypatch):
    from pathlib import Path

    home = tmp_path / ".hermes"
    home.mkdir()
    monkeypatch.setattr(Path, "home", lambda: tmp_path)
    monkeypatch.setenv("HERMES_HOME", str(home))
    goals._DB_CACHE.clear()
    yield home
    goals._DB_CACHE.clear()


def _style(value):
    return patch.object(goals, "_continuation_style_setting", return_value=value)


# ── continuation text ────────────────────────────────────────────────

def test_default_continuation_asks_what_the_last_result_showed(hermes_home):
    mgr = GoalManager("sess-ev")
    mgr.set("make the frame time 7.5 ms")
    prompt = mgr.next_continuation_prompt()
    assert prompt.startswith("[Continuing toward your standing goal]\nGoal: make the frame time 7.5 ms\n")
    assert "Take the next concrete step" not in prompt
    assert ("Before you act, answer in one or two sentences: what did your last result show, "
            "and what does it change about what you do next? If it changes nothing, say why.") in prompt
    assert ("If a measurement, build or test you started is still running, wait for it and read its "
            "result. Do not start a second change while the first is unmeasured.") in prompt
    assert "If the goal is complete, say so and stop." in prompt
    assert "a question is not a reason to stop" in prompt


def test_default_style_is_evidence():
    assert goals.DEFAULT_CONTINUATION_STYLE == "evidence"
    from hermes_cli.config_defaults import DEFAULT_CONFIG

    assert DEFAULT_CONFIG["goals"]["continuation_style"] == "evidence"


def test_evidence_text_with_contract_and_subgoals_keeps_them(hermes_home):
    mgr = GoalManager("sess-ev2")
    mgr.set("ship it", contract=GoalContract(verification="pytest passes"))
    mgr.add_subgoal("docs updated")
    prompt = mgr.next_continuation_prompt()
    assert "- Verification: pytest passes" in prompt
    assert "docs updated" in prompt
    assert "Take the next concrete step" not in prompt
    assert "what did your last result show" in prompt


def test_classic_style_restores_todays_text(hermes_home):
    mgr = GoalManager("sess-classic")
    mgr.set("make it fast")
    with _style("classic"):
        prompt = mgr.next_continuation_prompt()
    assert prompt == goals.CONTINUATION_PROMPT_TEMPLATE.format(goal="make it fast")
    assert "Take the next concrete step" in prompt


def test_classic_style_with_subgoals_and_contract_is_unchanged(hermes_home):
    mgr = GoalManager("sess-classic2")
    mgr.set("ship it", contract=GoalContract(verification="pytest passes"))
    with _style("classic"):
        assert "Take the next concrete step" in mgr.next_continuation_prompt()


def test_per_goal_style_overrides_config(hermes_home):
    mgr = GoalManager("sess-pergoal")
    mgr.set("make it fast")
    mgr.set_continuation_style("classic")
    assert "Take the next concrete step" in mgr.next_continuation_prompt()
    assert GoalManager("sess-pergoal").state.continuation_style == "classic"  # persisted
    mgr.set_continuation_style("")
    assert "Take the next concrete step" not in mgr.next_continuation_prompt()
    with pytest.raises(ValueError):
        mgr.set_continuation_style("loud")


def test_unknown_config_value_falls_back_to_evidence():
    with patch("hermes_cli.config.load_config", return_value={"goals": {"continuation_style": "nonsense"}}):
        assert goals._continuation_style_setting() == "evidence"
    with patch("hermes_cli.config.load_config", return_value={"goals": {"continuation_style": "Classic"}}):
        assert goals._continuation_style_setting() == "classic"


# ── judge WAIT rule ──────────────────────────────────────────────────

_WAIT_RULE = ("When a measurement, build or test listed below is still running, the next step is to "
              "wait for it or read its result, never to start a new fix or hypothesis.")


def _judge_system_prompt_sent(style):
    sent = {}

    def fake_call(call_llm, system_prompt, user_prompt, timeout):
        sent["system"] = system_prompt
        return '{"verdict": "continue", "reason": "x"}'

    with patch.object(goals, "_call_goal_judge_llm", side_effect=fake_call), _style(style):
        goals.judge_goal("goal", "I started the A/B and will try a second fix meanwhile.")
    return sent["system"]


def test_judge_prompt_has_the_waiting_rule():
    system = _judge_system_prompt_sent("evidence")
    assert _WAIT_RULE in system
    assert "return WAIT on that process" in system


def test_classic_judge_prompt_is_todays():
    assert _judge_system_prompt_sent("classic") == goals.JUDGE_SYSTEM_PROMPT
    assert _WAIT_RULE not in goals.JUDGE_SYSTEM_PROMPT


def test_judge_still_routes_through_goal_judge_task():
    seen = {}

    class _Resp:
        class _C:
            class message:
                content = '{"verdict": "continue", "reason": "x"}'
        choices = [_C]

    def fake_call_llm(**kw):
        seen.update(kw)
        return _Resp()

    with patch("agent.auxiliary_client.call_llm", side_effect=fake_call_llm):
        goals.judge_goal("goal", "some reply")
    assert seen["task"] == "goal_judge"
