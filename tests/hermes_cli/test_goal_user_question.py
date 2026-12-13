"""A turn that ends with a question must not pause a goal the agent can keep moving.

The judge reports, as structured fields, whether the turn needs a decision only the user can give
and whether other work remains; the code decides from those fields, never from the text. A pause
for a real user-only decision quotes the question, and the user's answer resumes the goal."""

from __future__ import annotations

import json
from unittest.mock import patch

import pytest

from hermes_cli import goals
from hermes_cli.goals import GoalManager

QUESTION = "Which row should attempt 2 target? (a) row 3 (recommended) (b) row 7 (c) both"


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


def _mgr(style="evidence"):
    mgr = GoalManager(session_id="sess-q")
    mgr.set("lift the benchmark")
    mgr.set_continuation_style(style)
    return mgr


def _judge(**fields):
    return patch.object(goals, "_call_goal_judge_llm", return_value=json.dumps(fields))


def test_trivial_reversible_question_continues_with_default_picking_prompt(hermes_home):
    mgr = _mgr()
    with _judge(verdict="blocked", reason="asks which row", user_decision_required=False,
                other_work_remains=True, question=QUESTION, default="row 3"):
        decision = mgr.evaluate_after_turn(f"Measured. {QUESTION}")
    assert decision["status"] == "active" and decision["should_continue"] is True
    prompt = decision["continuation_prompt"]
    assert QUESTION in prompt
    assert "pick the sensible reversible default" in prompt and "say which you picked" in prompt
    assert QUESTION in decision["message"]  # the question stays visible to the user
    assert mgr.state.open_question == QUESTION


def test_continue_verdict_with_open_question_keeps_it_visible(hermes_home):
    mgr = _mgr()
    with _judge(verdict="continue", reason="plan work remains", question=QUESTION):
        decision = mgr.evaluate_after_turn(f"Done with step 1. {QUESTION}")
    assert decision["should_continue"] is True
    assert QUESTION in decision["continuation_prompt"] and QUESTION in decision["message"]


def test_question_then_continuation_then_im_blocked_turn_keeps_going(hermes_home):
    """The exact relift sequence: a question turn, a continuation, then 'I'm blocked on your answer'."""
    mgr = _mgr()
    with _judge(verdict="continue", reason="more to do", question=QUESTION):
        first = mgr.evaluate_after_turn(f"Result in. {QUESTION}")
    assert first["should_continue"] is True
    with _judge(verdict="blocked", reason="agent says it is blocked on the answer",
                user_decision_required=False, other_work_remains=True, question=QUESTION):
        second = mgr.evaluate_after_turn("I'm blocked on your answer from my last message.")
    assert second["status"] == "active" and second["should_continue"] is True
    assert mgr.state.status == "active"


def test_user_only_decision_with_no_other_work_pauses_and_quotes_question(hermes_home):
    mgr = _mgr()
    with _judge(verdict="blocked", reason="needs approval", user_decision_required=True,
                other_work_remains=False, question="Approve deleting the production table?"):
        decision = mgr.evaluate_after_turn("Everything else is done. Approve deleting the production table?")
    assert decision["status"] == "paused" and decision["should_continue"] is False
    assert "Approve deleting the production table?" in decision["message"]
    assert mgr.state.status == "paused"
    assert mgr.state.awaiting_user == "Approve deleting the production table?"


def test_user_decision_with_other_work_remaining_continues(hermes_home):
    mgr = _mgr()
    with _judge(verdict="blocked", reason="needs approval", user_decision_required=True,
                other_work_remains=True, question="Approve the migration?"):
        decision = mgr.evaluate_after_turn("Approve the migration?")
    assert decision["should_continue"] is True and decision["status"] == "active"


def test_unachievable_goal_still_pauses(hermes_home):
    mgr = _mgr()
    with _judge(verdict="blocked", reason="impossible as stated", user_decision_required=False,
                other_work_remains=False):
        decision = mgr.evaluate_after_turn("This cannot be done.")
    assert decision["status"] == "paused"


def test_answer_resumes_a_goal_paused_on_a_question(hermes_home):
    mgr = _mgr()
    with _judge(verdict="blocked", reason="needs approval", user_decision_required=True,
                other_work_remains=False, question="Approve?"):
        mgr.evaluate_after_turn("Approve?")
    assert mgr.state.status == "paused"
    assert mgr.resume_if_answered() is True
    assert mgr.state.status == "active" and mgr.state.awaiting_user == ""
    # a goal the user paused by hand is not resumed by an ordinary message
    mgr.pause("user-paused")
    assert mgr.resume_if_answered() is False and mgr.state.status == "paused"


def test_evidence_continuation_no_longer_tells_the_agent_to_stop_when_it_needs_the_user(hermes_home):
    mgr = _mgr()
    text = mgr.next_continuation_prompt()
    assert "or need the user, say so and stop" not in text
    assert "pick the sensible reversible default" in text


def test_evidence_judge_prompt_has_the_question_rule_and_classic_is_unchanged():
    assert "user_decision_required" in goals.judge_system_prompt("evidence")
    assert goals.judge_system_prompt("classic") == goals.JUDGE_SYSTEM_PROMPT
    assert "user_decision_required" not in goals.JUDGE_SYSTEM_PROMPT


def test_classic_style_keeps_pausing_on_blocked(hermes_home):
    mgr = _mgr("classic")
    with _judge(verdict="blocked", reason="needs the user"):
        decision = mgr.evaluate_after_turn("Which row?")
    assert decision["status"] == "paused"
