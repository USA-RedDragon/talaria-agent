"""A /goal has no turn budget by default: it ends on done, the user, or when it is stuck."""

from __future__ import annotations

import time
from unittest.mock import patch

import pytest

from hermes_cli import goals
from hermes_cli.goal_command import dispatch_goal_command

SID = "sid-uncapped"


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


_TOPICS = ["parser", "database schema", "login form", "cache layer", "CLI flags", "release notes", "docker image",
           "retry logic", "metrics exporter", "config loader", "unit fixtures", "http client", "search index",
           "log rotation", "auth tokens", "email templates", "job queue", "file watcher", "rate limiter",
           "i18n catalog", "build script", "plugin loader", "audit trail", "webhook signer", "pager"]


def _fresh(i):
    """A judge reason that names different work each turn."""
    return f"The {_TOPICS[i % len(_TOPICS)]} is fixed, now the {_TOPICS[(i * 7 + 3) % len(_TOPICS)]} still needs work"


def _judge(reason):
    """judge_goal reply: not done, usable output (verdict, reason, parse_failed, wait, transport)."""
    return ("continue", reason() if callable(reason) else reason, False, None, False)


def _turn(mgr, reply="working on it", *, tools=True, reason="tests still fail"):
    with patch.object(goals, "judge_goal", return_value=_judge(reason)), \
            patch.object(goals, "_turn_used_tools", return_value=tools):
        return mgr.evaluate_after_turn(reply, user_initiated=True)


def test_default_goal_is_uncapped(hermes_home):
    mgr = goals.GoalManager(SID)
    state = mgr.set("ship it")
    assert state.max_turns == 0 and not state.capped
    assert goals.load_goal(SID).max_turns == 0   # 0 survives a reload, it does not become 20
    assert "turn 0" in mgr.status_line() and "/" not in mgr.status_line().split("turn 0")[0].split()[-1]
    assert "20" not in mgr.status_line()


def test_default_goal_continues_past_twenty_turns_with_progress(hermes_home):
    mgr = goals.GoalManager(SID)
    mgr.set("ship it")
    for i in range(1, 46):
        decision = _turn(mgr, f"step {i}", reason=_fresh(i))
        assert decision["should_continue"] is True, (i, decision)
        assert decision["status"] == "active"
    assert mgr.state.turns_used == 45
    assert "/" not in decision["message"].split("(")[1].split(")")[0]
    assert mgr.state.status == "active"


def test_zero_and_none_config_mean_no_cap():
    assert goals.max_turns_from_config({"max_turns": 0}) == 0
    assert goals.max_turns_from_config({"max_turns": None}) == 0
    assert goals.max_turns_from_config({}) == 0
    assert goals.max_turns_from_config(None) == 0
    assert goals.max_turns_from_config({"max_turns": 7}) == 7
    assert goals.GoalManager("x", default_max_turns=0).default_max_turns == 0
    assert goals.GoalManager("x", default_max_turns=None).default_max_turns == 0
    assert goals.GoalState.from_json(goals.GoalState(goal="g", max_turns=0).to_json()).max_turns == 0


def test_explicit_cap_still_pauses_at_n(hermes_home):
    mgr = goals.GoalManager(SID, default_max_turns=3)
    mgr.set("ship it")
    assert mgr.state.max_turns == 3
    assert "0/3 turns" in mgr.status_line()
    out = [_turn(mgr, f"step {i}", reason=_fresh(i)) for i in range(1, 4)]
    assert out[0]["should_continue"] and out[1]["should_continue"]
    assert out[2]["status"] == "paused" and not out[2]["should_continue"]
    assert "3/3 turns used" in out[2]["message"]
    assert "turn budget exhausted" in mgr.state.paused_reason


def test_same_judge_reason_with_tool_calls_is_not_stuck(hermes_home):
    """The judge's wording is not evidence: a long step gets the same reason while the agent works."""
    mgr = goals.GoalManager(SID)
    mgr.set("ship it")
    for reply in "abcdef":
        assert _turn(mgr, reply, reason="The tests are still failing in test_x.")["should_continue"]
    assert mgr.state.status == "active" and mgr.state.turns_used == 6


def test_idle_turns_pause_as_stuck_after_the_escalations(hermes_home):
    mgr = goals.GoalManager(SID)
    mgr.set("ship it")
    out = [_turn(mgr, f"thinking {i}", tools=False, reason=_fresh(i)) for i in range(4)]
    assert all(d["should_continue"] for d in out[:3])
    assert "did nothing" in out[1]["continuation_prompt"] and "did nothing" in out[2]["continuation_prompt"]
    assert out[3]["status"] == "paused" and not out[3]["should_continue"]
    assert "/goal clear" in out[3]["message"] and mgr.state.paused_reason.startswith("stuck")


def test_changing_reason_resets_the_stuck_streak(hermes_home):
    mgr = goals.GoalManager(SID)
    mgr.set("ship it")
    for reason in ["tests failing in module alpha", "tests failing in module alpha",
                   "lint reports forty unused imports across the package", "tests failing in module alpha",
                   "tests failing in module alpha"]:
        assert _turn(mgr, reason, reason=reason)["should_continue"]
    assert mgr.state.status == "active"


def test_stuck_turns_is_configurable_and_zero_disables(hermes_home):
    mgr = goals.GoalManager(SID, stuck_turns=2)
    mgr.set("ship it")
    assert _turn(mgr, "a", tools=False)["should_continue"]
    assert _turn(mgr, "b", tools=False)["should_continue"]
    assert _turn(mgr, "c", tools=False)["status"] == "paused"
    mgr = goals.GoalManager("sid-never", stuck_turns=0)
    mgr.set("ship it")
    for _ in range(8):
        assert _turn(mgr, "same", tools=False)["should_continue"]
    assert goals.stuck_turns_from_config({"stuck_turns": 5}) == 5
    assert goals.stuck_turns_from_config({}) == goals.DEFAULT_STUCK_TURNS


def test_same_reply_without_tool_calls_pauses_as_stuck(hermes_home):
    mgr = goals.GoalManager(SID)
    mgr.set("ship it")
    decisions = [_turn(mgr, "I am waiting for you.", tools=False, reason=_fresh(i))
                 for i in range(4)]
    assert decisions[1]["should_continue"] and "I am waiting for you." in decisions[1]["continuation_prompt"]
    assert decisions[3]["status"] == "paused" and "called no tool" in decisions[3]["message"]


def test_same_reply_with_tool_calls_is_not_stuck(hermes_home):
    mgr = goals.GoalManager(SID)
    mgr.set("ship it")
    for i in range(6):
        assert _turn(mgr, "Done with this batch.", tools=True, reason=_fresh(i))["should_continue"]


def test_resume_clears_the_stuck_state(hermes_home):
    mgr = goals.GoalManager(SID)
    mgr.set("ship it")
    for _ in range(4):
        _turn(mgr, tools=False)
    assert mgr.state.status == "paused"
    mgr.resume()
    assert mgr.state.status == "active" and mgr.state.idle_streak == 0
    assert _turn(mgr)["should_continue"]


def test_judge_parse_failures_still_pause_unchanged(hermes_home):
    mgr = goals.GoalManager(SID)
    mgr.set("ship it")
    last = None
    for _ in range(goals.DEFAULT_MAX_CONSECUTIVE_PARSE_FAILURES):
        with patch.object(goals, "judge_goal", return_value=("continue", "no json", True, None, False)):
            last = mgr.evaluate_after_turn(f"reply {_}", user_initiated=True)
    assert last["status"] == "paused"
    assert "isn't returning the required JSON verdict" in last["message"]
    assert mgr.state.paused_reason.startswith("judge model returned unparseable output")


def test_set_confirmation_has_no_budget_unless_capped(hermes_home):
    out = dispatch_goal_command(goals.GoalManager(SID), "ship it", authorize_gate=lambda: None)
    assert "no turn limit" in out.output and "20" not in out.output and "budget" not in out.output
    capped = dispatch_goal_command(goals.GoalManager("sid-capped", default_max_turns=5), "ship it",
                                   authorize_gate=lambda: None)
    assert "5-turn budget" in capped.output


def test_config_default_is_uncapped_with_stuck_turns():
    from hermes_cli.config_defaults import DEFAULT_CONFIG

    assert DEFAULT_CONFIG["goals"]["max_turns"] == 0
    assert DEFAULT_CONFIG["goals"]["stuck_turns"] == 3


def test_goal_command_help_says_no_turn_limit():
    from hermes_cli.commands import COMMAND_REGISTRY

    goal = next(c for c in COMMAND_REGISTRY if c.name == "goal")
    assert "no turn limit" in goal.description and "stuck" in goal.description


def test_old_state_without_stuck_fields_loads(hermes_home):
    state = goals.GoalState.from_json('{"goal": "g", "status": "active", "turns_used": 4, "max_turns": 20}')
    assert state.max_turns == 20 and state.same_reason_streak == 0 and state.last_reason_norm == ""
    assert time.time() > 0
