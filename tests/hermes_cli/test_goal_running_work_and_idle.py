"""No-progress is measured from data, never from the judge's wording.

Relift shape (Dec 2026): the agent's own background runner (pf/ceil.sh, on a device) and two of its
subagents were running for the whole step. The judge said WAIT on the runner's pid four times; the
gateway could not see that pid (it lives on the device), refused the wait, sent a continuation, and
then paused the goal as stuck because the judge's (correct) reason repeated three turns in a row.
"""

from __future__ import annotations

import time as _time
from contextlib import nullcontext
from unittest.mock import patch

import pytest

from hermes_cli import goals

SID = "sid-running-work"
RUNNER = {"pid": 2562069, "session_id": "proc_ceil", "command": "bash pf/ceil.sh", "status": "running",
          "started_at_unix": 1000.0, "uptime_seconds": 300, "notify_on_complete": True}
# A process the agent started without notify_on_complete and never waited on: a server or watcher.
SERVER = {"pid": 4242, "session_id": "proc_server", "command": "npm run dev", "status": "running",
          "started_at_unix": 900.0, "uptime_seconds": 9000}


class _Clock:
    """``time`` for goals.py with a fixed wall clock (simulated hours); everything else is real."""

    def __init__(self, now):
        self._now = now

    def time(self):
        return self._now

    def __getattr__(self, name):
        return getattr(_time, name)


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


def _turn(mgr, reply, *, tools, verdict="continue", reason="ceilings.txt is not written yet", extras=None,
          bg=None, delegations=0, session_running=True, now=None):
    judged = (verdict, reason, False, extras, False)
    clock = patch.object(goals, "time", _Clock(now)) if now is not None else nullcontext()
    with clock, patch.object(goals, "judge_goal", return_value=judged) as judge, \
            patch.object(goals, "_turn_used_tools", return_value=tools), \
            patch.object(goals, "_pid_alive", return_value=False), \
            patch.object(goals, "_session_waiting", return_value=session_running), \
            patch.object(goals, "count_active_delegations", return_value=delegations):
        decision = mgr.evaluate_after_turn(reply, user_initiated=True, background_processes=bg,
                                           active_delegations=delegations)
    decision["_judged"] = judge.called
    return decision


# --- running work of the chat's own parks the goal ---------------------------------------------

def test_relift_shape_background_runner_parks_never_stuck_and_resumes_on_exit(hermes_home):
    mgr = goals.GoalManager(SID)
    mgr.set("close the frame gap")
    status = "Probe runs still waiting for a quiet PC."
    first = _turn(mgr, status, tools=False, verdict="wait", reason="waiting for the ceiling probe script (pid 2562069)",
                  extras={"pid": 2562069}, bg=[RUNNER])
    assert not first["should_continue"] and first["verdict"] == "wait", first
    assert mgr.state.waiting_on_session == "proc_ceil"
    # Turns keep arriving (subagent reports) while the runner runs: parked every time, never stuck.
    for _ in range(4):
        again = _turn(mgr, status, tools=False, bg=[RUNNER])
        assert not again["should_continue"] and again["verdict"] == "waiting", again
        assert mgr.state.status == "active"
    # The runner exits: the barrier lifts and the loop judges and continues.
    done = _turn(mgr, "ceilings.txt written: (a) -1.7 ms", tools=True, bg=[], session_running=False)
    assert done["should_continue"] and mgr.state.status == "active"
    assert mgr.state.waiting_on_session is None


def test_running_runner_parks_even_when_the_judge_says_continue(hermes_home):
    mgr = goals.GoalManager(SID)
    mgr.set("close the frame gap")
    for _ in range(5):
        d = _turn(mgr, "Probe runs still waiting for a quiet PC.", tools=False, bg=[RUNNER])
        assert not d["should_continue"] and mgr.state.status == "active", d
    assert mgr.state.waiting_on_session == "proc_ceil"


def test_running_delegations_park_until_one_reports(hermes_home):
    mgr = goals.GoalManager(SID)
    mgr.set("close the frame gap")
    d = _turn(mgr, "Waiting on the two lanes.", tools=False, delegations=2, verdict="wait",
              extras={"delegations": True})
    assert not d["should_continue"] and mgr.state.waiting_on_delegations == 2
    for _ in range(3):
        assert not _turn(mgr, "Waiting on the two lanes.", tools=False, delegations=2)["should_continue"]
    assert mgr.state.status == "active"
    # One lane reported: the barrier lifts at once and the judge runs again.
    lifted = _turn(mgr, "Lane A reported.", tools=True, delegations=1)
    assert lifted["_judged"] and lifted["should_continue"]


def test_same_judge_reason_with_running_work_never_pauses(hermes_home):
    mgr = goals.GoalManager(SID)
    mgr.set("close the frame gap")
    for _ in range(6):
        _turn(mgr, "checked the runner", tools=True, bg=[RUNNER], session_running=False)
    assert mgr.state.status == "active"


def test_same_judge_reason_with_tool_calls_never_pauses(hermes_home):
    mgr = goals.GoalManager(SID)
    mgr.set("close the frame gap")
    for i in range(6):
        assert _turn(mgr, f"edited file {i}", tools=True)["should_continue"]
    assert mgr.state.status == "active"


def test_notify_job_running_three_hours_stays_parked_and_resumes_on_exit(hermes_home):
    """No time cap: a bounded job (notify_on_complete) parks the goal for as long as it runs."""
    mgr = goals.GoalManager(SID)
    mgr.set("close the frame gap")
    start = 1_000_000.0
    first = _turn(mgr, "Started the probe runner.", tools=True, bg=[RUNNER], now=start)
    assert not first["should_continue"] and mgr.state.waiting_on_session == "proc_ceil"
    turns = mgr.state.turns_used
    for minute in range(5, 181, 5):   # a goal check every 5 simulated minutes for 3 hours
        d = _turn(mgr, "Probe runs still waiting for a quiet PC.", tools=False, bg=[RUNNER], now=start + minute * 60)
        assert not d["should_continue"] and d["continuation_prompt"] is None, (minute, d)
        assert d["verdict"] == "waiting" and not d["_judged"], minute
    assert mgr.state.status == "active" and mgr.state.turns_used == turns
    assert mgr.state.idle_streak == 0 and mgr.state.waiting_on_session == "proc_ceil"
    done = _turn(mgr, "ceilings.txt written.", tools=True, bg=[], session_running=False, now=start + 181 * 60)
    assert done["should_continue"] and done["_judged"] and mgr.state.waiting_on_session is None


def test_process_the_agent_waited_on_parks_like_a_notify_job(hermes_home):
    mgr = goals.GoalManager(SID)
    mgr.set("close the frame gap")
    awaited = {**SERVER, "session_id": "proc_build", "command": "make all", "awaited": True}
    d = _turn(mgr, "Building.", tools=True, bg=[awaited])
    assert not d["should_continue"] and mgr.state.waiting_on_session == "proc_build"


def test_server_without_notify_never_parks(hermes_home):
    mgr = goals.GoalManager(SID)
    mgr.set("close the frame gap")
    for i in range(4):
        d = _turn(mgr, f"edited file {i}", tools=True, bg=[SERVER])
        assert d["should_continue"] and mgr.state.waiting_on_session is None, d
    # The judge's wait on the server (by session or pid) is refused too.
    for extras in ({"session_id": "proc_server"}, {"pid": 4242}):
        d = _turn(mgr, "waiting on the dev server", tools=True, verdict="wait", reason="dev server", extras=extras,
                  bg=[SERVER])
        assert d["should_continue"] and mgr.state.waiting_on_session is None, (extras, d)
        assert mgr.state.waiting_on_pid is None


def test_delegation_park_has_no_timer(hermes_home):
    mgr = goals.GoalManager(SID)
    mgr.set("close the frame gap")
    start = 2_000_000.0
    assert not _turn(mgr, "Dispatched two lanes.", tools=True, delegations=2, now=start,
                     verdict="wait", extras={"delegations": True})["should_continue"]
    assert mgr.state.waiting_until == 0.0 and mgr.state.waiting_on_delegations == 2
    late = _turn(mgr, "Still waiting on the lanes.", tools=False, delegations=2, now=start + 5 * 3600)
    assert not late["should_continue"] and not late["_judged"]


# --- the judge's wait is checked against data ---------------------------------------------------

def test_wait_verdict_refused_when_nothing_runs(hermes_home):
    mgr = goals.GoalManager(SID)
    mgr.set("close the frame gap")
    d = _turn(mgr, "I'll wait a bit.", tools=False, verdict="wait", reason="the agent is waiting",
              extras={"seconds": 600})
    assert d["should_continue"] and mgr.state.waiting_until == 0.0, d
    assert "nothing of yours is running" in d["continuation_prompt"]


# --- idle turns with nothing running get pushed into action ------------------------------------

def test_identical_idle_replies_escalate_then_pause_with_a_question(hermes_home):
    mgr = goals.GoalManager(SID)
    mgr.set("close the frame gap")
    mgr.add_step("Ceilings: write rca/ceilings.txt")
    reply = "Probe runs still waiting for a quiet PC."
    d1 = _turn(mgr, reply, tools=False)
    assert d1["should_continue"] and "did nothing" not in d1["continuation_prompt"]
    for d in (_turn(mgr, reply, tools=False), _turn(mgr, reply, tools=False)):
        prompt = d["continuation_prompt"]
        assert d["should_continue"] and "did nothing" in prompt, prompt
        assert reply in prompt                      # quotes what it repeated
        assert "step 1" in prompt and "rca/ceilings.txt" in prompt
        assert "close the frame gap" not in prompt  # does not restate the goal
    paused = _turn(mgr, reply, tools=False)
    assert paused["status"] == "paused" and not paused["should_continue"]
    assert "?" in paused["message"] and mgr.state.awaiting_user
    assert mgr.state.paused_reason.startswith("stuck")


def test_a_tool_call_resets_the_idle_streak(hermes_home):
    mgr = goals.GoalManager(SID)
    mgr.set("close the frame gap")
    reply = "Still thinking."
    _turn(mgr, reply, tools=False)
    assert "did nothing" in _turn(mgr, reply, tools=False)["continuation_prompt"]
    reset = _turn(mgr, "ran the probe", tools=True)
    assert "did nothing" not in reset["continuation_prompt"]
    for _ in range(3):
        assert _turn(mgr, reply, tools=False)["should_continue"]
    assert mgr.state.status == "active"


def test_user_only_decision_still_pauses_with_the_question(hermes_home):
    mgr = goals.GoalManager(SID)
    mgr.set("close the frame gap")
    d = _turn(mgr, "Shall I force-push main?", tools=False, verdict="blocked", reason="needs approval",
              extras={"user_decision_required": True, "other_work_remains": False,
                      "question": "Force-push main?", "default": ""})
    assert d["status"] == "paused" and "Force-push main?" in d["message"]


def test_off_step_turn_is_called_out_citing_the_current_step(hermes_home):
    mgr = goals.GoalManager(SID)
    mgr.set("close the frame gap")
    mgr.add_step("Ceilings: write rca/ceilings.txt")
    d = _turn(mgr, "Built the event-wait fix.", tools=True,
              extras={"user_decision_required": False, "other_work_remains": True, "question": "",
                      "default": "", "on_current_step": False})
    assert "outside step 1" in d["continuation_prompt"] and "rca/ceilings.txt" in d["continuation_prompt"]
    on = _turn(mgr, "Probe (a) built.", tools=True,
               extras={"user_decision_required": False, "other_work_remains": True, "question": "",
                       "default": "", "on_current_step": True})
    assert "outside step" not in on["continuation_prompt"]


def test_judge_prompt_asks_for_on_current_step():
    assert "on_current_step" in goals.judge_system_prompt("evidence")
