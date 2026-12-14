"""A goal set while a turn runs must survive the ending turn's judge writing the old goal back."""

from __future__ import annotations

from unittest.mock import patch

import pytest

from hermes_cli import goals
from hermes_cli.goals import GoalManager, load_goal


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


def _set_new_goal_during_judge(session_id, text):
    """A judge double that runs the user's /goal <text> from another manager while it is 'thinking'."""
    def judge(*_a, **_k):
        GoalManager(session_id=session_id).set(text, max_turns=5)
        return ("continue", "keep going", False, None, False)
    return judge


@pytest.mark.parametrize("verdict", ["continue", "done", "blocked"])
def test_judge_of_the_ending_turn_does_not_overwrite_a_goal_set_while_it_ran(hermes_home, verdict):
    old = GoalManager(session_id="race")
    old.set("old goal", max_turns=5)

    def judge(*_a, **_k):
        GoalManager(session_id="race").set("new goal", max_turns=5)
        return (verdict, "because", False, None, False)

    with patch.object(goals, "judge_goal", judge):
        decision = old.evaluate_after_turn("did old things")

    stored = load_goal("race")
    assert stored.goal == "new goal"
    assert stored.status == "active"
    assert stored.turns_used == 0
    assert stored.last_verdict is None
    # The old goal's verdict drives nothing: no continuation, no "goal achieved" notice.
    assert decision["should_continue"] is False
    assert decision["continuation_prompt"] is None
    assert decision["verdict"] == "superseded"


def test_gate_failure_of_the_ending_turn_does_not_overwrite_a_new_goal(hermes_home):
    old = GoalManager(session_id="race-gate")
    old.set("old goal", max_turns=5)
    old.add_gate("false")
    real_check = old._check_gates

    def check():
        GoalManager(session_id="race-gate").set("new goal", max_turns=5)
        return real_check()

    with patch.object(old, "_check_gates", check):
        decision = old.evaluate_after_turn("did old things")

    assert load_goal("race-gate").goal == "new goal"
    assert load_goal("race-gate").turns_used == 0
    assert decision["should_continue"] is False


def test_clear_while_the_judge_runs_is_not_undone(hermes_home):
    old = GoalManager(session_id="race-clear")
    old.set("old goal", max_turns=5)

    def judge(*_a, **_k):
        GoalManager(session_id="race-clear").clear()
        return ("continue", "x", False, None, False)

    with patch.object(goals, "judge_goal", judge):
        decision = old.evaluate_after_turn("r")

    assert load_goal("race-clear").status == "cleared"
    assert decision["should_continue"] is False


def test_same_goal_still_judged_normally(hermes_home):
    mgr = GoalManager(session_id="plain")
    mgr.set("g", max_turns=5)
    with patch.object(goals, "judge_goal", return_value=("continue", "more", False, None, False)):
        decision = mgr.evaluate_after_turn("r")
    assert decision["should_continue"] is True
    assert load_goal("plain").turns_used == 1


def test_set_after_turn_flag_round_trips_and_resets_on_a_new_goal(hermes_home):
    mgr = GoalManager(session_id="flag")
    mgr.set("g", max_turns=5, start_after_turn=True)
    assert load_goal("flag").start_after_turn is True
    assert mgr.take_start_after_turn() is True
    assert load_goal("flag").start_after_turn is False
    assert mgr.take_start_after_turn() is False


# ── gateway: /goal <text> while a turn runs ───────────────────────────────────────────

import asyncio
from types import SimpleNamespace


class _Agent:
    def __init__(self):
        self.steers = []
        self.tickets = []
        self.read = set()

    def steer(self, text, authorship=None, ticket=None, **_):
        self.steers.append((text, authorship))
        self.tickets.append(ticket)
        return True

    def deliver(self):
        """The turn's next tool result reads the buffered steers."""
        self.read.update(t for t in self.tickets if t is not None)

    def withdraw_steer(self, ticket):
        return ticket not in self.read


def _runner(monkeypatch, agent, session_id):
    from gateway.run_busy import GatewayBusySessionMixin
    from gateway.run_goals import GatewayGoalsMixin
    from gateway.slash_commands_goals import GatewayGoalCommandsMixin

    class Runner(GatewayBusySessionMixin, GatewayGoalCommandsMixin, GatewayGoalsMixin):
        pass

    runner = object.__new__(Runner)
    mgr = GoalManager(session_id=session_id)

    async def manager(event):
        return mgr, None

    async def execute(fn, *args):
        return fn(*args)
    runner._get_goal_manager_for_event = manager
    runner._run_in_executor_with_context = execute
    runner._adapter_and_key_for = lambda event: (None, None)
    runner._resume_caller_is_admin = lambda source: True
    runner._peek_session_state = lambda key: SimpleNamespace(turn=SimpleNamespace(agent=agent))
    runner._steer_active_subagents = lambda *a, **k: 0
    runner.enqueued = []
    runner._enqueue_goal_turn = lambda event, text, **kw: runner.enqueued.append(text)
    return runner, mgr


def _busy(runner, arg):
    event = SimpleNamespace(get_command_args=lambda: arg, source=None)
    return asyncio.run(runner._busy_goal_command(event, "key", None))


def test_set_while_a_turn_runs_is_accepted_not_refused(hermes_home, monkeypatch):
    from agent.i18n import t
    agent = _Agent()
    runner, mgr = _runner(monkeypatch, agent, "mid")
    mgr.set("old goal", max_turns=5)
    out = _busy(runner, "ship the release")
    assert out != t("gateway.busy.reject_goal")
    stored = load_goal("mid")
    assert stored.goal == "ship the release" and stored.status == "active"
    assert stored.start_after_turn is True
    assert stored.plan == []  # a new goal starts with no steps
    assert "replaced the previous goal" in out and "old goal" in out
    assert "ends" in out  # tells the user it starts after the turn


def test_set_while_a_turn_runs_steers_as_hermes_and_starts_nothing_yet(hermes_home, monkeypatch):
    from agent.authorship import BY_HERMES, GOAL
    agent = _Agent()
    runner, _mgr = _runner(monkeypatch, agent, "mid2")
    _busy(runner, "ship the release")
    assert len(agent.steers) == 1
    text, authorship = agent.steers[0]
    assert "ship the release" in text
    assert authorship["by"] == BY_HERMES and authorship["kind"] == GOAL
    assert runner.enqueued == []  # no kickoff turn racing the running one; the turn's end starts it


def test_goal_verbs_work_mid_run(hermes_home, monkeypatch):
    agent = _Agent()
    runner, mgr = _runner(monkeypatch, agent, "mid3")
    mgr.set("g", max_turns=5)
    assert "Step 1 added" in _busy(runner, "step add write the tests")
    assert "Gate added" in _busy(runner, "gate add true")
    assert "Edits to src/** are allowed" in _busy(runner, "allow path src/**")
    stored = load_goal("mid3")
    assert [s.text for s in stored.plan] == ["write the tests"]
    assert [g.command for g in stored.gates] == ["true"]
    assert agent.steers == [] and stored.start_after_turn is False


def _hooks_runner(monkeypatch, session_id, judged):
    runner, mgr = _runner(monkeypatch, _Agent(), session_id)

    async def warm(label):
        return None

    async def manager(session_entry, label, module, load):
        return GoalManager(session_id=session_id)
    runner._warm_goals_session_db = warm
    runner._post_turn_manager = manager
    runner.started = []

    async def enqueue(source, prompt):
        runner.started.append(prompt)
        return True
    runner._enqueue_goal_continuation = enqueue

    async def notice(*a, **k):
        return None
    runner._defer_goal_status_notice_after_delivery = notice
    real = GoalManager.evaluate_after_turn
    monkeypatch.setattr(GoalManager, "evaluate_after_turn", lambda self, *a, **k: (judged.append(1), real(self, *a, **k))[1])
    return runner, mgr


def test_ending_turn_starts_the_mid_run_goal_once_and_does_not_judge_it(hermes_home, monkeypatch):
    judged = []
    runner, mgr = _hooks_runner(monkeypatch, "mid4", judged)
    mgr.set("old goal", max_turns=5)
    _busy(runner, "new goal text")
    entry = SimpleNamespace(session_id="mid4")
    for _ in range(2):  # the second turn end finds nothing left to start
        asyncio.run(runner._post_turn_goal_start(session_entry=entry, source=object(), final_response="done old",
                                                 run_generation=None))
    assert judged == []
    assert len(runner.started) == 1
    assert "new goal text" in runner.started[0]
    assert load_goal("mid4").start_after_turn is False
    assert load_goal("mid4").turns_used == 0


@pytest.mark.parametrize("replacement", ["new goal", None])
def test_a_goal_replaced_between_the_check_and_the_write_is_not_overwritten(hermes_home, replacement):
    """The window inside ``_save``: the goal is checked, another writer replaces (or clears) it, then the write
    lands. The check and the write are one conditional statement, so the late write changes nothing."""
    old = GoalManager(session_id="window")
    old.set("old goal", max_turns=5)
    old._evaluating = old._state
    real_refresh, fired = old._refresh_shared, []

    def refresh_then_race():
        real_refresh()
        if not fired:
            fired.append(True)
            other = GoalManager(session_id="window")
            if replacement:
                other.set(replacement, max_turns=5)
            else:
                other.clear()
    old._refresh_shared = refresh_then_race
    old._state.turns_used = 3
    with pytest.raises(goals._GoalSuperseded):
        old._save()
    stored = load_goal("window")
    assert fired
    assert stored.turns_used == 0
    assert (stored.goal, stored.status) == (("new goal", "active") if replacement else ("old goal", "cleared"))


# ── the ending turn already acted on the goal (the steer reached it) ──────────────────

def _goal_hooks(monkeypatch, session_id, verdict, agent):
    """A runner whose turn-end hooks run for real: the judge answers ``verdict`` for the turn's reply."""
    runner, mgr = _hooks_runner(monkeypatch, session_id, [])
    runner._peek_session_state = lambda key: SimpleNamespace(turn=SimpleNamespace(agent=agent))
    runner.judged_replies = []

    def judge(goal, reply, **_k):
        runner.judged_replies.append((goal, reply))
        return (verdict, "the reply says so", False, None, False)
    monkeypatch.setattr(goals, "judge_goal", judge)
    runner.notices = []

    async def notice(source, message, **_k):
        runner.notices.append(message)
    runner._defer_goal_status_notice_after_delivery = notice
    runner._turn_failed = staticmethod(lambda: False)

    async def run(final):
        entry = SimpleNamespace(session_id=session_id)
        started = await runner._post_turn_goal_start(
            session_entry=entry, source=object(), final_response=final, run_generation=None)
        if final.strip() and not started:
            await runner._post_turn_goal_continuation(
                session_entry=entry, source=object(), final_response=final, run_generation=None)
    runner.end_turn = lambda final: asyncio.run(run(final))
    return runner, mgr


def test_steer_delivered_and_work_done_is_judged_done_with_no_kickoff(hermes_home, monkeypatch):
    agent = _Agent()
    runner, mgr = _goal_hooks(monkeypatch, "d1", "done", agent)
    mgr.set("answer BRAVO", max_turns=5)
    _busy(runner, "answer BRAVO")
    agent.deliver()
    runner.end_turn("BRAVO")
    assert runner.started == []  # nothing repeats the work
    assert runner.judged_replies == [("answer BRAVO", "BRAVO")]
    assert load_goal("d1").status == "done"
    assert any("Goal achieved" in m for m in runner.notices)


def test_steer_delivered_and_work_partial_starts_one_continuation(hermes_home, monkeypatch):
    agent = _Agent()
    runner, _mgr = _goal_hooks(monkeypatch, "d2", "continue", agent)
    _busy(runner, "write the report")
    agent.deliver()
    runner.end_turn("outline written")
    assert len(runner.started) == 1
    assert runner.started[0].startswith("[Continuing toward your standing goal]")
    assert load_goal("d2").start_after_turn is False
    assert load_goal("d2").status == "active"


def test_steer_not_delivered_starts_one_kickoff_and_does_not_judge(hermes_home, monkeypatch):
    agent = _Agent()  # the turn ended before its next tool result: nothing read the steer
    runner, _mgr = _goal_hooks(monkeypatch, "d3", "done", agent)
    _busy(runner, "answer BRAVO")
    runner.end_turn("old answer")
    assert runner.judged_replies == []
    assert runner.started == ["answer BRAVO"]
    assert agent.tickets[0] is not None
    assert agent.withdraw_steer(agent.tickets[0]) is True  # the unread note is withdrawn, not left for a later turn


def test_old_goal_verdict_is_dropped_when_the_goal_is_replaced_during_the_judge(hermes_home, monkeypatch):
    agent = _Agent()
    runner, _mgr = _goal_hooks(monkeypatch, "d4", "done", agent)
    _busy(runner, "first goal")
    agent.deliver()

    def judge(goal, reply, **_k):
        GoalManager(session_id="d4").set("second goal", max_turns=5)  # /goal again while the judge runs
        return ("done", "x", False, None, False)
    monkeypatch.setattr(goals, "judge_goal", judge)
    runner.end_turn("did the first")
    stored = load_goal("d4")
    assert stored.goal == "second goal" and stored.status == "active" and stored.turns_used == 0
    assert runner.started == []
