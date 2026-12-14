"""A goal's progress is judged from data the gateway has, never from "a tool was called" or "a notify job runs".

Relift on t97 (2026-12-14): a judge WAIT at 13:48Z parked the goal on ``stallwatch.sh``, a watcher started
with notify_on_complete that never exits. For 3.5 hours every evaluation returned at ``is_waiting()``: no judge,
no stuck count, no step-artifact check (step 1's ``ceilings.txt`` sat on disk, the step stayed open). The agent
kept starting ``sleep 900`` with notify; each completion woke it, it said "No new measurement to report" and
started another sleep. A sleep start is a tool call, so even an unparked goal never counted those turns idle.
"""

from __future__ import annotations

import logging
from unittest.mock import patch

import pytest

from hermes_cli import goals

SID = "sid-progress"
STEP = "Ceilings: write rca/ceilings.txt"


def _job(sid, cmd, *, output=0, running=True, notify=True):
    return {"session_id": sid, "pid": 100 + len(sid), "command": cmd, "status": "running" if running else "exited",
            "started_at_unix": 1000.0, "notify_on_complete": notify, "output_chars": output,
            **({} if running else {"exit_code": 0})}


class World:
    """The data a turn leaves behind, as the gateway reads it."""

    def __init__(self):
        self.jobs: dict[str, dict] = {}
        self.files = 0          # created-paths entries of the chat
        self.file_writes = 0    # file-tool writes in the transcript
        self.delegations = (0, 0)
        self.by_user = False
        self.tools = True
        self.artifacts: dict[str, float] = {}

    def start(self, sid, cmd, **kw):
        self.jobs[sid] = _job(sid, cmd, **kw)

    def exit(self, sid, *, output=None):
        job = self.jobs[sid]
        job.update(status="exited", exit_code=0)
        if output is not None:
            job["output_chars"] = output

    def running(self):
        return [dict(j) for j in self.jobs.values() if j["status"] == "running"]


@pytest.fixture
def hermes_home(tmp_path, monkeypatch):
    home = tmp_path / ".hermes"
    home.mkdir()
    monkeypatch.setenv("HERMES_HOME", str(home))
    goals._DB_CACHE.clear()
    yield home
    goals._DB_CACHE.clear()


def _turn(mgr, world, reply, *, verdict="continue", reason="ceilings.txt is not written yet", extras=None):
    judged = (verdict, reason, False, extras, False)

    def mtime(path, _task):
        return world.artifacts.get(path)

    with patch.object(goals, "judge_goal", return_value=judged) as judge, \
            patch.object(goals, "_turn_used_tools", return_value=world.tools), \
            patch.object(goals, "_turn_facts", side_effect=lambda sid, since: {
                "by_user": world.by_user, "file_writes": world.file_writes}), \
            patch.object(goals, "_chat_files_since", side_effect=lambda sid, since: world.files), \
            patch.object(goals, "_delegation_counts", side_effect=lambda sid: world.delegations), \
            patch.object(goals, "_own_job_outputs", side_effect=lambda sid: {
                j["session_id"]: dict(j) for j in world.jobs.values()}), \
            patch.object(goals, "_session_waiting", side_effect=lambda s: world.jobs.get(s, {}).get("status") == "running"), \
            patch.object(goals, "_artifact_mtime", side_effect=mtime), \
            patch.object(goals, "count_active_delegations", return_value=0):
        decision = mgr.evaluate_after_turn(reply, user_initiated=True, background_processes=world.running(),
                                           active_delegations=0)
    decision["_judged"] = judge.called
    decision["_judge_kwargs"] = judge.call_args.kwargs if judge.called else {}
    return decision


def _goal(world=None):
    mgr = goals.GoalManager(SID)
    mgr.set("close the frame gap")
    mgr.add_step(STEP, done_when="/w/rca/ceilings.txt")
    return mgr


# --- the sleep loop: a wait that ends with nothing changed is no work ----------------------------------------

def test_relift_sleep_loop_escalates_by_the_second_empty_wake_then_pauses_with_a_question(hermes_home):
    world = World()
    mgr = _goal()
    world.start("proc_s1", "sleep 900")
    first = _turn(mgr, world, "Waiting 15 minutes for a quiet PC.")
    assert not first["should_continue"] and mgr.state.waiting_on_session == "proc_s1", first

    # Wake 1: the sleep exited with no output and nothing changed; the agent starts the next identical sleep.
    world.exit("proc_s1")
    world.start("proc_s2", "sleep 900")
    wake1 = _turn(mgr, world, "No new measurement to report.")
    assert wake1["should_continue"], wake1
    assert mgr.state.waiting_on_session is None          # an empty wait does not let the next sleep park
    assert "no output" in wake1["continuation_prompt"]

    # Wake 2: same again; the continuation is the escalation, with the data and the current step.
    world.exit("proc_s2")
    world.start("proc_s3", "sleep 900")
    wake2 = _turn(mgr, world, "Stage 1 remains verified; stage 2 has not started.")
    prompt = wake2["continuation_prompt"]
    assert wake2["should_continue"] and "changed nothing" in prompt, prompt
    assert "no file" in prompt and "step 1" in prompt and "rca/ceilings.txt" in prompt
    assert mgr.state.waiting_on_session is None

    # The escalated turns still change nothing: the goal pauses with a question the user's answer resumes.
    decisions = []
    for i in range(4, 10):
        world.exit(f"proc_s{i - 1}")
        world.start(f"proc_s{i}", "sleep 900")
        decisions.append(_turn(mgr, world, "No new measurement to report."))
        if mgr.state.status == "paused":
            break
    paused = decisions[-1]
    assert paused["status"] == "paused" and "?" in paused["message"] and mgr.state.awaiting_user, paused
    assert len(decisions) <= goals.DEFAULT_STUCK_TURNS


def test_a_real_long_job_with_output_parks_again_with_no_cap(hermes_home):
    world = World()
    mgr = _goal()
    world.start("proc_b1", "ninja && run-probe")
    assert not _turn(mgr, world, "Started the build and probe.")["should_continue"]
    # Hours pass; the user chats meanwhile (their turns are not the agent idling).
    world.by_user = True
    for _ in range(10):
        d = _turn(mgr, world, "It is still running.")
        assert not d["should_continue"] and mgr.state.waiting_on_session == "proc_b1", d
    world.by_user = False
    # It exits having printed its results; the agent starts the next run, which parks again.
    world.exit("proc_b1", output=4096)
    world.start("proc_b2", "ninja && run-probe")
    again = _turn(mgr, world, "Run 1 done, started run 2.")
    assert not again["should_continue"] and mgr.state.waiting_on_session == "proc_b2", again
    assert mgr.state.idle_streak == 0 and mgr.state.status == "active"


def test_a_wake_that_wrote_a_file_counts_as_progress(hermes_home):
    world = World()
    mgr = _goal()
    world.start("proc_s1", "sleep 900")
    _turn(mgr, world, "Waiting.")
    world.exit("proc_s1")
    world.file_writes = 1
    world.start("proc_r1", "bash probe.sh")
    d = _turn(mgr, world, "Wrote the probe; running it.")
    assert not d["should_continue"] and mgr.state.waiting_on_session == "proc_r1", d


# --- parked on a watcher that never exits --------------------------------------------------------------------

def test_watcher_parks_but_the_agents_own_empty_turns_end_the_park_and_escalate(hermes_home):
    world = World()
    mgr = _goal()
    world.start("proc_watch", "~/.cache/relift/stallwatch.sh")
    assert not _turn(mgr, world, "stallwatch is running.", verdict="wait", reason="waiting on stallwatch",
                     extras={"session_id": "proc_watch"})["should_continue"]
    assert mgr.state.waiting_on_session == "proc_watch"
    # The agent's own sleeps wake it; nothing changes and the watcher prints nothing new.
    world.start("proc_s1", "sleep 900")
    world.exit("proc_s1")
    d1 = _turn(mgr, world, "No new measurement to report.")
    assert d1["_judged"] and d1["should_continue"] and mgr.state.waiting_on_session is None, d1
    world.start("proc_s2", "sleep 900")
    world.exit("proc_s2")
    d2 = _turn(mgr, world, "No new measurement to report.")
    assert "changed nothing" in d2["continuation_prompt"], d2
    assert mgr.state.waiting_on_session is None  # the watcher does not hold the goal again


def test_agent_works_beside_a_watcher_turns_are_judged_and_artifacts_advance_steps(hermes_home):
    world = World()
    mgr = _goal()
    mgr.add_step("Design: write rca/design.md", done_when="/w/rca/design.md")
    world.start("proc_watch", "~/.cache/relift/stallwatch.sh")
    _turn(mgr, world, "stallwatch is running.", verdict="wait", reason="waiting on stallwatch",
          extras={"session_id": "proc_watch"})
    assert mgr.state.waiting_on_session == "proc_watch"
    # The agent writes ceilings.txt while the watcher runs: the turn is judged and the step closes.
    world.file_writes = 1
    world.artifacts["/w/rca/ceilings.txt"] = 9e9
    d = _turn(mgr, world, "Wrote rca/ceilings.txt.")
    assert d["_judged"], d
    assert mgr.state.step(1).status == "done"
    # Then turns that change nothing: the streak counts and escalates, watcher or not.
    world.file_writes = 0
    for _ in range(3):
        last = _turn(mgr, world, "Waiting for stallwatch.")
    assert "changed nothing" in (last["continuation_prompt"] or "") or mgr.state.status == "paused", last


def test_a_watcher_printing_new_output_keeps_the_park_on_user_turns(hermes_home):
    world = World()
    mgr = _goal()
    world.start("proc_watch", "watcher.sh", output=10)
    _turn(mgr, world, "Watching.", verdict="wait", reason="w", extras={"session_id": "proc_watch"})
    world.by_user = True
    for n in range(3):
        world.jobs["proc_watch"]["output_chars"] += 100
        d = _turn(mgr, world, "ok")
        assert not d["should_continue"] and not d["_judged"] and mgr.state.waiting_on_session == "proc_watch", n


# --- step artifacts are checked on every evaluation, parked or not -------------------------------------------

def test_step_artifact_is_checked_while_the_goal_is_parked(hermes_home):
    world = World()
    mgr = _goal()
    world.start("proc_b1", "long-run.sh")
    _turn(mgr, world, "Started.")
    assert mgr.state.waiting_on_session == "proc_b1"
    world.by_user = True
    world.artifacts["/w/rca/ceilings.txt"] = 9e9
    d = _turn(mgr, world, "any news?")
    assert d["verdict"] == "waiting", d
    assert mgr.state.step(1).status == "done"


def test_an_unreadable_step_artifact_logs_a_warning_with_the_reason(hermes_home, caplog):
    mgr = _goal()
    with patch.object(goals, "_artifact_mtime", side_effect=OSError("device upstairs-pc offline")), \
            caplog.at_level(logging.WARNING, logger="hermes_cli.goals"):
        mgr.check_step_artifacts()
    assert any(r.levelno == logging.WARNING and "upstairs-pc offline" in r.getMessage() for r in caplog.records)


# --- the judge sees the facts --------------------------------------------------------------------------------

def test_judge_prompt_gets_the_progress_facts(hermes_home):
    world = World()
    mgr = _goal()
    world.start("proc_s1", "sleep 900")
    _turn(mgr, world, "Waiting.")
    world.exit("proc_s1")
    d = _turn(mgr, world, "No new measurement to report.")
    block = d["_judge_kwargs"].get("progress_block", "")
    assert "no file" in block and "sleep 900" in block and "no output" in block, block


def test_judge_prompt_places_the_progress_block():
    with patch("agent.auxiliary_client.call_llm") as call:
        call.return_value.choices = [type("C", (), {"message": type("M", (), {"content": '{"done": false, "reason": "x"}'})()})()]
        goals.judge_goal("g", "reply", progress_block="Progress data: none.")
    prompt = call.call_args.kwargs["messages"][1]["content"]
    assert "Progress data: none." in prompt


# --- the data readers read real stores -----------------------------------------------------------------------

def test_turn_facts_reads_file_writes_and_who_started_the_turn(tmp_path, monkeypatch):
    from persistence_assembly import open_persistence, profile_scope
    from tests.fixtures.storage_seed import seed_messages, seed_session

    monkeypatch.setenv("HERMES_HOME", str(tmp_path))
    goals._DB_CACHE.clear()
    db = open_persistence(profile_scope(home=tmp_path), eager=True)
    goals._DB_CACHE[str(tmp_path)] = db
    try:
        seed_session(db, SID, "gui")
        call = {"id": "c1", "type": "function", "function": {"name": "write_file", "arguments": "{}"}}
        seed_messages(db, SID, {"role": "user", "content": "go"},
                      {"role": "assistant", "content": "", "tool_calls": [call]},
                      {"role": "tool", "content": "ok", "tool_call_id": "c1"},
                      {"role": "assistant", "content": "done"})
        facts = goals._turn_facts(SID, 0.0)
        assert facts["by_user"] is True and facts["file_writes"] == 1, facts
        notice = {"role": "user", "content": "[process proc_s1 exited]",
                  "display_metadata": {"authorship": {"by": "hermes", "kind": "process_notice"}}}
        seed_messages(db, SID, notice, {"role": "assistant", "content": "No new measurement to report."})
        facts = goals._turn_facts(SID, 0.0)
        assert facts["by_user"] is False, facts
        assert goals._turn_facts(SID, 9e12)["file_writes"] == 0
    finally:
        goals._DB_CACHE.clear()
        db.close()


def test_own_job_outputs_reads_every_char_a_job_printed():
    import time

    from tools.process_registry import ProcessRegistry, ProcessSession

    registry = ProcessRegistry()
    job = ProcessSession(id="proc_out", command="probe.sh", task_id=SID, started_at=time.time(), max_output_chars=8)
    job.append_output("x" * 20)  # more than the rolling tail keeps
    job.exited, job.exit_code = True, 0
    registry._finished[job.id] = job
    with patch("tools.process_registry.process_registry", registry):
        listed = goals._own_job_outputs(SID)
    assert listed["proc_out"]["output_chars"] == 20 and listed["proc_out"]["status"] == "exited"


def test_chat_files_since_counts_created_paths_entries(hermes_home):
    import json

    store = hermes_home / "created_paths"
    store.mkdir()
    (store / f"{SID}.json").write_text(json.dumps({"chat": SID, "entries": [
        {"path": "/w/a", "time": 100.0, "source": "file_tool", "tool": "write_file"},
        {"path": "/w/b", "time": 300.0, "source": "file_tool", "tool": "write_file"}]}))
    assert goals._chat_files_since(SID, 50.0) == 2
    assert goals._chat_files_since(SID, 200.0) == 1
    assert goals._chat_files_since(SID, 400.0) == 0
