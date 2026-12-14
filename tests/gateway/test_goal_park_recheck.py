"""A goal parked on a job is re-checked from data by the gateway, without waiting for a wake.

t98 live check: the agent started a never-exiting, silent notify watcher (``tail -f /dev/null``), ended its
turn, and the goal stayed parked at turn 1 forever. Progress is read at an evaluation and nothing triggers
one while the job prints nothing (relift's original failure: parked on stallwatch.sh for 3.5 h).

The goal-resume watcher already scans every active goal each tick. For a goal parked on a job it now also
reads the job's progress data: output the chat's jobs printed, files the chat created, plan steps' artifacts,
subagents. A park that showed nothing across two looks of an idle session is handed to one Hermes-authored
evaluation through the normal FIFO wake; the evaluation ends the park and the no-progress escalation runs.
A job that keeps printing or writing keeps the park with no limit.
"""

from __future__ import annotations

import asyncio
import threading
import time
from unittest.mock import patch

import pytest

from gateway.run import GatewayRunner
from hermes_cli import goals
from tests.gateway.test_goal_resume_after_restart import KEY, SID, _runner, goal_env
from tests.gateway.test_resume_tail_cold import _LoopSteps

JOB = "proc_watch"
TICK = 15.0


class World:
    """The data a parked goal leaves behind, as the gateway reads it."""

    def __init__(self):
        self.jobs = {JOB: {"session_id": JOB, "command": "tail -f /dev/null", "status": "running",
                           "output_chars": 0, "notify_on_complete": True}}
        self.files = 0
        self.work = (0, 0)   # (cpu_ms, write_bytes) of the parked job's process tree
        self.artifacts: dict[str, float] = {}
        self.by_user = False
        self.threads: list[int] = []

    def patches(self):
        def work(_sid, _chat=""):
            self.threads.append(threading.get_ident())
            return self.work

        def files(_sid, _since):
            self.threads.append(threading.get_ident())
            return self.files

        return (
            patch.object(goals, "_own_job_outputs", side_effect=lambda sid: {k: dict(v) for k, v in self.jobs.items()}),
            patch.object(goals, "_chat_files_since", side_effect=files),
            patch.object(goals, "_job_work", side_effect=work),
            patch.object(goals, "_turn_facts", side_effect=lambda sid, since: {"by_user": self.by_user, "file_writes": 0}),
            patch.object(goals, "_turn_used_tools", return_value=False),
            patch.object(goals, "_delegation_counts", return_value=(0, 0)),
            patch.object(goals, "count_active_delegations", return_value=0),
            patch.object(goals, "_session_waiting", side_effect=lambda s: self.jobs.get(s, {}).get("status") == "running"),
            patch.object(goals, "_artifact_mtime", side_effect=lambda path, _task: self.artifacts.get(path)),
        )


@pytest.fixture
def world():
    w = World()
    stack = w.patches()
    for p in stack:
        p.start()
    yield w
    for p in stack:
        p.stop()


def _park(plan_artifact=None):
    mgr = goals.GoalManager(SID)
    mgr.set("watch the stall")
    if plan_artifact:
        mgr.add_step("Ceilings", done_when=plan_artifact)
    mgr.wait_on_session(JOB, reason="your background process is running (tail -f /dev/null)")
    state = mgr.state
    state.turns_used, state.last_turn_at, state.created_at = 1, time.time() - 120, time.time() - 130
    state.job_outputs, state.progress_mark = {JOB: [0, False]}, state.created_at
    goals.save_goal(SID, state)
    return goals.GoalManager(SID)


def _tick(runner, tried, clock):
    clock[0] += TICK
    return asyncio.run(GatewayRunner._goal_resume_fire_one(
        runner, SID, goals.load_goal(SID), clock[0], tried))


def test_silent_never_exiting_watcher_gets_one_evaluation_then_the_escalation(goal_env, world):
    mgr = _park()
    runner, tried, clock = _runner(), {}, [time.time()]
    assert [_tick(runner, tried, clock) for _ in range(2)] == [False, True]
    assert len(runner.adapter.fifo) == 1
    assert "watch the stall" in runner.adapter.fifo[0][1]
    # Exactly once: later scans of the same parked state queue nothing.
    assert [_tick(runner, tried, clock) for _ in range(20)] == [False] * 20
    assert len(runner.adapter.fifo) == 1

    # The Hermes-authored turn ends; its evaluation ends the park and counts the wait as empty.
    with patch.object(goals, "judge_goal", return_value=("continue", "no stall seen yet", False, None, False)):
        first = mgr.evaluate_after_turn("Watching.", background_processes=[dict(world.jobs[JOB])])
        assert first["should_continue"] and not mgr.is_waiting()
        assert mgr.state.empty_waits == 1
        # The job still runs and still prints nothing: it never holds the goal again, so the idle turns
        # that follow reach the escalation.
        second = mgr.evaluate_after_turn("Still watching.", background_processes=[dict(world.jobs[JOB])])
    assert second["should_continue"] and not mgr.is_waiting()
    assert mgr._escalating(mgr.state) and "changed nothing" in second["continuation_prompt"]


def test_job_printing_every_30_seconds_keeps_the_park_with_no_extra_evaluation(goal_env, world):
    _park()
    runner, tried, clock = _runner(), {}, [time.time()]
    for i in range(1, 2001):  # ~8 simulated hours
        if i % 2 == 0:
            world.jobs[JOB]["output_chars"] += 40
        assert _tick(runner, tried, clock) is False
    assert runner.adapter.fifo == []
    assert goals.load_goal(SID).waiting_on_session == JOB


def test_silent_job_burning_cpu_keeps_the_park_however_long(goal_env, world):
    """A recording that writes its trace only when it exits: no output, no file, but its tree works."""
    _park()
    runner, tried, clock = _runner(), {}, [time.time()]
    for _ in range(2000):
        world.work = (world.work[0] + 1500, world.work[1])   # 10% of a core over a 15 s tick
        assert _tick(runner, tried, clock) is False
    assert runner.adapter.fifo == []
    assert goals.load_goal(SID).waiting_on_session == JOB


def test_silent_job_writing_bytes_keeps_the_park(goal_env, world):
    _park()
    runner, tried, clock = _runner(), {}, [time.time()]
    for _ in range(200):
        world.work = (world.work[0], world.work[1] + 1024 * 1024)
        assert _tick(runner, tried, clock) is False
    assert runner.adapter.fifo == []


def test_idle_job_noise_does_not_hold_the_park(goal_env, world):
    """An idle watcher loop's forks and a log flush stay under the noise floor."""
    _park()
    runner, tried, clock = _runner(), {}, [time.time()]
    results = []
    for _ in range(2):
        world.work = (world.work[0] + 40, world.work[1] + 4096)
        results.append(_tick(runner, tried, clock))
    assert results == [False, True]


def test_a_busy_job_that_goes_idle_is_woken_two_looks_after_it_stops(goal_env, world):
    _park()
    runner, tried, clock = _runner(), {}, [time.time()]
    for _ in range(50):
        world.work = (world.work[0] + 1500, 0)
        assert _tick(runner, tried, clock) is False
    assert [_tick(runner, tried, clock) for _ in range(2)] == [False, True]


def test_file_the_chat_creates_while_parked_keeps_the_park(goal_env, world):
    _park()
    runner, tried, clock = _runner(), {}, [time.time()]
    for i in range(1, 41):
        if i % 2 == 0:
            world.files += 1
        assert _tick(runner, tried, clock) is False
    assert runner.adapter.fifo == []


def test_step_artifact_appearing_while_parked_is_noticed_without_a_wake(goal_env, world):
    artifact = "/w/rca/ceilings.txt"
    _park(plan_artifact=artifact)
    runner, tried, clock = _runner(), {}, [time.time()]
    assert _tick(runner, tried, clock) is False   # one silent look
    world.artifacts[artifact] = time.time() + 1e6
    assert _tick(runner, tried, clock) is False   # the step closes; that is progress, not silence
    assert goals.load_goal(SID).step(1).status == "done"
    assert goals.load_goal(SID).waiting_on_session == JOB
    assert runner.adapter.fifo == []
    # The artifact was progress once; silence after it is silence again.
    assert [_tick(runner, tried, clock) for _ in range(2)] == [False, True]


def test_busy_session_never_counts_a_look(goal_env, world):
    _park()
    runner, tried, clock = _runner(running=True), {}, [time.time()]
    assert [_tick(runner, tried, clock) for _ in range(10)] == [False] * 10
    runner = _runner()
    assert [_tick(runner, tried, clock) for _ in range(2)] == [False, True]


def test_parks_that_end_on_their_own_are_left_alone(goal_env, world):
    mgr = goals.GoalManager(SID)
    mgr.set("count to five")
    mgr.wait_for_seconds(600, "backoff")
    state = goals.load_goal(SID)
    state.last_turn_at = time.time() - 120
    goals.save_goal(SID, state)
    runner, tried, clock = _runner(), {}, [time.time()]
    assert [_tick(runner, tried, clock) for _ in range(6)] == [False] * 6
    assert runner.adapter.fifo == []


def test_the_re_check_reads_nothing_on_the_event_loop(goal_env, world, monkeypatch):
    _park()
    runner, tried = _runner(), {}
    loop_thread: list[int] = []

    async def offload(fn, *a, **k):
        return await asyncio.get_running_loop().run_in_executor(None, lambda: fn(*a, **k))

    runner._run_in_executor_with_context = offload

    def slow_files(_sid, _since):
        world.threads.append(threading.get_ident())
        end = time.thread_time() + 0.15   # a busy read: on the loop it would show as one long step
        while time.thread_time() < end:
            pass
        return world.files

    async def go():
        loop_thread.append(threading.get_ident())
        for _ in range(2):
            await GatewayRunner._goal_resume_fire_one(runner, SID, goals.load_goal(SID), time.time() + 99, tried)

    steps = _LoopSteps(monkeypatch)
    with patch.object(goals, "_chat_files_since", side_effect=slow_files):
        asyncio.run(go())
    assert world.threads and loop_thread[0] not in world.threads
    assert steps.longest < 0.05, steps.longest
    assert len(runner.adapter.fifo) == 1


def test_a_device_job_is_read_as_the_chat_that_owns_the_goal():
    """t99 live check: the watcher has no session bound, so a device's environment answered from the pod's own
    /proc (no such pid) and a busy job on the sandbox read as unknown, never as moving. The read is made as the
    goal's chat, which is what lets the environment find the device."""
    import subprocess
    import sys
    from types import SimpleNamespace

    from gateway.session_context import scoped_current_session_id, _SESSION_ID
    from tools import process_tree_work as ptw
    from tools.process_registry import process_registry

    class ContextEnv:
        """A device router: bound to the device only while the calling context names the chat."""

        def __init__(self):
            self.seen = []

        def execute(self, command, cwd="", timeout=None, **_):
            self.seen.append(_SESSION_ID.get())
            if _SESSION_ID.get() != SID:
                return {"output": "", "returncode": 0}   # the pod's own /proc, which has no such pid
            done = subprocess.run(["sh", "-c", command], capture_output=True, text=True, timeout=30, check=False)
            return {"output": done.stdout, "returncode": done.returncode}

    proc = subprocess.Popen([sys.executable, "-c", "while True: pass"], start_new_session=True)
    try:
        env = ContextEnv()
        job = SimpleNamespace(pid=proc.pid, exited=False, env_ref=env)
        with patch.object(process_registry, "get", return_value=job):
            assert goals._job_work(JOB) is None                      # no chat: unknown, as before
            first = goals._job_work(JOB, SID)
            time.sleep(1.2)
            second = goals._job_work(JOB, SID)
        assert first is not None and second is not None
        assert ptw.moved(first, second), (first, second)
        assert env.seen[-1] == SID
        with scoped_current_session_id("outer"):
            with patch.object(process_registry, "get", return_value=job):
                goals._job_work(JOB, SID)
            assert _SESSION_ID.get() == "outer"                      # the caller's binding is restored
    finally:
        proc.kill()
        proc.wait()
