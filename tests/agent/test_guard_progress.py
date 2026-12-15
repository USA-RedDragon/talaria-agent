"""Exercise the real turn reset and pre/post guard sequence, without a goal."""
import asyncio
from types import SimpleNamespace

import pytest

from agent.tool_guardrails import ToolCallGuardrailConfig, ToolCallGuardrailController
from agent.turn_context import _reset_per_turn_agent_state
from hermes_cli import goals
from tools import created_paths


@pytest.fixture
def turn(monkeypatch, tmp_path):
    monkeypatch.setenv("HERMES_HOME", str(tmp_path))
    monkeypatch.setattr(goals, "_get_session_db", lambda: None)
    monkeypatch.setattr(goals, "load_goal", lambda sid: None)
    monkeypatch.setattr(goals, "_delegation_counts", lambda sid: (0, 0))
    monkeypatch.setattr(goals, "_own_job_outputs", lambda sid: {})
    ctl = ToolCallGuardrailController(ToolCallGuardrailConfig(hard_stop_enabled=True))
    agent = SimpleNamespace(session_id="guard-progress", api_mode="anthropic_messages", max_iterations=0,
                            _memory_store=None, _compression_warning=None, _tool_guardrails=ctl)
    _reset_per_turn_agent_state(agent)
    return agent


def call(turn, name, args, result, failed=False):
    ctl = turn._tool_guardrails
    assert ctl.before_call(name, args).allows_execution
    decision = ctl.after_call(name, args, result, failed=failed)
    ctl.observe_call(name, args, result, failed=failed)
    assert ctl.halt_decision is None
    return decision


@pytest.mark.parametrize("vary", [False, True])
def test_traced_files_reset_failures_without_goal(turn, tmp_path, vary):
    for i in range(10):
        assert call(turn, "lookup", {"id": i if vary else 1}, "error", True).action == "allow"
        path = tmp_path / f"out-{i}"
        path.write_text("done")
        assert created_paths.record(turn, [{"path": str(path)}], "terminal", source="trace")


def test_job_output_and_exit_reset_identical_reads_off_loop(turn, monkeypatch):
    job = {"status": "running", "output_chars": 0, "session_id": "job"}
    loops = []

    def jobs(sid):
        try:
            loops.append(asyncio.get_running_loop())
        except RuntimeError:
            loops.append(None)
        return {"job": job}

    monkeypatch.setattr(goals, "_own_job_outputs", jobs)

    async def run():
        for i in range(10):
            job["output_chars"] = i
            assert call(turn, "read_file", {}, "same").action == "allow"
        job["status"] = "exited"
        assert call(turn, "read_file", {}, "same").action == "allow"

    asyncio.run(run())
    assert loops and not any(loops)


def test_changed_result_resets_read_and_cycle_but_not_failures(turn):
    for i in range(12):
        # A stable read paired with a changing result must not accumulate a
        # read block, or match a longer cycle when the changed value recurs.
        call(turn, "terminal", {}, str(i % 2))
        call(turn, "read_file", {}, "stable")
    ctl = turn._tool_guardrails
    for i in range(5):
        call(turn, "lookup", {}, str(i), failed=True)
    assert ctl.before_call("lookup", {}).code == "repeated_exact_failure_block"


def test_progress_before_block_consumed_only_once(turn, monkeypatch):
    counts = [0, 0]
    monkeypatch.setattr(goals, "_delegation_counts", lambda sid: tuple(counts))
    ctl = turn._tool_guardrails
    for i in range(3):
        for _ in range(5):
            assert ctl.before_call("lookup", {}).allows_execution
            ctl.after_call("lookup", {}, "error", failed=True)
        if i < 2:
            counts[i] += 1
    assert ctl.before_call("lookup", {}).code == "repeated_exact_failure_block"


def test_step_artifact_resets_cycle_off_loop_without_writing_goal(turn, monkeypatch, tmp_path):
    artifact = tmp_path / "proof"
    state = goals.GoalState(goal="test", plan=[goals.GoalStep(1, "step", done_when=str(artifact))])
    monkeypatch.setattr(goals, "load_goal", lambda sid: goals.GoalState.from_json(state.to_json()))
    saved, checks = [], []
    monkeypatch.setattr(goals, "save_goal", lambda sid, goal: saved.append(goal))

    def mtime(path, sid):
        with pytest.raises(RuntimeError):
            asyncio.get_running_loop()
        checks.append(path)
        return artifact.stat().st_mtime if artifact.exists() else None

    monkeypatch.setattr(goals, "_artifact_mtime", mtime)

    async def run():
        for lap in range(8):
            if lap == 4:
                artifact.write_text("result")
            for step in (1, 2):
                call(turn, "terminal", {"step": step}, "unchanged")

    asyncio.run(run())
    assert checks and not saved


def test_successful_noop_is_not_progress(turn):
    for _ in range(5):
        ctl = turn._tool_guardrails
        ctl.after_call("lookup", {}, "error", failed=True)
        ctl.after_call("terminal", {}, '{"exit_code": 0}', failed=False)
    assert ctl.before_call("lookup", {}).code == "repeated_exact_failure_block"
