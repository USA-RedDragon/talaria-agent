"""Goal plan steps and the edit gate: a plan step can block patch/write_file edits under its paths until
it is done; done comes from data (a named artifact newer than a time) or the user, never the model."""

from __future__ import annotations

import json
import os
import time
from types import SimpleNamespace
from unittest.mock import patch

import pytest

from hermes_cli import goals
from hermes_cli.goal_command import dispatch_goal_command
from hermes_cli.goals import GoalGate, GoalManager, GoalState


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


@pytest.fixture
def workspace(tmp_path, monkeypatch):
    """Edit paths resolve against a local workspace; artifacts are local files."""
    ws = tmp_path / "proj"
    (ws / "src").mkdir(parents=True)
    (ws / "tests").mkdir()

    def resolve(path, task_id):
        p = os.path.expanduser(path)
        return os.path.normpath(p if os.path.isabs(p) else os.path.join(ws, p))

    monkeypatch.setattr(goals, "_resolve_edit_path", resolve)
    monkeypatch.setattr(goals, "_workspace_root", lambda task_id: str(ws))

    def mtime(path, task_id):
        full = resolve(path, task_id)
        return os.stat(full).st_mtime if os.path.exists(full) else None

    monkeypatch.setattr(goals, "_artifact_mtime", mtime)
    return ws


def _cmd(mgr, text, *, deny=None):
    return dispatch_goal_command(mgr, text, authorize_gate=lambda: deny)


def _gate(sid, tool, args):
    return goals.edit_gate_refusal([sid], tool, args, task_id="t1")


def _setup(sid, *, done_when=""):
    mgr = GoalManager(sid)
    mgr.set("make the frame time 7.5 ms")
    mgr.add_step("Measure the baseline frame time", blocks_edits=["src/**"],
                 rule="No fix work before the baseline is measured.", done_when=done_when)
    mgr.add_step("Fix the slowest stage")
    return mgr


# ── stored state ─────────────────────────────────────────────────────

def test_plan_steps_and_edit_gate_round_trip_through_json():
    state = GoalState(goal="g")
    state.plan.append(goals.GoalStep(id=1, text="measure", blocks_edits=True, paths=["src/**"],
                                     done_when="out/base.txt", newer_than=5.0))
    state.gates.append(GoalGate(command="", trigger="edit", paths=["src/**"],
                                condition={"kind": "step_done", "step": 1}, rule_text="r", gate_id="G1"))
    state.gates.append(GoalGate(command="pytest -q"))
    state.overrides.append({"scope": "path", "path": "src/a.c", "at": 1.0})
    loaded = GoalState.from_json(state.to_json())
    assert loaded.plan[0].paths == ["src/**"] and loaded.plan[0].done_when == "out/base.txt"
    assert loaded.plan[0].status == "open" and loaded.plan[0].newer_than == 5.0
    assert [g.trigger for g in loaded.gates] == ["edit", "done"]
    assert loaded.gates[0].condition == {"kind": "step_done", "step": 1}
    assert loaded.gates[0].rule_text == "r"
    assert loaded.overrides == [{"scope": "path", "path": "src/a.c", "at": 1.0}]


def test_old_state_rows_load_without_plan():
    raw = json.dumps({"goal": "g", "gates": [{"command": "true"}]})
    loaded = GoalState.from_json(raw)
    assert loaded.plan == [] and loaded.overrides == []
    assert loaded.gates[0].trigger == "done" and loaded.gates[0].command == "true"


def test_blocking_step_adds_an_edit_gate_to_the_gate_list(hermes_home):
    mgr = _setup("s-list")
    edit = [g for g in mgr.state.gates if g.trigger == "edit"]
    assert len(edit) == 1
    assert edit[0].paths == ["src/**"]
    assert edit[0].condition == {"kind": "step_done", "step": 1}
    assert edit[0].rule_text == "No fix work before the baseline is measured."
    assert edit[0].gate_id == "G1"


# ── the gate ─────────────────────────────────────────────────────────

def test_edit_in_covered_path_is_refused_with_the_missing_step(hermes_home, workspace):
    _setup("s-refuse", done_when="out/base.txt")
    msg = _gate("s-refuse", "patch", {"path": "src/stage.c", "old_string": "a", "new_string": "b"})
    assert msg is not None
    assert msg.startswith("BLOCKED by Hermes (goal edit gate G1, edit src/**): this edit to src/stage.c is refused.")
    assert 'The goal\'s rule, as written: "No fix work before the baseline is measured."' in msg
    assert 'Missing: plan step 1 is not done. Current step: 1, "Measure the baseline frame time".' in msg
    assert "Hermes marks it done when out/base.txt exists and is newer than" in msg
    assert "/goal step done 1" in msg
    assert "/goal allow once" in msg and "/goal allow goal" in msg and "/goal allow path src/stage.c" in msg
    assert "clarify" in msg


def test_write_file_and_v4a_patch_are_gated_too(hermes_home, workspace):
    _setup("s-forms")
    assert _gate("s-forms", "write_file", {"path": "src/new.c", "content": "x"}) is not None
    v4a = "*** Begin Patch\n*** Update File: src/stage.c\n@@\n-a\n+b\n*** End Patch"
    assert _gate("s-forms", "patch", {"mode": "patch", "patch": v4a}) is not None
    assert _gate("s-forms", "patch", {"path": str(workspace / "src" / "abs.c"), "old_string": "a",
                                      "new_string": "b"}) is not None


def test_edit_outside_covered_paths_is_allowed(hermes_home, workspace):
    _setup("s-outside")
    assert _gate("s-outside", "patch", {"path": "tests/test_stage.py", "old_string": "a", "new_string": "b"}) is None
    assert _gate("s-outside", "write_file", {"path": "README.md", "content": "x"}) is None
    assert _gate("s-outside", "read_file", {"path": "src/stage.c"}) is None


def test_no_goal_or_no_blocking_step_never_gates(hermes_home, workspace):
    assert _gate("s-nogoal", "patch", {"path": "src/a.c"}) is None
    mgr = GoalManager("s-plain")
    mgr.set("g")
    mgr.add_step("plain step")
    assert _gate("s-plain", "patch", {"path": "src/a.c"}) is None


def test_user_marking_the_step_done_lets_the_edit_through(hermes_home, workspace):
    mgr = _setup("s-userdone")
    assert _gate("s-userdone", "patch", {"path": "src/a.c"}) is not None
    out = _cmd(mgr, "step done 1")
    assert not out.error, out.output
    assert _gate("s-userdone", "patch", {"path": "src/a.c"}) is None
    step = GoalManager("s-userdone").state.plan[0]
    assert step.status == "done" and step.done_evidence == "marked done by the user"


def test_artifact_newer_than_the_step_marks_it_done(hermes_home, workspace):
    mgr = _setup("s-artifact", done_when="out/base.txt")
    (workspace / "out").mkdir()
    art = workspace / "out" / "base.txt"
    art.write_text("14.9 ms")
    old = mgr.state.plan[0].created_at - 60
    os.utime(art, (old, old))
    assert _gate("s-artifact", "patch", {"path": "src/a.c"}) is not None  # exists but older: still open
    new = time.time() + 5
    os.utime(art, (new, new))
    assert _gate("s-artifact", "patch", {"path": "src/a.c"}) is None
    step = GoalManager("s-artifact").state.plan[0]
    assert step.status == "done" and step.done_evidence.startswith("artifact out/base.txt modified ")


def test_model_has_no_way_to_mark_a_step_done(hermes_home, workspace):
    # The only writers are the /goal command (a user action) and the artifact check.
    mgr = _setup("s-nomodel")
    out = _cmd(mgr, "step done 1", deny="only the session owner can change goal gates")
    assert out.error
    assert GoalManager("s-nomodel").state.plan[0].status == "open"


def test_allow_once_lets_one_edit_through(hermes_home, workspace):
    mgr = _setup("s-once")
    assert not _cmd(mgr, "allow once").error
    assert _gate("s-once", "patch", {"path": "src/a.c"}) is None
    assert _gate("s-once", "patch", {"path": "src/a.c"}) is not None


def test_allow_goal_lets_every_edit_through_for_this_goal(hermes_home, workspace):
    mgr = _setup("s-goal")
    assert not _cmd(mgr, "allow goal").error
    assert _gate("s-goal", "patch", {"path": "src/a.c"}) is None
    assert _gate("s-goal", "write_file", {"path": "src/b.c"}) is None
    mgr.set("a new goal")
    mgr.add_step("again", blocks_edits=["src/**"])
    assert _gate("s-goal", "patch", {"path": "src/a.c"}) is not None


def test_allow_path_is_always_for_that_path_and_survives_a_new_goal(hermes_home, workspace):
    mgr = _setup("s-path")
    assert not _cmd(mgr, "allow path src/gen/**").error
    assert _gate("s-path", "patch", {"path": "src/gen/table.c"}) is None
    assert _gate("s-path", "patch", {"path": "src/a.c"}) is not None
    mgr.set("a new goal")
    mgr.add_step("again", blocks_edits=["src/**"])
    assert _gate("s-path", "patch", {"path": "src/gen/table.c"}) is None


def test_allow_needs_the_same_authorization_as_gate_add(hermes_home, workspace):
    mgr = _setup("s-auth")
    assert _cmd(mgr, "allow once", deny="no").error
    assert _gate("s-auth", "patch", {"path": "src/a.c"}) is not None


def test_once_override_consumed_by_the_gate_is_not_revived_by_a_stale_manager(hermes_home, workspace):
    mgr = _setup("s-stale")
    _cmd(mgr, "allow once")
    assert _gate("s-stale", "patch", {"path": "src/a.c"}) is None
    mgr.add_subgoal("x")  # the gateway's in-memory manager saves after the gate consumed the override
    assert _gate("s-stale", "patch", {"path": "src/a.c"}) is not None


def test_subagent_edits_follow_the_parent_chats_goal(hermes_home, workspace):
    _setup("s-parent")
    assert goals.edit_gate_refusal(["s-child", "s-parent"], "patch", {"path": "src/a.c"}, task_id="t") is not None


def test_step_command_forms(hermes_home, workspace):
    mgr = GoalManager("s-cmd")
    mgr.set("g")
    out = _cmd(mgr, 'step add --blocks-edits "src/**,include/*.h" --done-when out/base.txt '
                    '--rule "No fix work before it." Measure the baseline')
    assert not out.error, out.output
    step = mgr.state.plan[0]
    assert step.text == "Measure the baseline" and step.paths == ["src/**", "include/*.h"]
    assert step.done_when == "out/base.txt" and step.blocks_edits
    assert "G1" in out.output
    assert _gate("s-cmd", "patch", {"path": "include/x.h"}) is not None
    listing = _cmd(mgr, "step").output
    assert "- 1. [open, blocks edits to src/**, include/*.h, done when out/base.txt" in listing
    assert not _cmd(mgr, "step remove 1").error
    assert not [g for g in mgr.state.gates if g.trigger == "edit"]
    assert _gate("s-cmd", "patch", {"path": "include/x.h"}) is None


def test_gate_add_edit_form(hermes_home, workspace):
    mgr = GoalManager("s-gateform")
    mgr.set("g")
    mgr.add_step("measure")
    out = _cmd(mgr, 'gate add edit "src/**" step_done 1 "No fix work before it."')
    assert not out.error, out.output
    gate = next(g for g in mgr.state.gates if g.trigger == "edit")
    assert gate.rule_text == "No fix work before it." and gate.condition == {"kind": "step_done", "step": 1}
    assert "No fix work before it." in _gate("s-gateform", "patch", {"path": "src/a.c"})


# ── today's quality gates keep working ───────────────────────────────

def test_edit_gates_are_not_run_as_quality_gates(hermes_home, workspace):
    mgr = _setup("s-quality")
    mgr.add_gate("true")
    with patch.object(goals, "run_gate", wraps=goals.run_gate) as rg, \
            patch.object(goals, "judge_goal", return_value=("continue", "not yet", False, None, False)):
        decision = mgr.evaluate_after_turn("did a thing")
    assert [c.args[0].command for c in rg.call_args_list] == ["true"]
    assert decision["verdict"] == "continue"
    assert "2. $ true" in mgr.render_gates() and "G1 edit src/**" in mgr.render_gates()


# ── continuation, judge and compaction show the plan ─────────────────

def test_continuation_shows_current_step_and_open_gates(hermes_home, workspace):
    mgr = _setup("s-cont")
    prompt = mgr.next_continuation_prompt()
    assert prompt.startswith("[Continuing toward your standing goal]\nGoal: make the frame time 7.5 ms\n")
    assert 'Current step: 1 of 2, "Measure the baseline frame time".' in prompt
    assert "- G1 edit src/**: refused until step 1 is done." in prompt
    assert "Before you act: what did your last result show, and what does it change about step 1?" in prompt
    assert "Take the next concrete step" not in prompt


def test_render_goal_is_the_shared_block(hermes_home, workspace):
    mgr = _setup("s-render")
    block = goals.render_goal(mgr.state)
    assert 'Current step: 1 of 2, "Measure the baseline frame time".' in block
    assert "Plan:\n- 1. [open, blocks edits to src/**] Measure the baseline frame time" in block
    assert "- 2. [open] Fix the slowest stage" in block
    assert goals.render_goal(GoalState(goal="g")) == ""


def test_judge_gets_the_plan_block(hermes_home, workspace):
    mgr = _setup("s-judge")
    with patch.object(goals, "judge_goal", return_value=("continue", "x", False, None, False)) as jg:
        mgr.evaluate_after_turn("reply")
    assert "Current step: 1 of 2" in jg.call_args.kwargs["plan_block"]


def test_plan_state_survives_a_compaction(hermes_home, workspace):
    mgr = _setup("s-before")
    _cmd(mgr, "allow path src/gen/**")
    assert goals.migrate_goal_to_session("s-before", "s-after", reason="compression")
    after = GoalManager("s-after")
    assert [s.text for s in after.state.plan] == ["Measure the baseline frame time", "Fix the slowest stage"]
    assert [g.gate_id for g in after.state.gates if g.trigger == "edit"] == ["G1"]
    assert after.state.overrides[0]["path"] == "src/gen/**"
    assert _gate("s-after", "patch", {"path": "src/a.c"}) is not None
    assert 'Current step: 1 of 2' in after.next_continuation_prompt()



# ── the executor hook ────────────────────────────────────────────────

def test_tool_executor_refuses_a_gated_patch_before_it_runs(hermes_home, workspace):
    from agent import tool_executor

    _setup("s-exec")
    agent = SimpleNamespace(session_id="s-exec", _parent_session_id=None)
    ref = tool_executor._ToolCallRef(name="patch", args={"path": "src/a.c", "old_string": "a", "new_string": "b"},
                                     task_id="t1", call_id="c1", trace=[])
    with patch("hermes_cli.plugins._dispatch_pre_tool_call_hooks", return_value=(None, None)), \
            patch("tools.approval.check_tool_provenance", return_value=None) as prov:
        block, _args = tool_executor._pre_tool_block(agent, ref)
    assert block and block.startswith("BLOCKED by Hermes (goal edit gate G1")
    prov.assert_not_called()

    ref.args = {"path": "tests/t.py", "old_string": "a", "new_string": "b"}
    with patch("hermes_cli.plugins._dispatch_pre_tool_call_hooks", return_value=(None, None)), \
            patch("tools.approval.check_tool_provenance", return_value=None):
        block, _args = tool_executor._pre_tool_block(agent, ref)
    assert block is None


def test_tool_executor_gate_failure_never_blocks(hermes_home, workspace):
    from agent import tool_executor

    agent = SimpleNamespace(session_id="s-err", _parent_session_id=None)
    ref = tool_executor._ToolCallRef(name="patch", args={"path": "src/a.c"}, task_id="t1", call_id="c1", trace=[])
    with patch("hermes_cli.plugins._dispatch_pre_tool_call_hooks", return_value=(None, None)), \
            patch("tools.approval.check_tool_provenance", return_value=None), \
            patch.object(goals, "edit_gate_refusal", side_effect=RuntimeError("boom")):
        block, _args = tool_executor._pre_tool_block(agent, ref)
    assert block is None
