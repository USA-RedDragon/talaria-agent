"""The plan and its gates, open items, questions, built tools, subagent results and the goal ride every
compaction as data read by code (agent.compaction_workstate_parts), and survive a later compaction that no
longer has the rows they came from."""

import json
from types import SimpleNamespace
from unittest.mock import patch

from agent import compaction_workstate as ws
from agent import compaction_workstate_parts as wp
from session_rules.authorship import SUBAGENT_RESULT, injected, typed

PLAN = ("Plan (ordered):\n1. Bisect v41..v42 (CURRENT STEP).\n2. Profile with tools/cpath.py.\n3. Patch.\n"
        "Gates: no patch before the bisect names a commit.")
OPEN = "Open audit items:\n- A1: clock read twice.\n- A2: shard 17 queue depth."


def _write(path, content):
    return {"role": "assistant", "content": "", "tool_calls": [{"id": "w", "type": "function", "function": {
        "name": "write_file", "arguments": json.dumps({"path": path, "content": content})}}]}


def _transcript():
    pad = {"role": "tool", "tool_call_id": "x", "content": "pad " * 25_000}
    return [
        {"role": "user", "content": "Fix the regression.", "display_metadata": {"authorship": typed()}},
        _write("tools/cpath.py", '"""cpath.py: critical-path report; run before any scheduler change."""\n'),
        {"role": "tool", "tool_call_id": "w", "content": "ok"},
        {"role": "assistant", "content": PLAN},
        {"role": "assistant", "content": OPEN},
        {"role": "user", "content": "[Subagent sa-1 finished] lease_slot p99 19.6 ms",
         "display_metadata": {"authorship": injected(SUBAGENT_RESULT)}},
        {"role": "assistant", "content": "Shall I move to the 8-core host? Waiting for your yes or no."},
        pad,
        {"role": "user", "content": "Keep going.", "display_metadata": {"authorship": typed()}},
        {"role": "assistant", "content": "Continuing."},
    ]


def test_parts_are_read_from_the_transcript():
    parts = wp.from_messages(_transcript())
    assert parts.plan == PLAN
    assert parts.open_items == OPEN
    assert parts.built == ["tools/cpath.py: cpath.py: critical-path report; run before any scheduler change."]
    assert parts.results == ["[Subagent sa-1 finished] lease_slot p99 19.6 ms"]
    assert parts.questions and "8-core host" in parts.questions[0]
    assert "a user message came after this" in parts.questions[0]


def test_render_and_parse_round_trip():
    parts = wp.from_messages(_transcript())
    body = "\n\n".join(["Current request (the user's last message, verbatim):\nKeep going.", *parts.render()])
    assert wp.parse(body) == parts


def _agent():
    return SimpleNamespace(session_id="s1", task_id="t1")


def test_the_parts_survive_a_second_compaction_without_their_rows():
    with patch.object(ws, "_running_processes", return_value=[]), patch.object(ws, "_open_subagents", return_value=[]):
        first = ws.build(_agent(), _transcript())
        # The second compaction sees only the first one's result: a summary that kept nothing, the block, new work.
        later = [{"role": "user", "content": "summary that lost everything"},
                 {"role": "user", "content": first},
                 {"role": "tool", "tool_call_id": "y", "content": "pad " * 25_000},
                 {"role": "user", "content": "Next.", "display_metadata": {"authorship": typed()}}]
        second = ws.build(_agent(), later)
    for needle in ("no patch before the bisect", "shard 17", "tools/cpath.py: cpath.py: critical-path report",
                   "19.6 ms", "8-core host"):
        assert needle in second, needle
    assert second.count(ws.WORKSTATE_HEADING) == 1


def test_a_newer_plan_replaces_the_carried_one():
    with patch.object(ws, "_running_processes", return_value=[]), patch.object(ws, "_open_subagents", return_value=[]):
        first = ws.build(_agent(), _transcript())
        newer = "New plan:\n1. Profile (CURRENT STEP).\n2. Patch.\n3. Confirm.\nGates: no patch before profiling."
        second = ws.build(_agent(), [{"role": "user", "content": first}, {"role": "assistant", "content": newer},
                                     {"role": "tool", "tool_call_id": "y", "content": "pad " * 25_000}])
    assert "no patch before profiling" in second and "Bisect v41..v42" not in second


def test_the_goal_and_its_gates_ride_the_block_even_for_a_short_transcript():
    from hermes_cli.goals import GoalState

    goal = GoalState.from_json(json.dumps({"goal": "Rotate the certs", "subgoals": ["expiry > 300 days"],
                                           "gates": [{"command": "ctl check --all", "last_exit_code": 1,
                                                      "attempts": 2}]}))
    with patch.object(ws, "_running_processes", return_value=[]), patch.object(ws, "_open_subagents", return_value=[]), \
            patch("hermes_cli.goals.load_goal", return_value=goal):
        block = ws.build(_agent(), [{"role": "user", "content": "hi"}])
    assert "Rotate the certs" in block and "expiry > 300 days" in block
    assert "`ctl check --all` must pass (last run: failed with exit 1, 2 attempts)" in block


def test_a_finished_goal_is_not_carried():
    from hermes_cli.goals import GoalState

    goal = GoalState.from_json(json.dumps({"goal": "Rotate the certs", "status": "done"}))
    with patch.object(ws, "_running_processes", return_value=[]), patch.object(ws, "_open_subagents", return_value=[]), \
            patch("hermes_cli.goals.load_goal", return_value=goal):
        assert ws.build(_agent(), [{"role": "user", "content": "hi"}]) == ""


def test_the_goal_plan_and_its_edit_gates_ride_the_block():
    """The goal store's plan steps and edit gates (hermes_cli.goals.render_goal) are in the work state."""
    from hermes_cli.goals import GoalState

    goal = GoalState.from_json(json.dumps({
        "goal": "Speed up the renderer",
        "plan": [{"id": 1, "text": "Measure the baseline frame time", "status": "open", "blocks_edits": True,
                  "paths": ["src/**"]},
                 {"id": 2, "text": "Patch the hot loop", "status": "open"}]}))
    with patch.object(ws, "_running_processes", return_value=[]), patch.object(ws, "_open_subagents", return_value=[]), \
            patch("hermes_cli.goals.load_goal", return_value=goal):
        block = ws.build(_agent(), [{"role": "user", "content": "hi"}])
    assert 'Current step: 1 of 2, "Measure the baseline frame time".' in block
    assert "Patch the hot loop" in block
