"""A subagent's returned summary is its report, driven through the real conversation loop (not only
``apply_stop_gates``): ``finish_text_response`` must hand the gate's composed text to the turn result.

Sequence from deleg_26be8d73 (2026-12-08): a tool call, a steer that lands in that tool batch, the report as a
text-only final answer, the leftovers gate re-prompt, a tool call that decides, then a one-line reply. The
summary the parent receives is the report followed by that reply, never the reply alone."""

from __future__ import annotations

from types import SimpleNamespace
from unittest.mock import MagicMock, patch

import pytest

from tests.agent.test_run_agent import _mock_response
from tools import created_paths as cp
from tools.registry import registry

_PROBE = "report_probe"
_DURING_TOOL: list = []

REPORT = "## Findings\n- recommendation: a small first pass\n" + "detail " * 600 + "end of report."
ONE_LINE = "Kept the research report, since it is the requested deliverable, and deleted nothing."


def _probe(args, **_kw):
    for fn in _DURING_TOOL:
        fn()
    return "probe ok"


registry.register(
    name=_PROBE, toolset="utility",
    schema={"name": _PROBE, "description": "probe", "parameters": {"type": "object", "properties": {}}},
    handler=_probe, override=True)


@pytest.fixture(autouse=True)
def _env(tmp_path, monkeypatch):
    from tools.terminal_tool_lifecycle import cleanup_all_environments
    _DURING_TOOL.clear()
    monkeypatch.setenv("HERMES_HOME", str(tmp_path / "hermes"))
    monkeypatch.setenv("HERMES_VERIFY_ON_STOP", "0")
    monkeypatch.setenv("HERMES_LEFTOVERS_ON_STOP", "1")
    monkeypatch.setenv("TERMINAL_ENV", "local")
    monkeypatch.setattr(cp, "_running_subagents", set)
    cleanup_all_environments()
    yield
    _DURING_TOOL.clear()
    cleanup_all_environments()


def _child(subagent_id="sa-0-report"):
    from run_agent import AIAgent
    schema = {"type": "function", "function": {
        "name": _PROBE, "description": "probe", "parameters": {"type": "object", "properties": {}}}}
    with (patch("model_tools.get_tool_definitions", return_value=[schema]),
          patch("model_tools.check_toolset_requirements", return_value={}),
          patch("agent.process_bootstrap.OpenAI")):
        agent = AIAgent(api_key="test-key-1234567890", base_url="https://openrouter.ai/api/v1",
                        quiet_mode=True, skip_context_files=True, skip_memory=True)
    agent.client = MagicMock()
    agent._disable_streaming = True
    agent._cached_system_prompt = "You are helpful."
    agent._use_prompt_caching = False
    agent.tool_delay = 0
    agent.compression_enabled = False
    agent.save_trajectories = False
    agent._subagent_id = subagent_id
    agent._inherited_conversation_id = "chat-loop"
    return agent


def _run(agent, model_call, task_id):
    agent._interruptible_api_call = model_call
    with (patch.object(agent, "_flush_messages_to_session_db"), patch.object(agent, "_persist_session"),
          patch.object(agent, "_save_trajectory"), patch.object(agent, "_cleanup_task_resources")):
        return agent.run_conversation("research it", task_id=task_id)


def _tool_call(cid="c1"):
    return SimpleNamespace(id=cid, type="function", function=SimpleNamespace(name=_PROBE, arguments="{}"))


def _sequence(agent, tree, replies):
    """Model: tool call (a steer lands in it), the report, then ``replies`` for each gate re-prompt in order."""
    calls = []
    _DURING_TOOL.append(lambda: agent.steer("also compare VRAM"))

    def model_call(api_kwargs):
        calls.append(api_kwargs)
        n = len(calls)
        if n == 1:
            return _mock_response(content=None, finish_reason="tool_calls", tool_calls=[_tool_call()])
        if n == 2:
            return _mock_response(content=REPORT, finish_reason="stop")
        reply = replies[n - 3]
        if reply is None:  # the child decides what it created, then answers
            cp.decide(agent, [str(tree)], "keep", "the requested report")
            reply = ONE_LINE
        return _mock_response(content=reply, finish_reason="stop")

    return model_call, calls


def _leftover(agent, tmp_path, task_id):
    tree = tmp_path / "home" / ".cache" / "report.md"
    tree.parent.mkdir(parents=True)
    tree.write_text("report")
    agent._current_task_id = task_id
    cp.record(agent, [{"path": str(tree)}], "write_file")
    return tree


def test_steer_report_gate_one_line_reply_returns_report_then_reply(tmp_path):
    agent = _child()
    tree = _leftover(agent, tmp_path, "sa-0-report")
    model_call, calls = _sequence(agent, tree, [None])
    result = _run(agent, model_call, "sa-0-report")
    assert len(calls) == 3, "tool call, report, one reply to the gate"
    assert result["final_response"] == f"{REPORT}\n\n{ONE_LINE}"


def test_every_reply_to_a_re_prompt_is_appended_in_order(tmp_path):
    agent = _child("sa-0-rounds")
    tree = _leftover(agent, tmp_path, "sa-0-rounds")
    model_call, _calls = _sequence(agent, tree, ["I will decide now.", None])
    result = _run(agent, model_call, "sa-0-rounds")
    assert result["final_response"] == f"{REPORT}\n\nI will decide now.\n\n{ONE_LINE}"


def test_a_short_report_is_still_the_report_not_the_longer_cleanup_reply(tmp_path):
    """The key is the turn structure (the first answer before a re-prompt), not length."""
    agent = _child("sa-0-short")
    tree = _leftover(agent, tmp_path, "sa-0-short")
    long_reply = "Decided: kept the file because it is the deliverable. " * 20
    calls = []

    def model_call(api_kwargs):
        calls.append(1)
        if len(calls) == 1:
            return _mock_response(content="Short report: use a 0.8B classifier.", finish_reason="stop")
        cp.decide(agent, [str(tree)], "keep", "the requested report")
        return _mock_response(content=long_reply, finish_reason="stop")

    result = _run(agent, model_call, "sa-0-short")
    assert result["final_response"] == f"Short report: use a 0.8B classifier.\n\n{long_reply.strip()}"


def test_a_main_chat_agent_keeps_its_own_final_answer(tmp_path):
    agent = _child(None)
    agent._subagent_id = None
    tree = _leftover(agent, tmp_path, "main-task")
    model_call, _calls = _sequence(agent, tree, [None])
    result = _run(agent, model_call, "main-task")
    assert result["final_response"] == ONE_LINE
