"""delegation.max_iterations of 0 or null is no cap, and nothing warns about a budget."""
import sys
from unittest.mock import MagicMock, patch

import pytest

from hermes_cli.config import TURN_LIMIT_UNLIMITED


def _parent():
    from tests.tools.test_delegate import _make_mock_parent
    return _make_mock_parent()


@pytest.mark.parametrize("value", [0, None, "0", "unlimited", -1])
def test_unlimited_values_give_children_no_cap(value):
    from tools import delegate_tool

    cfg = {"max_iterations": value}
    with patch("tools.delegate_tool_config._load_config", return_value=cfg), \
         patch.object(delegate_tool, "_build_children", return_value=([], "stop here")) as build:
        delegate_tool.delegate_task(goal="work", parent_agent=_parent())
    assert build.call_args.kwargs["max_iterations"] == TURN_LIMIT_UNLIMITED


def test_missing_key_gives_children_no_cap():
    from tools import delegate_tool

    with patch("tools.delegate_tool_config._load_config", return_value={}), \
         patch.object(delegate_tool, "_build_children", return_value=([], "stop here")) as build:
        delegate_tool.delegate_task(goal="work", parent_agent=_parent())
    assert build.call_args.kwargs["max_iterations"] == TURN_LIMIT_UNLIMITED


def test_an_explicit_positive_cap_still_applies():
    from tools import delegate_tool

    with patch("tools.delegate_tool_config._load_config", return_value={"max_iterations": 7}), \
         patch.object(delegate_tool, "_build_children", return_value=([], "stop here")) as build:
        delegate_tool.delegate_task(goal="work", parent_agent=_parent())
    assert build.call_args.kwargs["max_iterations"] == 7


def test_shipped_default_is_no_cap():
    from hermes_cli.config_defaults import DEFAULT_CONFIG
    from tools.delegate_tool import DEFAULT_MAX_ITERATIONS

    assert DEFAULT_CONFIG["delegation"]["max_iterations"] == 0
    assert DEFAULT_MAX_ITERATIONS == sys.maxsize


def test_resumed_and_lifecycle_children_get_no_cap():
    from tools import delegate_tool, delegate_tool_handoff

    src = open(delegate_tool_handoff.__file__, encoding="utf-8").read()
    assert 'cfg.get("max_iterations", DEFAULT_MAX_ITERATIONS)' not in src
    import agent.subagent_lifecycle as lifecycle
    assert delegate_tool.DEFAULT_MAX_ITERATIONS == sys.maxsize
    assert "max_iterations=DEFAULT_MAX_ITERATIONS," not in open(lifecycle.__file__, encoding="utf-8").read()


def test_unlimited_agent_runs_past_400_steps_without_a_warning(tmp_path, monkeypatch):
    monkeypatch.setenv("HERMES_HOME", str(tmp_path))
    (tmp_path / "config.yaml").write_text("agent:\n  budget_warning_ratio: 0.8\n", encoding="utf-8")
    from agent.turn_iteration_prep import _maybe_inject_iteration_budget_warning
    from run_agent import AIAgent

    agent = AIAgent(model="m", provider="openai-compat",
                    api_key="k", base_url="http://127.0.0.1:1/v1", max_iterations=TURN_LIMIT_UNLIMITED,
                    quiet_mode=True, skip_context_files=True, skip_memory=True)
    messages = [{"role": "user", "content": "go"},
                {"role": "assistant", "tool_calls": [{"id": "t", "type": "function",
                                                      "function": {"name": "read_file", "arguments": "{}"}}]},
                {"role": "tool", "tool_call_id": "t", "content": "result"}]
    for step in range(1, 1001):
        assert agent.iteration_budget.consume(), f"stopped at step {step}"
        assert not _maybe_inject_iteration_budget_warning(agent, messages)
    assert messages[-1]["content"] == "result"
    assert agent.iteration_budget.remaining > 1_000_000
