"""No message the model sees reports its context fill, iteration budget, run budget or compaction."""
import re
import time
from types import SimpleNamespace

import pytest

LEAK = re.compile(
    r"SYSTEM NOTICE|\d+\s*%\s*used|context:\s*\d+%|compacts on its own|nears the window|"
    r"iteration budget|run time budget|\d+ of \d+ iterations|inactivity window|delegation budget",
    re.IGNORECASE,
)


def _tool_tail(turn, content):
    return [
        {"role": "user", "content": f"work {turn}"},
        {"role": "assistant", "tool_calls": [{"id": f"t{turn}", "type": "function",
                                              "function": {"name": "read_file", "arguments": "{}"}}]},
        {"role": "tool", "tool_call_id": f"t{turn}", "content": content},
    ]


@pytest.mark.parametrize("content", ["result", [{"type": "text", "text": "result"}]])
@pytest.mark.parametrize("kanban", [False, True])
def test_session_crossing_every_context_and_budget_threshold_adds_no_usage_text(
    tmp_path, monkeypatch, content, kanban
):
    monkeypatch.setenv("HERMES_HOME", str(tmp_path))
    (tmp_path / "config.yaml").write_text("agent:\n  budget_warning_ratio: 0.5\n", encoding="utf-8")
    if kanban:
        monkeypatch.setenv("HERMES_KANBAN_TASK", "t_x")
    from agent.tool_executor import _flush_session_db_after_tool_progress
    from agent.turn_iteration_prep import prepare_iteration
    from persistence_assembly import open_persistence, profile_scope
    from run_agent import AIAgent

    agent = AIAgent(persistence=open_persistence(profile_scope(home=tmp_path)),
                    model="m", provider="openai-compat", api_key="k", base_url="http://127.0.0.1:1/v1",
                    max_iterations=20, quiet_mode=True, skip_context_files=True, skip_memory=True)
    try:
        agent.run_budget_seconds = 100
        agent._run_budget_started_at = time.time() - 99
        comp = agent.context_compressor
        comp.context_length, comp.threshold_tokens = 1000, 800
        seen = []
        for turn, percent in enumerate(range(40, 100)):
            comp.last_prompt_tokens = percent * 10
            while agent.iteration_budget.used < min(19, percent // 5):
                agent.iteration_budget.consume()
            messages = _tool_tail(turn, content if turn % 2 else "result")
            before = [m.get("content") for m in messages]
            _flush_session_db_after_tool_progress(agent, messages, stage="t")
            prepare_iteration(agent, messages=messages, api_call_count=agent.iteration_budget.used)
            assert [m.get("content") for m in messages] == before
            seen.extend(str(m.get("content")) for m in messages)
        assert not [s for s in seen if LEAK.search(s)]
        assert not hasattr(agent, "_context_notice_step")
    finally:
        agent._session_db.close()


def test_child_system_prompt_says_nothing_about_context_or_window():
    from tools.delegate_tool_progress import _build_child_system_prompt
    prompt = _build_child_system_prompt()
    assert not LEAK.search(prompt)
    assert "context window" not in prompt.lower()


def test_delegation_inactivity_warning_is_not_steered_into_the_child():
    import tools.delegate_tool_child_run as run
    assert not hasattr(run, "_warn_child_budget") and not hasattr(run, "_budget_warning_text")


def test_budget_warning_setting_is_gone():
    from agent import iteration_budget
    from hermes_cli.config_defaults import DEFAULT_CONFIG
    assert not hasattr(iteration_budget, "normalize_budget_warning_ratio")
    assert "budget_warning_ratio" not in DEFAULT_CONFIG["agent"]
    assert "run_budget_seconds" in DEFAULT_CONFIG["agent"]  # the timeout itself stays
