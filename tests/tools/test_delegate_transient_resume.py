"""A subagent whose turn ends on a transient provider error (relay/DNS failure after the agent's own retry
window) continues its own conversation instead of being reported failed, a bounded number of times."""
from __future__ import annotations

import pytest

from agent.transient_resume import RESUME_TEXT
from tests.tools.test_delegate_output_schema import _StubChild, _StubParent
from tools import delegate_tool_child_run as _child_run

_REAL_REST = getattr(_child_run, "_rest_before_transient_resume", None)

TRANSIENT = {"final_response": "Hermes can't reach the model provider.", "completed": False, "failed": True,
             "error": "relay failure gaierror", "failure_reason": "timeout", "failure_retryable": True,
             "api_calls": 3}
AUTH = {"final_response": "Invalid API key.", "completed": False, "failed": True, "error": "401",
        "failure_reason": "auth_permanent", "failure_retryable": False, "api_calls": 1}


class _Child(_StubChild):
    def __init__(self, outcomes):
        super().__init__([])
        self.outcomes = list(outcomes)
        self.histories = []
        self._interrupt_requested = False

    def run_conversation(self, user_message, task_id=None, **kwargs):
        self.calls.append(user_message)
        self.histories.append(kwargs.get("conversation_history"))
        outcome = self.outcomes.pop(0)
        if outcome == "ok":
            return {"final_response": "lane done", "completed": True, "api_calls": 1,
                    "messages": [{"role": "assistant", "content": "lane done"}]}
        return {**outcome, "messages": [{"role": "user", "content": "goal"},
                                        {"role": "assistant", "content": f"step {len(self.calls)}"}]}


@pytest.fixture(autouse=True)
def _no_wait(monkeypatch):
    waits = []
    from agent import transient_resume
    monkeypatch.setattr(transient_resume, "load_settings", lambda: (3, 60.0))
    from tools import delegate_tool_child_run
    monkeypatch.setattr(delegate_tool_child_run, "_rest_before_transient_resume",
                        lambda child, seconds: waits.append(seconds) or True, raising=False)
    return waits


def _run(child):
    from tools.delegate_tool import _run_single_child
    return _run_single_child(0, "do the lane", child, _StubParent())


def test_transient_failure_is_resumed_with_its_context_not_reported_failed(_no_wait):
    child = _Child([TRANSIENT, "ok"])
    entry = _run(child)
    assert entry["status"] == "completed"
    assert entry["summary"] == "lane done"
    assert child.calls == ["do the lane", RESUME_TEXT]
    assert child.histories[1] == [{"role": "user", "content": "goal"}, {"role": "assistant", "content": "step 1"}]
    assert _no_wait == [60.0]


def test_resumes_are_bounded_then_the_failure_is_reported(_no_wait):
    child = _Child([TRANSIENT] * 4)
    entry = _run(child)
    assert entry["status"] in ("failed", "error")
    assert len(child.calls) == 4
    assert _no_wait == [60.0, 120.0, 240.0]


def test_non_transient_failure_is_reported_at_once(_no_wait):
    child = _Child([AUTH])
    entry = _run(child)
    assert entry["status"] in ("failed", "error")
    assert child.calls == ["do the lane"]
    assert _no_wait == []


def test_a_stop_during_the_wait_ends_the_lane(monkeypatch):
    from tools import delegate_tool_child_run
    monkeypatch.setattr(delegate_tool_child_run, "_rest_before_transient_resume", lambda child, seconds: False, raising=False)
    child = _Child([TRANSIENT, "ok"])
    entry = _run(child)
    assert entry["status"] in ("failed", "error", "interrupted")
    assert child.calls == ["do the lane"]


def test_rest_returns_false_once_the_child_is_stopped():
    child = _Child([])
    child._interrupt_requested = True
    assert _REAL_REST is not None and _REAL_REST(child, 30.0) is False


def test_delegation_patience_override_keeps_the_child_fail_fast(_no_wait):
    child = _Child([TRANSIENT, "ok"])
    child._delegate_no_transient_resume = True
    entry = _run(child)
    assert entry["status"] in ("failed", "error")
    assert child.calls == ["do the lane"]
