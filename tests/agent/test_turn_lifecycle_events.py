"""agent_turn_start / agent_turn_end bracket every admitted AIAgent.run_conversation turn."""

from __future__ import annotations

import pytest

from hermes_cli.plugins import VALID_HOOKS
from hermes_cli.plugins_dispatch import _HOOK_TIMEOUT_BOUNDED_HOOKS
from run_agent import AIAgent


class _DB:
    def __init__(self, acquire_result=True):
        self.acquire_result = acquire_result

    def get_session(self, session_id):
        return {"id": session_id}

    def acquire_session_turn_lease(self, session_id, holder, **kwargs):
        return self.acquire_result

    def resolve_resume_session_id(self, session_id):
        return session_id

    def get_messages_as_conversation(self, session_id, **kwargs):
        return []

    def refresh_session_turn_lease(self, session_id, holder, **kwargs):
        return True

    def release_session_turn_lease(self, session_id, holder):
        pass


def _agent(*, db=None, persist_disabled=False):
    agent = AIAgent.__new__(AIAgent)
    agent.session_id = "s1"
    agent.platform = "tui"
    agent.model = "test-model"
    agent._session_db = db or _DB()
    agent._session_db_created = True
    agent._persist_disabled = persist_disabled
    agent._parent_session_id = None
    agent._relay_pending_turn_id = None
    agent._reset_activity_labels_after_turn = lambda: None
    agent._conversation_root_id = lambda: "s1"
    agent.log_prefix = ""
    agent._vprint = lambda *a, **k: None
    agent.status_callback = None
    agent._interrupt_requested = False
    agent._interrupt_message = None
    agent._pending_redirect = None
    agent._execution_thread_id = None
    agent._interrupt_thread_signal_pending = False
    return agent


@pytest.fixture
def hooks(monkeypatch):
    calls = []
    monkeypatch.setattr("hermes_cli.lifecycle.invoke_hook", lambda name, **kw: calls.append((name, kw)) or [])
    monkeypatch.setattr("agent.relay_cwd.resolve_relay_scope_cwds", lambda *_a: ("", ""))
    return calls


def _turn_events(calls):
    return [(name, kw) for name, kw in calls if name in {"agent_turn_start", "agent_turn_end"}]


def test_hooks_are_registered_observers():
    assert {"agent_turn_start", "agent_turn_end"} <= VALID_HOOKS
    assert {"agent_turn_start", "agent_turn_end"} <= _HOOK_TIMEOUT_BOUNDED_HOOKS


@pytest.mark.parametrize("result, outcome", [
    ({"final_response": "ok", "messages": []}, "success"),
    ({"final_response": "", "messages": [], "failed": True}, "failed"),
    ({"final_response": "", "messages": [], "interrupted": True}, "cancelled"),
])
def test_start_and_end_bracket_every_returned_turn(monkeypatch, hooks, result, outcome):
    seen = {}

    def fake_run(agent, *_args, **_kwargs):
        seen["during"] = [name for name, _kw in _turn_events(hooks)]
        return dict(result)

    monkeypatch.setattr("agent.conversation_loop.run_conversation", fake_run)
    AIAgent.run_conversation(_agent(), "hello", task_id="t1")

    events = _turn_events(hooks)
    assert seen["during"] == ["agent_turn_start"]
    assert [name for name, _kw in events] == ["agent_turn_start", "agent_turn_end"]
    start, end = events[0][1], events[1][1]
    assert start["session_id"] == "s1" and start["task_id"] == "t1"
    assert start["platform"] == "tui" and start["model"] == "test-model"
    assert start["turn_id"] and start["turn_id"] == end["turn_id"]
    assert end == {**start, "outcome": outcome}


def test_end_fires_when_the_turn_raises(monkeypatch, hooks):
    def boom(*_args, **_kwargs):
        raise RuntimeError("provider exploded")

    monkeypatch.setattr("agent.conversation_loop.run_conversation", boom)
    with pytest.raises(RuntimeError):
        AIAgent.run_conversation(_agent(), "hello", task_id="t1")

    events = _turn_events(hooks)
    assert [name for name, _kw in events] == ["agent_turn_start", "agent_turn_end"]
    assert events[1][1]["outcome"] == "failed"


def test_end_keeps_the_start_session_id_after_a_mid_turn_rotation(monkeypatch, hooks):
    def rotate(agent, *_args, **_kwargs):
        agent.session_id = "s1-compacted"
        return {"final_response": "ok", "messages": []}

    monkeypatch.setattr("agent.conversation_loop.run_conversation", rotate)
    AIAgent.run_conversation(_agent(), "hello", task_id="t1")

    assert [kw["session_id"] for _name, kw in _turn_events(hooks)] == ["s1", "s1"]


def test_persistence_disabled_fork_fires_nothing(monkeypatch, hooks):
    monkeypatch.setattr("agent.conversation_loop.run_conversation",
                        lambda *_a, **_k: {"final_response": "ok", "messages": []})
    AIAgent.run_conversation(_agent(persist_disabled=True), "hello", task_id="t1")

    assert _turn_events(hooks) == []


def test_unadmitted_turn_fires_nothing(monkeypatch, hooks):
    def never(*_args, **_kwargs):
        raise AssertionError("turn must not start without a lease")

    monkeypatch.setattr("agent.conversation_loop.run_conversation", never)
    result = AIAgent.run_conversation(_agent(db=_DB(acquire_result=False)), "hello", task_id="t1")

    assert result["failed"] is True
    assert _turn_events(hooks) == []


def test_a_failing_hook_never_breaks_the_turn(monkeypatch):
    def broken(name, **_kw):
        raise RuntimeError("plugin bug")

    monkeypatch.setattr("hermes_cli.lifecycle.invoke_hook", broken)
    monkeypatch.setattr("agent.relay_cwd.resolve_relay_scope_cwds", lambda *_a: ("", ""))
    monkeypatch.setattr("agent.conversation_loop.run_conversation",
                        lambda *_a, **_k: {"final_response": "ok", "messages": []})

    assert AIAgent.run_conversation(_agent(), "hello", task_id="t1")["final_response"] == "ok"
