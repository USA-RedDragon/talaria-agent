"""A subagent's approval reaches its parent's chat as a normal card that names the subagent, waits as long as
a chat's approval does, and is not withdrawn when the parent's turn ends.
"""
import threading
from types import SimpleNamespace

import pytest

from agent.delegation_context import delegated_child_context
from gateway.run_turn_runner import TurnRunner
from gateway.turn_context import TurnContext
from tools import approval as mod
from tools import approval_context

KEY = "test-subagent-approval"


@pytest.fixture
def gateway_session(monkeypatch):
    mod._gateway_queues.clear()
    mod._gateway_notify_cbs.clear()
    mod._session_approved.clear()
    for name in ("HERMES_CRON_SESSION", "HERMES_YOLO_MODE", "HERMES_INTERACTIVE"):
        monkeypatch.delenv(name, raising=False)
    monkeypatch.setenv("HERMES_GATEWAY_SESSION", "1")
    monkeypatch.setenv("HERMES_SESSION_KEY", KEY)
    monkeypatch.setattr(mod, "_YOLO_MODE_FROZEN", False)
    monkeypatch.setattr(approval_context, "_get_approval_config", lambda: {"mode": "manual", "timeout": 1800})
    yield
    mod._gateway_queues.clear()
    mod._gateway_notify_cbs.clear()


def _ask(goal=None):
    """Run the command gate on a worker thread, as a subagent (``goal``) or as the chat itself, and return
    ``(thread, result holder, the prompts its notifier received)`` once the prompt was handed over."""
    seen, handed = [], threading.Event()
    mod.register_gateway_notify(KEY, lambda data: (seen.append(data), handed.set()))
    holder = {}

    def gate():
        if goal is None:
            holder["result"] = mod.check_all_command_guards("rm -rf .git", "local")
        else:
            with delegated_child_context("child-session", goal):
                holder["result"] = mod.check_all_command_guards("rm -rf .git", "local")

    thread = threading.Thread(target=gate, daemon=True)
    thread.start()
    assert handed.wait(timeout=10), "the approval was never handed to the notifier"
    return thread, holder, seen


def test_a_subagent_prompt_names_the_subagent_and_waits_the_chats_timeout(gateway_session):
    thread, _holder, seen = _ask("Check the rollout and report")
    try:
        (data,) = seen
        assert data["subagent"] == "Check the rollout and report"
        assert data["description"].startswith('Subagent "Check the rollout and report" asks: ')
        assert data["timeout_s"] == 1800
        assert data["command"] == "rm -rf .git"
    finally:
        mod.resolve_gateway_approval(KEY, "deny")
        thread.join(timeout=10)


def test_a_chat_prompt_is_unchanged(gateway_session):
    thread, _holder, seen = _ask(None)
    try:
        (data,) = seen
        assert "subagent" not in data
        assert not data["description"].startswith("Subagent")
        assert data["timeout_s"] == 1800
    finally:
        mod.resolve_gateway_approval(KEY, "deny")
        thread.join(timeout=10)


def test_a_long_goal_is_cut_to_one_line(gateway_session):
    thread, _holder, seen = _ask("first line\nsecond " + "x" * 400)
    try:
        goal = seen[0]["subagent"]
        assert "\n" not in goal and len(goal) <= 160 and goal.endswith("\u2026")
    finally:
        mod.resolve_gateway_approval(KEY, "deny")
        thread.join(timeout=10)


def test_the_end_of_the_turn_keeps_a_subagent_waiting_and_an_answer_reaches_it(gateway_session):
    thread, holder, seen = _ask("Check the rollout and report")
    later = []
    mod.release_gateway_turn(KEY, later.append)
    assert thread.is_alive(), "the turn's end withdrew the subagent's approval"
    assert mod.has_subagent_approval(KEY)
    assert mod._gateway_notify_cb(KEY) is not None
    assert mod.resolve_gateway_approval(KEY, "once", request_id=seen[0]["request_id"]) == 1
    thread.join(timeout=10)
    assert not thread.is_alive()
    assert holder["result"]["approved"] is True


def test_the_end_of_the_turn_still_withdraws_the_chats_own_prompt(gateway_session):
    thread, holder, _seen = _ask(None)
    mod.release_gateway_turn(KEY, lambda data: None)
    thread.join(timeout=10)
    assert not thread.is_alive()
    assert holder["result"]["outcome"] == "cancelled"
    assert "withdrawn" in holder["result"]["message"]


def test_without_a_background_notifier_the_end_of_the_turn_withdraws_everything(gateway_session):
    thread, holder, _seen = _ask("Check the rollout and report")
    mod.release_gateway_turn(KEY, None)
    thread.join(timeout=10)
    assert not thread.is_alive()
    assert holder["result"]["outcome"] == "cancelled"
    assert mod._gateway_notify_cb(KEY) is None


def _turn(monkeypatch, notified):
    ctx = TurnContext(message="hi", session_id="session-1", session_key=KEY,
                      source=SimpleNamespace(user_id="user-1", user_name="Example", is_bot=False))
    runner = object.__new__(TurnRunner)
    runner._ctx = ctx
    runner._approval_owner = None
    monkeypatch.setattr(runner, "_native_image_run_message", lambda: "hi")
    monkeypatch.setattr(runner, "_render_approval_sync", lambda data: notified.append(data))
    return runner


class _Agent:
    def __init__(self, during=None):
        self.during = during

    def run_conversation(self, message, **kwargs):
        if self.during:
            self.during()
        return {"final_response": "done"}


def test_a_turn_with_a_live_subagent_leaves_its_notifier_for_the_subagent(gateway_session, monkeypatch):
    from tools import async_delegation
    notified = []
    runner = _turn(monkeypatch, notified)
    monkeypatch.setattr(async_delegation, "has_live_for_session",
                        lambda session_key="", **kw: session_key == KEY)
    runner._run_conversation_with_approval(_Agent(), [], None, "hi", None)
    callback = mod._gateway_notify_cb(KEY)
    assert callback is not None
    callback({"command": "true # approval-test", "request_id": "r1", "subagent": "goal", "description": "d"})
    assert [d["request_id"] for d in notified] == ["r1"]
    with pytest.raises(RuntimeError):
        callback({"command": "true", "request_id": "r2"})  # nobody but a subagent asks after the turn


def test_a_turn_without_subagents_unregisters_its_notifier(gateway_session, monkeypatch):
    from tools import async_delegation
    runner = _turn(monkeypatch, [])
    monkeypatch.setattr(async_delegation, "has_live_for_session", lambda session_key="", **kw: False)
    runner._run_conversation_with_approval(_Agent(), [], None, "hi", None)
    assert mod._gateway_notify_cb(KEY) is None


def test_a_subagent_waiting_when_the_turn_ends_survives_it(gateway_session, monkeypatch):
    from tools import async_delegation
    runner = _turn(monkeypatch, [])
    monkeypatch.setattr(async_delegation, "has_live_for_session", lambda session_key="", **kw: False)
    started = {}

    def subagent_asks_during_the_turn():
        thread, holder, seen = _ask("Check the rollout and report")
        started.update(thread=thread, holder=holder, seen=seen)

    runner._run_conversation_with_approval(_Agent(subagent_asks_during_the_turn), [], None, "hi", None)
    thread = started["thread"]
    assert thread.is_alive(), "the end of the parent's turn withdrew the subagent's prompt"
    mod.resolve_gateway_approval(KEY, "deny", request_id=started["seen"][0]["request_id"])
    thread.join(timeout=10)
    assert started["holder"]["result"]["outcome"] == "denied"
