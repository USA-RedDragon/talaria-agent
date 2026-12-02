"""A machinery turn the model leaves unanswered stays silent through the gateway's turn runner (#135816).

The agent ends a background-completion / internal-notification turn quietly when the model adds
nothing (``turn_exit_reason == "notification_no_reply"``). The TurnRunner's result projection used
to fill the empty reply with the "Processing completed but no response" notice before the delivery
seam's silence check ran, so every late completion still reached the chat as an error.
"""
from types import SimpleNamespace

import pytest

from gateway.config import Platform
from gateway.response_filters import NOTIFICATION_NO_REPLY_EXIT


def _runner_reply(result):
    from gateway.run_turn_runner import TurnRunner
    from gateway.session import SessionSource
    from gateway.turn_context import TurnContext
    from tests.gateway.test_local_viewer_events_submit import _gateway_runner, _RecordingAgent

    class _Agent(_RecordingAgent):
        def run_conversation(self, message, **kwargs):
            return {"messages": [], "provider": "custom", "model": "m", **result}

    ctx = TurnContext(
        source=SessionSource(platform=Platform.TELEGRAM, chat_id="sid", user_id="u"),
        message="[IMPORTANT: Background process proc_1 completed normally]", history=[], session_id="sid",
        session_key="key", user_config={}, AIAgent=_Agent, resolve_display_setting=lambda *_a: False,
        _run_still_current=lambda: True, _hooks_ref=SimpleNamespace(loaded_hooks=False))
    return TurnRunner(_gateway_runner(), ctx).run_sync()["final_response"]


def test_quiet_machinery_exit_reaches_delivery_empty():
    assert _runner_reply({"final_response": "", "api_calls": 1, "completed": True,
                          "turn_exit_reason": NOTIFICATION_NO_REPLY_EXIT}) == ""


@pytest.mark.parametrize("result", [
    # Work done, no text, any other exit: the user still learns nothing came back.
    {"final_response": "", "api_calls": 1, "completed": True, "turn_exit_reason": "text_response(finish_reason=stop)"},
    # A failed turn carrying the quiet reason is still a failure.
    {"final_response": "", "api_calls": 1, "failed": True, "completed": False,
     "turn_exit_reason": NOTIFICATION_NO_REPLY_EXIT, "error": "boom"},
])
def test_other_empty_results_still_get_a_notice(result):
    assert _runner_reply(result).strip()


def _user(by, kind=None, **extra):
    from agent.authorship import injected, typed
    return {"role": "user", "content": "hi", "display_metadata": {"authorship": injected(kind) if by == "hermes" else typed()}, **extra}


_STOP = "text_response(finish_reason=stop)"


def _empty(messages, **extra):
    return {"final_response": "", "api_calls": 1, "completed": True, "turn_exit_reason": _STOP,
            "messages": messages, **extra}


@pytest.mark.parametrize("kind", ["agent_message", "process_notice", "subagent_result", "cron", "goal",
                                  "leftovers_review"])
def test_injected_turn_left_unanswered_shows_no_warning(kind):
    assert _runner_reply(_empty([_user("hermes", kind)])) == ""


def test_agent_message_turn_ending_quiet_shows_no_warning():
    assert _runner_reply(_empty([_user("hermes", "agent_message")], turn_exit_reason="quiet_end")) == ""


def test_turn_with_tool_calls_and_no_final_text_shows_no_warning():
    rows = [_user("user"), {"role": "assistant", "content": "", "tool_calls": [{"id": "c", "function": {"name": "x"}}]},
            {"role": "tool", "tool_call_id": "c", "content": "ok"}]
    assert _runner_reply(_empty(rows)) == ""


def test_user_turn_with_empty_model_reply_still_warns():
    assert "no response was generated" in _runner_reply(_empty([_user("user")]))


def test_failed_or_partial_injected_turn_still_warns():
    rows = [_user("hermes", "agent_message")]
    assert _runner_reply(_empty(rows, failed=True, completed=False, error="boom")).strip()
    assert _runner_reply(_empty(rows, partial=True, error="truncated")).strip()
