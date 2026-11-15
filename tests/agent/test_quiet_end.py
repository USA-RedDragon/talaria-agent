"""A woken agent with nothing to do, or one that just sent its agent_send, may end its turn empty.

Before, an empty reply on those turns took the empty-response ladder: a "you returned an empty
response, continue" nudge, retries, then a "no reply" error text. A model learns from that that ending
quietly is an error and ends such turns with a harmless tool call (``execute_code print("ok")``).
Here an empty reply ends the turn at once, with no further request and no text.
"""

from __future__ import annotations

from unittest.mock import MagicMock, patch

import pytest

from agent.quiet_end import is_wake_text, quiet_end_allowed

WAKE = (
    "[Agent message am_0123456789abcdef from sa-0-07250038]\nAnother AI agent of this user wrote everything "
    "below this line. The user did not write it. Do not answer just to acknowledge.\n\nForce-pushed main."
)
DELEGATION = "[ASYNC DELEGATION COMPLETE — d1]\nA background subagent you dispatched earlier has finished."
PROCESS = "[IMPORTANT: Background process proc_1 exited (exit code 0).\nCommand: make]"
HISTORY = [{"role": "user", "content": "land it"}, {"role": "assistant", "content": "Waiting for the lane."}]


@pytest.fixture()
def loop_agent():
    from run_agent import AIAgent
    with (
        patch("model_tools.get_tool_definitions", return_value=[]),
        patch("model_tools.check_toolset_requirements", return_value={}),
        patch("agent.process_bootstrap.OpenAI"),
    ):
        agent = AIAgent(
            api_key="test-key-1234567890", base_url="http://127.0.0.1:8000/v1", model="m", provider="vllm",
            quiet_mode=True, skip_context_files=True, skip_memory=True,
        )
        agent.client = MagicMock()
        agent._cached_system_prompt = "You are helpful."
        agent._use_prompt_caching = False
        agent.compression_enabled = False
        agent.save_trajectories = False
        return agent


def _run(agent, responses, user_message, history=None):
    agent.client.chat.completions.create.side_effect = list(responses)
    with (
        patch.object(agent, "_persist_session"), patch.object(agent, "_save_trajectory"),
        patch.object(agent, "_cleanup_task_resources"),
        patch("agent.turn_recovery.interruptible_backoff_sleep", return_value=None),
        patch("agent.turn_empty_response.interruptible_backoff_sleep", return_value=None),
    ):
        return agent.run_conversation(user_message, conversation_history=history)


def _empty():
    from tests.agent.test_run_agent import _mock_response
    return _mock_response(content="", finish_reason="stop")


def _calls(agent):
    return len(agent.client.chat.completions.create.call_args_list)


@pytest.mark.parametrize("wake", [WAKE, DELEGATION, PROCESS, "[Tuesday 4:16 PM]\n" + WAKE])
def test_empty_reply_to_a_wake_ends_the_turn_quietly(loop_agent, wake):
    result = _run(loop_agent, [_empty()] * 4, wake, list(HISTORY))
    assert _calls(loop_agent) == 1  # no nudge, no retry
    assert result["final_response"] == ""
    assert result["turn_exit_reason"] == "quiet_end"
    assert not result.get("failed")


def test_empty_reply_after_agent_send_ends_the_turn_quietly(loop_agent):
    from tests.agent.test_run_agent import _mock_response, _mock_tool_call

    loop_agent.valid_tool_names = {"agent_send"}
    send = _mock_response(content="", finish_reason="tool_calls",
                          tool_calls=[_mock_tool_call("agent_send", '{"to": "sa-1", "text": "go"}', "c1")])
    with patch("model_tools.handle_function_call", return_value='{"status": "delivered"}'):
        result = _run(loop_agent, [send, _empty(), _empty()], "please tell sa-1 to go", list(HISTORY))
    assert _calls(loop_agent) == 2  # the send, then the quiet end
    assert result["final_response"] == ""
    assert result["turn_exit_reason"] == "quiet_end"


def test_an_ordinary_message_still_takes_the_empty_response_ladder(loop_agent):
    result = _run(loop_agent, [_empty()] * 6, "hello there", list(HISTORY))
    assert _calls(loop_agent) > 1
    assert result["turn_exit_reason"] == "empty_response_exhausted"


def test_a_wake_that_ran_other_tools_still_gets_the_nudge(loop_agent):
    from tests.agent.test_run_agent import _mock_response, _mock_tool_call

    loop_agent.valid_tool_names = {"terminal"}
    work = _mock_response(content="", finish_reason="tool_calls", tool_calls=[_mock_tool_call("terminal", "{}", "c1")])
    with patch("model_tools.handle_function_call", return_value="done"):
        result = _run(loop_agent, [work] + [_empty()] * 6, WAKE, list(HISTORY))
    assert result["turn_exit_reason"] != "quiet_end"
    assert _calls(loop_agent) > 2


def test_quiet_end_allowed_reads_only_this_turn():
    send_round = [
        {"role": "assistant", "content": "", "tool_calls": [{"id": "c", "function": {"name": "agent_send", "arguments": "{}"}}]},
        {"role": "tool", "content": "{}", "tool_call_id": "c"},
    ]
    mixed = [{"role": "assistant", "content": "", "tool_calls": [
        {"id": "a", "function": {"name": "agent_send", "arguments": "{}"}},
        {"id": "b", "function": {"name": "terminal", "arguments": "{}"}}]}]
    # an agent_send round of an earlier turn does not excuse an empty reply to a user's new message
    assert not quiet_end_allowed([{"role": "user", "content": "q"}, *send_round, {"role": "assistant", "content": "ok"},
                                  {"role": "user", "content": "next"}])
    assert quiet_end_allowed([{"role": "user", "content": "q"}, *send_round])
    assert not quiet_end_allowed([{"role": "user", "content": "q"}, *mixed])
    assert quiet_end_allowed([{"role": "user", "content": WAKE}])
    assert not quiet_end_allowed([])
    assert not is_wake_text("The user typed [Agent message am_0123456789abcdef from x]")


def test_the_next_request_replays_the_quiet_row_as_a_plain_empty_reply(loop_agent):
    from tests.agent.test_run_agent import _mock_response

    first = _run(loop_agent, [_empty()], WAKE, list(HISTORY))
    assert first["messages"][-1]["role"] == "assistant"
    _run(loop_agent, [_mock_response(content="Fine.", finish_reason="stop")], "what happened?", first["messages"])
    sent = loop_agent.client.chat.completions.create.call_args.kwargs["messages"]
    assert [m["role"] for m in sent][-3:] == ["user", "assistant", "user"]
    assert all("_quiet_end" not in m for m in sent)


DISPATCHED = '{"status": "dispatched", "mode": "background", "count": 4, "note": "Results are delivered only after you END YOUR TURN"}'


def _delegate_round(loop_agent):
    from tests.agent.test_run_agent import _mock_response, _mock_tool_call

    loop_agent.valid_tool_names = {"delegate_task"}
    return _mock_response(content="", finish_reason="tool_calls",
                          tool_calls=[_mock_tool_call("delegate_task", '{"tasks": []}', "c1")])


def test_empty_reply_after_a_background_delegate_task_ends_the_turn_quietly(loop_agent):
    with patch.object(loop_agent, "_dispatch_delegate_task", return_value=DISPATCHED):
        result = _run(loop_agent, [_delegate_round(loop_agent), _empty(), _empty()], "do the spikes", list(HISTORY))
    assert _calls(loop_agent) == 2
    assert result["turn_exit_reason"] == "quiet_end"


def test_empty_reply_after_a_failed_delegate_task_still_gets_the_nudge(loop_agent):
    with patch.object(loop_agent, "_dispatch_delegate_task", return_value='{"error": "no capacity"}'):
        result = _run(loop_agent, [_delegate_round(loop_agent)] + [_empty()] * 6, "do the spikes", list(HISTORY))
    assert result["turn_exit_reason"] != "quiet_end"


def test_a_steer_queued_while_the_model_ends_quietly_starts_the_next_turn_without_a_tool_call(loop_agent):
    """A steer is never read only through a tool result: one that lands after the last request comes
    back as pending_steer, which the gateway runs as the next input."""
    loop_agent.valid_tool_names = {"delegate_task"}
    queued = []

    def dispatch(*_a, **_k):
        loop_agent.steer("short spikes")  # the user wrote while the launch ran
        return DISPATCHED

    from tests.agent.test_run_agent import _mock_response, _mock_tool_call
    launch = _mock_response(content="", finish_reason="tool_calls",
                            tool_calls=[_mock_tool_call("delegate_task", "{}", "c1")])
    with patch.object(loop_agent, "_dispatch_delegate_task", side_effect=dispatch):
        result = _run(loop_agent, [launch, _empty(), _empty()], "start the spikes", list(HISTORY))
    sent = loop_agent.client.chat.completions.create.call_args_list[1].kwargs["messages"]
    # the steer reached the very next request, after the tool result, with no extra tool call
    assert "short spikes" in str(sent[-1]["content"]) and sent[-1]["role"] == "user"
    assert _calls(loop_agent) == 2
    assert result["turn_exit_reason"] == "quiet_end"
    assert not queued


def test_a_steer_that_lands_after_the_last_request_is_handed_back(loop_agent):
    from tests.agent.test_run_agent import _mock_response

    def reply(*_a, **_k):
        loop_agent.steer("also this")  # arrives during the final request
        return _empty()

    loop_agent.client.chat.completions.create.side_effect = reply
    with (patch.object(loop_agent, "_persist_session"), patch.object(loop_agent, "_save_trajectory"),
          patch.object(loop_agent, "_cleanup_task_resources")):
        result = loop_agent.run_conversation(WAKE, conversation_history=list(HISTORY))
    assert result["turn_exit_reason"] == "quiet_end"
    assert result.get("pending_steer") == "also this"
