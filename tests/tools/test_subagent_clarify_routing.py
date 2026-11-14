"""A background subagent's clarify reaches its parent's chat, and what the child may ask is bounded.

The child asks through the chat's asker (``tools.clarify_gateway``), the answer returns to it, and the questions
of subagents stay on the chat when the turn that spawned them ends.
"""
import json
import threading
from types import SimpleNamespace
from unittest.mock import MagicMock, patch

import pytest

from tools import approval_context
from tools import clarify_gateway as cg
from tools.delegate_tool import _build_child_agent
from tools.delegate_tool_toolsets import _resolve_child_toolsets

KEY = "test-subagent-clarify"
ONE = [{"qid": "q0", "question": "Which one?", "choices": ["a", "b"], "choices_offered": ["a", "b"],
        "multi_select": False}]


@pytest.fixture(autouse=True)
def _clean():
    cg._entries.clear()
    cg._session_index.clear()
    cg._subagent_askers.clear()
    yield
    cg._entries.clear()
    cg._session_index.clear()
    cg._subagent_askers.clear()


def _parent(depth=0, tools=("clarify", "terminal")):
    parent = MagicMock()
    parent.base_url, parent.api_key, parent.provider = "https://openrouter.ai/api/v1", "k", "openrouter"
    parent.api_mode, parent.model, parent.platform = "chat_completions", "anthropic/claude-sonnet-4", "telegram"
    parent.providers_allowed = parent.providers_ignored = parent.providers_order = parent.provider_sort = None
    parent._session_db = None
    parent._delegate_depth = depth
    parent._active_children, parent._active_children_lock = [], threading.Lock()
    parent._print_fn = parent.tool_progress_callback = parent.thinking_callback = None
    parent._oneshot_session = False
    parent.tools = []
    parent.valid_tool_names = set(tools)
    parent.enabled_toolsets = ["hermes-cli"]
    parent.disabled_toolsets = []
    return parent


def _build(parent, goal="Check the rollout and report"):
    with patch("run_agent.AIAgent") as agent_cls:
        agent_cls.return_value = MagicMock()
        _build_child_agent(task_index=0, goal=goal, context=None, toolsets=None, model=None, max_iterations=10,
                           parent_agent=parent, task_count=1, role="leaf")
    return agent_cls.call_args.kwargs


def _asker(replies):
    def ask(questions, goal):
        replies.append((questions, goal))
        return {"answers": {"q0": "b"}, "outcome": "submitted"}
    return ask


def test_a_child_of_a_chat_that_can_show_its_question_may_ask():
    replies = []
    cg.register_subagent_asker(KEY, _asker(replies))
    token = approval_context.set_current_session_key(KEY)
    try:
        kwargs = _build(_parent())
    finally:
        approval_context.reset_current_session_key(token)
    assert "clarify" not in kwargs["disabled_toolsets"]
    assert "cronjob" in kwargs["disabled_toolsets"] and "memory" in kwargs["disabled_toolsets"]
    callback = kwargs["clarify_callback"]
    assert callback is not None
    from tools.clarify_tool import clarify_tool
    result = json.loads(clarify_tool([{"question": "Which one?", "choices": ["a", "b"]}], callback=callback))
    assert result["outcome"] == "submitted"
    assert result["responses"][0]["user_response"] == "b"
    (questions, goal), = replies
    assert goal == "Check the rollout and report"
    assert questions[0]["question"] == "Which one?"


def test_a_child_gets_the_tool_only_where_its_question_can_be_shown():
    token = approval_context.set_current_session_key(KEY)
    try:
        no_asker = _build(_parent())
        cg.register_subagent_asker(KEY, _asker([]))
        nested = _build(_parent(depth=1))
        parent_without_clarify = _build(_parent(tools=("terminal",)))
        joined = _parent()
        joined.tools = [{"type": "function", "function": {
            "name": "delegate_task", "description": "x results return in this tool call"}}]
        with patch("tools.delegate_tool.session_joins_delegation", return_value=True):
            joined_kwargs = _build(joined)
    finally:
        approval_context.reset_current_session_key(token)
    for kwargs in (no_asker, nested, parent_without_clarify, joined_kwargs):
        assert "clarify" in kwargs["disabled_toolsets"]
        assert kwargs["clarify_callback"] is None


def test_the_childs_toolset_has_clarify_only_when_it_may_ask():
    import model_tools
    parent = _parent()

    def names(allow):
        enabled, disabled = _resolve_child_toolsets(parent, None, "leaf", allow_clarify=allow)
        defs = model_tools.get_tool_definitions(enabled_toolsets=enabled, disabled_toolsets=disabled,
                                                quiet_mode=True, skip_tool_search_assembly=True)
        return {d["function"]["name"] for d in defs}
    assert "clarify" in names(True)
    assert "clarify" not in names(False)
    assert {"delegate_task", "memory", "cronjob_manage", "send_message"}.isdisjoint(names(True))


def test_a_question_after_the_chat_lost_its_asker_reads_as_undelivered():
    from tools.delegate_tool_clarify import child_clarify_callback
    cg.register_subagent_asker(KEY, _asker([]))
    callback = child_clarify_callback(KEY, "goal")
    cg.unregister_subagent_asker(KEY)
    reply = callback(ONE)
    assert reply["outcome"] == "undelivered" and "no chat surface" in reply["notice"]


def test_the_goal_is_named_on_one_short_line():
    from tools.delegate_tool_clarify import subagent_label
    assert subagent_label("a\n  b   c") == "a b c"
    assert len(subagent_label("x" * 500)) == 160
    assert subagent_label("") == "subagent"


def test_a_turns_end_keeps_the_questions_of_subagents_and_withdraws_its_own():
    own = cg.register("own", KEY, "Chat question", None)
    sub = cg.register("sub", KEY, "Sub question", ["a", "b"], subagent="check it")
    assert cg.has_subagent_pending(KEY)
    assert cg.clear_session(KEY, keep_subagent=True) == 1
    assert own.event.is_set() and own.response == cg.CANCELLED
    assert not sub.event.is_set() and cg.get_pending("sub") is sub
    assert cg.has_pending(KEY) is False  # a choice card of a subagent takes no typed text
    assert cg.resolve_gateway_clarify("sub", "a")
    assert cg.wait_for_response("sub", timeout=1) == "a"
    assert not cg.has_subagent_pending(KEY)


def test_a_new_chat_or_shutdown_still_cancels_a_subagents_question():
    sub = cg.register("sub", KEY, "Sub question", ["a", "b"], subagent="check it")
    assert cg.clear_session(KEY) == 1
    assert sub.response == cg.CANCELLED


def _answer_typed(key, text):
    """What the gateway's inbound path does with a typed message (gateway/run_inbound.py)."""
    pending = cg.get_pending_for_session(key, include_choice_prompts=True)
    return cg.TEXT_NO_PENDING if pending is None else cg.attempt_text_response(pending.clarify_id, text)


def test_typed_text_answers_a_subagents_open_question_but_never_cancels_its_choice_card():
    choice = cg.register("choice", KEY, "Pick", ["a", "b"], subagent="check it")
    assert cg.get_pending_for_session(KEY, include_choice_prompts=True) is None
    assert _answer_typed(KEY, "some message for the chat") == cg.TEXT_NO_PENDING
    assert not choice.event.is_set()
    cg.clear_session(KEY)
    open_ended = cg.register("open", KEY, "Why?", None, subagent="check it")
    assert cg.get_pending_for_session(KEY, include_choice_prompts=True) is open_ended
    assert cg.get_pending_for_session(KEY, include_choice_prompts=True, include_subagent=False) is None
    assert _answer_typed(KEY, "because") == cg.TEXT_RESOLVED
    assert open_ended.response == "because"
