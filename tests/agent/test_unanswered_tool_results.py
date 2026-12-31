import json
from types import SimpleNamespace

from agent.server_tool_events import ServerToolEvents, attach
from agent.transports.chat_completions import ChatCompletionsTransport
from agent.turn_context import build_api_messages
from tests.agent.test_server_tool_events import _agent


NATIVE = "claude-subscription-directsdk-experimental.native_assistant"


def _wire(agent, messages):
    api, _ = build_api_messages(agent, messages, current_turn_user_idx=0, ext_prefetch_cache=None,
                                plugin_user_context=None, moa_config=None, active_system_prompt="")
    profile = SimpleNamespace(name="claude-pool", native_reasoning_details_type=NATIVE)
    return ChatCompletionsTransport().convert_messages(agent._sanitize_api_messages(api), provider_profile=profile)


def _call(ident):
    return {"id": ident, "type": "function", "function": {"name": "terminal", "arguments": "{}"}}


def test_unanswered_server_search_reported_once_after_parallel_results():
    agent = _agent()
    agent._current_turn_timestamp = 1
    start = ServerToolEvents(agent)
    start.feed(SimpleNamespace(server_tool_events=[{"phase": "start", "id": "srvtoolu_a", "name": "web_search",
                                                   "args": {"query": "example"}}]))
    agent._server_tool_records = start.take(client_tool_calls=True)
    messages = [{"role": "user", "content": "go"}, attach(agent, {
        "role": "assistant", "content": "", "tool_calls": [_call("first"), _call("second")]}),
        {"role": "tool", "tool_call_id": "first", "content": "ok"},
        {"role": "tool", "tool_call_id": "second", "content": "ok"}]
    before = _wire(agent, messages)
    assert len(before) == 4
    agent._server_tool_records = ServerToolEvents(agent).take(client_tool_calls=True)
    messages.extend([attach(agent, {"role": "assistant", "content": "", "tool_calls": [_call("third")]}),
                     {"role": "tool", "tool_call_id": "third", "content": "ok"}])
    wire = _wire(agent, messages)
    assert wire[:4] == before
    assert [m.get("tool_call_id") for m in wire if m["role"] == "tool"][:3] == ["first", "second", "third"]
    assert len(wire) == 8
    call, result = wire[-2:]
    assert call["tool_calls"][0]["function"]["name"] == "web_search"
    assert result["role"] == "tool" and result["tool_call_id"] == call["tool_calls"][0]["id"]
    assert result["is_error"] is True
    assert json.loads(result["content"])["server_tool_id"] == "srvtoolu_a"
    assert json.loads(result["content"])["error"] == "The provider returned no result"
    assert _wire(agent, messages) == wire
    assert len(messages) == 6


def test_interrupted_parallel_call_is_an_error_on_native_replay(monkeypatch):
    import concurrent.futures
    import threading

    from tests.agent.test_tool_call_incremental_persistence import _make_agent, _mock_tool_call
    from tools.interrupt import set_interrupt

    agent = _make_agent()
    agent._current_turn_timestamp = 1
    calls = [_mock_tool_call(name="terminal", call_id=ident) for ident in ("done", "slow")]
    messages = [{"role": "user", "content": "go"},
                {"role": "assistant", "content": "", "tool_calls": [_call(tc.id) for tc in calls]}]
    running = threading.Event()
    release = threading.Event()
    finished = threading.Event()
    wait = concurrent.futures.wait

    def invoke(name, args, task, ident, **kwargs):
        if ident == "slow":
            running.set()
            release.wait(10)
            finished.set()
        return "ok"

    def interrupt(futures, timeout):
        if not agent._interrupt_requested:
            assert running.wait(5)
            assert futures[0].result(timeout=5) is None
            agent.interrupt("changed direction")
        return wait(futures, timeout=0)

    monkeypatch.setattr(agent, "_invoke_tool", invoke)
    monkeypatch.setattr(agent, "_flush_messages_to_session_db", lambda *a, **kw: None)
    monkeypatch.setattr(concurrent.futures, "wait", interrupt)
    try:
        agent._execute_tool_calls_concurrent(SimpleNamespace(tool_calls=calls), messages, "task")
    finally:
        release.set()
        set_interrupt(False)
        agent.clear_interrupt()
    assert finished.wait(5)
    wire = _wire(agent, messages)
    assert [m["tool_call_id"] for m in wire[2:]] == ["done", "slow"]
    assert wire[2]["content"] == "ok" and not wire[2].get("is_error")
    assert "new message" in wire[3]["content"]
    assert wire[3]["is_error"] is True


def test_missing_result_is_an_explicit_error_before_steer():
    agent = _agent()
    agent._current_turn_timestamp = 1
    messages = [{"role": "user", "content": "go"},
                {"role": "assistant", "content": "", "tool_calls": [_call("missing")]},
                {"role": "user", "content": "changed direction"}]
    wire = _wire(agent, messages)
    assert wire[2]["tool_call_id"] == "missing"
    assert json.loads(wire[2]["content"])["success"] is False
    assert wire[2]["is_error"] is True
    assert "is_error" not in ChatCompletionsTransport().convert_messages(agent._sanitize_api_messages(messages))[2]


def test_expired_search_survives_restart_but_a_real_deferred_result_wins():
    agent = _agent()
    agent._current_turn_timestamp = 1
    record = {"id": "srvtoolu_started", "name": "web_search", "args": {"query": "example"}}
    messages = [{"role": "user", "content": "go"},
                {"role": "assistant", "content": "", "tool_calls": [_call("first")],
                 "display_metadata": {"server_tools": [record]}},
                {"role": "tool", "tool_call_id": "first", "content": "ok"},
                {"role": "assistant", "content": "done"}, {"role": "user", "content": "continue"}]
    wire = _wire(agent, messages)
    assert wire[-2].get("is_error") is True
    assert json.loads(wire[-3]["tool_calls"][0]["function"]["arguments"]) == {"query": "example"}
    messages[3]["display_metadata"] = {"server_tools": [dict(record, result="ok", is_error=False)]}
    assert len(_wire(agent, messages)) == len(messages)
