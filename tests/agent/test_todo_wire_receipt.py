import json
from types import SimpleNamespace

from agent.usage_anchor import anchored_context_tokens, capture_usage_anchor
from agent.turn_context import build_api_messages
from tools.todo_tool import result_json


def test_large_durable_write_uses_a_receipt_on_wire_only():
    agent = SimpleNamespace(api_mode="chat_completions", ephemeral_system_prompt=None,
                            _current_turn_timestamp=10000.0, _should_sanitize_tool_calls=lambda: False,
                            _copy_reasoning_content_for_api=lambda a, b: None)
    todos = [{"id": str(i), "content": "A" * 180, "status": "pending"} for i in range(150)]
    response = result_json(todos, 123, durable=True)
    messages = [{"role": "user", "content": "Continue"}]
    for i, args in enumerate([{"merge": True, "todos": [todos[-1]]}, {}]):
        call = {"id": str(i), "type": "function", "function": {"name": "todo_list", "arguments": json.dumps(args)}}
        messages.extend([{"role": "assistant", "content": "", "tool_calls": [call]},
                         {"role": "tool", "name": "todo_list", "tool_call_id": str(i), "content": response}])
    anchor = capture_usage_anchor(5000, 100, messages[:1])
    assert anchored_context_tokens(messages[:3], anchor) < 5500
    for idx in (0, 5):
        wire, _ = build_api_messages(agent, messages, current_turn_user_idx=idx, ext_prefetch_cache="",
                                     plugin_user_context="", moa_config=None, active_system_prompt="")
        assert len(wire[2]["content"]) < 1000
        assert json.loads(wire[2]["content"])["summary"]["total"] == 150
        assert json.loads(wire[2]["content"])["updated"] == ["149"]
        assert messages[2]["content"] == wire[4]["content"] == response
        if idx == 0:
            messages.append({"role": "user", "content": "Next"})
