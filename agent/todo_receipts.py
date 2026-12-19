"""Model-facing receipts for durable plan updates, shared by request construction and preflight."""

import json
from typing import Any


def wire_receipts(messages: list[dict[str, Any]]) -> list[dict[str, Any]]:
    """Shrink successful durable plan writes on request copies only. Reads always return the full list."""
    writes = {}
    projected = messages
    for index, message in enumerate(messages):
        if not isinstance(message, dict):
            continue
        if message.get("role") == "assistant":
            writes.clear()
            for call in message.get("tool_calls") or ():
                if not isinstance(call, dict) or not isinstance(call.get("id"), str):
                    continue
                fn = call.get("function") or {}
                if not isinstance(fn, dict) or fn.get("name") != "todo_list":
                    continue
                try:
                    args = json.loads(fn.get("arguments", ""))
                except (ValueError, TypeError):
                    continue
                if isinstance(args, dict) and args.get("list") in (None, "own") and isinstance(args.get("todos"), list):
                    writes[call["id"]] = args["todos"]
        elif message.get("role") == "tool" and writes:
            call_id = message.get("tool_call_id")
            changed = writes.pop(call_id, None) if isinstance(call_id, str) else None
            content = message.get("content")
            if changed is None or not isinstance(content, str) or len(content) < 4096:
                continue
            try:
                data = json.loads(content)
            except ValueError:
                continue
            if not isinstance(data, dict) or data.get("durable") is not True or data.get("error"):
                continue
            items = data.get("todos")
            if not isinstance(items, list) or not isinstance(data.get("summary"), dict):
                continue
            ids = {item.get("id") for item in items if isinstance(item, dict) and isinstance(item.get("id"), str)}
            if any(not isinstance(item, dict) or not isinstance(item.get("id"), str) or item["id"] not in ids
                   for item in changed):
                continue
            data.pop("todos")
            data["updated"] = [item["id"] for item in changed]
            data["read"] = "Call todo_list without todos for the full plan."
            receipt = json.dumps(data, ensure_ascii=False)
            if len(receipt) < len(content):
                if projected is messages:
                    projected = messages.copy()
                projected[index] = {**message, "content": receipt}
    return projected
