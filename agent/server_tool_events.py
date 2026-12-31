"""Tool calls a provider ran on its own side, inside the model request (Anthropic's web search through a
subscription connector).

A provider stream may carry ``delta.server_tool_events``: a list of ``{"phase": "start", "id", "name", "args"}``
and ``{"phase": "complete", "id", "name", "result", "is_error"}`` items. Hermes never runs these calls and never
sends them back as tool calls (the provider replays its own blocks); it shows each one as a tool card while the
reply streams, and keeps them in the assistant row's ``display_metadata`` so a transcript read shows the same
cards.
"""

from __future__ import annotations

import json
import logging
from typing import Any

logger = logging.getLogger(__name__)

# The assistant row's ``display_metadata`` key: the server-side calls of that reply, in order.
SERVER_TOOLS = "server_tools"
# The result of a call the provider never ran. Anthropic defers a search the model starts next to a client tool
# call, and has been seen to drop it and search again in the next reply instead.
NOT_RUN = json.dumps({"success": False, "error": "The provider returned no result"})


def _events(delta: Any) -> list:
    events = getattr(delta, "server_tool_events", None)
    if events is None and isinstance(getattr(delta, "model_extra", None), dict):
        events = delta.model_extra.get("server_tool_events")
    return events if isinstance(events, list) else []


def _call(callback, label: str, *args, **kwargs) -> None:
    if not callback:
        return
    try:
        callback(*args, **kwargs)
    except Exception as error:  # a display hook must never end the stream
        logger.debug("%s callback error: %s", label, error)


class ServerToolEvents:
    """The server-side tool calls of one streamed reply: cards as they happen, records for the stored row."""

    def __init__(self, agent):
        self.agent = agent
        self.records: dict[str, dict] = {}
        # Calls of earlier replies still waiting for a result.
        self.pending: dict[str, dict] = dict(getattr(agent, "_server_tool_pending", None) or {})

    def feed(self, delta: Any) -> None:
        for event in _events(delta):
            if not isinstance(event, dict) or not isinstance(event.get("id"), str) or not event["id"]:
                continue
            call_id, name = event["id"], str(event.get("name") or "server_tool")
            if event.get("phase") == "start":
                args = event.get("args") if isinstance(event.get("args"), dict) else {}
                self.records[call_id] = {"id": call_id, "name": name, "args": args}
                from agent.display import build_tool_preview
                try:
                    preview = build_tool_preview(name, args)
                except Exception:
                    preview = None
                _call(self.agent.tool_progress_callback, "Tool progress", "tool.started", name, preview, args)
                _call(getattr(self.agent, "tool_start_callback", None), "Tool start", call_id, name, args)
            elif event.get("phase") == "complete":
                result = event.get("result") if isinstance(event.get("result"), str) else ""
                self._complete(call_id, name, result, bool(event.get("is_error")))

    def _complete(self, call_id: str, name: str, result: str, is_error: bool) -> None:
        earlier = self.pending.pop(call_id, None)
        record = self.records.setdefault(call_id, {"id": call_id, "name": (earlier or {}).get("name") or name})
        record.update(result=result, is_error=is_error)
        args = record.get("args") or (earlier or {}).get("args") or {}
        _call(self.agent.tool_progress_callback, "Tool progress", "tool.completed", record["name"], None, None,
              duration=None, is_error=is_error, result=result)
        _call(getattr(self.agent, "tool_complete_callback", None), "Tool complete", call_id, record["name"],
              args, result)

    def _unanswered(self, call_id: str, record: dict) -> None:
        self._complete(call_id, record["name"], NOT_RUN, True)
        self.records[call_id]["unanswered"] = True

    def take(self, *, client_tool_calls: bool = False) -> list[dict]:
        """This reply's records. A call of an earlier reply that this one did not answer never ran; one of this
        reply waits for the next reply only when this one ends in client tool calls."""
        for call_id, record in list(self.pending.items()):
            self._unanswered(call_id, record)
        waiting = {}
        for call_id, record in list(self.records.items()):
            if "result" not in record:
                if client_tool_calls:
                    waiting[call_id] = record
                else:
                    self._unanswered(call_id, record)
        self.agent._server_tool_pending = waiting
        return list(self.records.values())


def attach(agent, msg: dict) -> dict:
    """Move the server-side calls of the reply just streamed onto its assistant row."""
    records = getattr(agent, "_server_tool_records", None)
    agent._server_tool_records = None
    if records:
        metadata = msg.get("display_metadata")
        msg["display_metadata"] = {**(metadata if isinstance(metadata, dict) else {}), SERVER_TOOLS: records}
    return msg


def wire_failures(history: list, messages: list) -> list:
    """Report expired server calls after the closing reply's client results, without editing signed replay."""
    additions = {}
    pending = {}
    seen = set()
    for index, row in enumerate(history):
        if row.get("role") != "assistant":
            continue
        waiting = {}
        for record in _records(row):
            ident = record["id"]
            if record.get("unanswered"):
                pending.setdefault(ident, record)
            elif "result" in record:
                pending.pop(ident, None)
            elif "args" in record:
                waiting[ident] = record
        if pending:
            after = index + 1
            while after < len(messages) and messages[after].get("role") == "tool":
                after += 1
            for ident, record in pending.items():
                if ident not in seen:
                    seen.add(ident)
                    additions.setdefault(after, []).append(record)
        pending = waiting
    if not additions:
        return messages
    out = []
    for index, message in enumerate(messages, 1):
        out.append(message)
        if index not in additions:
            continue
        calls, results = [], []
        for record in additions[index]:
            ident = "failure_" + record["id"]
            name = record["name"]
            function = {"name": name, "arguments": json.dumps(record.get("args") or {})}
            calls.append({"type": "function", "id": ident, "function": function})
            failure = {**json.loads(NOT_RUN), "server_tool_id": record["id"]}
            if name == "web_search":
                failure["hint"] = "Retry the search on its own, without other tools."
            results.append({"role": "tool", "tool_call_id": ident, "content": json.dumps(failure), "_tool_error": True})
        out.append({"role": "assistant", "content": "", "tool_calls": calls})
        out.extend(results)
    return out


def display_rows(history: list) -> dict[int, list[dict]]:
    """Tool rows to show before each stored row that holds server-side calls, keyed by its index in *history*.

    A call whose result came in a later reply (the provider ran it after a client tool) is shown once, where it
    started, with that result."""
    results: dict[str, dict] = {}
    for row in history:
        for record in _records(row):
            if "result" in record:
                results[record["id"]] = record
    started = {r["id"] for row in history for r in _records(row) if "args" in r}
    shown: set[str] = set()
    rows: dict[int, list[dict]] = {}
    for index, row in enumerate(history):
        for record in _records(row):
            call_id = record["id"]
            if call_id in shown or ("args" not in record and call_id in started):
                continue
            shown.add(call_id)
            done = results.get(call_id, record)
            item = {"role": "tool", "name": record.get("name") or "server_tool", "tool_call_id": call_id,
                    "args": record.get("args") or {}, "display_metadata": {"server_tool": True},
                    "content": done.get("result", NOT_RUN)}
            if isinstance(row.get("timestamp"), (int, float)):
                item["timestamp"] = float(row["timestamp"])
            rows.setdefault(index, []).append(item)
    return rows


def _records(row: Any) -> list[dict]:
    metadata = row.get("display_metadata") if isinstance(row, dict) and row.get("role") == "assistant" else None
    records = metadata.get(SERVER_TOOLS) if isinstance(metadata, dict) else None
    return [r for r in records if isinstance(r, dict) and isinstance(r.get("id"), str)] if isinstance(records, list) else []
