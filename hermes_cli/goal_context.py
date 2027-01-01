"""Separate the user's instructions from the evidence the standing-goal judge weighs."""

from __future__ import annotations

import json
import logging
from datetime import UTC, datetime
from typing import Any

from session_rules.authorship import BY_USER, SUBAGENT_RESULT, TYPED_TEXT, authorship_of

logger = logging.getLogger(__name__)
INPUT_TARGET_CHARS = 48_000


def _text(value: Any) -> str:
    if isinstance(value, list):
        return "\n".join(part["text"] for part in value if isinstance(part, dict) and isinstance(part.get("text"), str))
    return value if isinstance(value, str) else ""


def child_wait_interrupted(db, sid, since):
    try:
        for row in db.messages.user_rows_since(sid, since=since):
            author = authorship_of(row.as_wire_row()) or {}
            if author.get("by") == BY_USER or author.get("kind") == SUBAGENT_RESULT:
                return True
    except Exception:
        logger.debug("goal judge: unable to check child wait", exc_info=True)
    return False


def _instructions(db, sid, since):
    lines = []
    for row in db.messages.user_rows_since(sid, since=since):
        author = authorship_of(row.as_wire_row())
        if row.role == "user" and author and author["by"] == BY_USER:
            text = author.get(TYPED_TEXT, _text(row.content))
            lines.append(f"{datetime.fromtimestamp(row.timestamp, UTC).isoformat()}:\n{text}")
    return "\n\n".join(lines) or "None"


def _outcome(content):
    try:
        result = json.loads(content) if isinstance(content, str) else content
    except ValueError:
        result = None
    if not isinstance(result, dict):
        return "result returned"
    summary = {k: result[k] for k in ("exit_code", "status", "success", "error", "verified", "outcome") if k in result}
    return json.dumps(summary, ensure_ascii=False)[:300] if summary else "result returned"


def recent_activity(rows):
    replies, calls, outcomes = [], [], {}
    for row in reversed(rows):
        if row.get("role") == "tool":
            outcomes[row.get("tool_call_id")] = _outcome(row.get("content"))
        if row.get("role") != "assistant":
            continue
        if len(replies) < 4 and (text := _text(row.get("content"))):
            replies.append(text[:2500])
        for call in reversed(row.get("tool_calls") or []):
            if len(calls) >= 10 or not isinstance(call, dict):
                break
            name = (call.get("function") or {}).get("name")
            calls.append(f"{name}: {outcomes.get(call.get('id'), 'no result seen')}")
        if len(calls) >= 10 and len(replies) >= 4:
            break
    return replies, calls


def _children(sid):
    from tools.async_delegation import _LIVE_STATES, _session_records

    lines = []
    for record in _session_records(_LIVE_STATES, "", "", sid):
        goals = record.get("goals") or [record.get("goal")]
        for i in record.get("task_indexes") or range(len(goals)):
            if i not in (record.get("_finished_children") or {}):
                lines.append(f"{record.get('delegation_id', 'batch')}[{i}]: {goals[i]}")
    return "\n".join(lines) or "None"


def _todos(db, sid):
    todos = (db.sessions.get_todos(sid) or {}).get("todos") or []
    return "\n".join(f"{t.get('status')} ({t.get('owner') or 'parent'}): {t.get('content')}" for t in todos
                     if t.get("status") not in ("completed", "cancelled")) or "None"


def context(db, sid, state, activity, last_response):
    sections = []
    for title, read in (("User messages since goal set (governing, oldest first)", lambda: _instructions(db, sid, state.created_at)),
                        ("Running children and goals (evidence)", lambda: _children(sid)),
                        ("Open todos (evidence)", lambda: _todos(db, sid))):
        try:
            value = read()
        except Exception:
            logger.debug("goal judge: unavailable section %s", title, exc_info=True)
            value = "Unavailable"
        sections.append(f"{title}:\n{value}")
    questions = "\n".join(filter(None, (state.open_question, state.awaiting_user))) or "None"
    sections.append(f"Pending questions to the user (evidence):\n{questions}")
    replies, calls = activity or ([], [])
    sections.append("Recent tool calls and outcomes (evidence):\n" + ("\n".join(reversed(calls)) or "None"))
    return "\n\n".join(sections), [reply for reply in replies if reply != last_response[:2500]][:3]


def with_context(prompt, system, context):
    sections, replies = context
    recent = "Recent agent replies (evidence, newest first):\n"
    remaining = INPUT_TARGET_CHARS - len(system) - len(prompt) - len(sections) - len(recent) - 4
    for reply in replies:
        if len(reply) + 2 > remaining:
            break
        recent += reply + "\n\n"
        remaining -= len(reply) + 2
    return f"{sections}\n\n{recent}\n\n{prompt}"
