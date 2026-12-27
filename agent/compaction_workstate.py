"""The in-flight work state a compaction restores by code, never by the summary model.

A summary can drop what the agent was doing: the user's last request, the step it announced, the command it
started in the background, the subagent it is waiting on, the ordered plan it wrote and that plan's gates, the
open items it listed, the questions it is waiting on, the tools it built, its subagents' results, and the goal
(with its criteria and gates) set for the chat. Those are known exactly at the boundary, so Hermes copies them
to the end of the new context (after the todo list, in the same trailing user row). The block is replaced,
never stacked, at the next compaction; the parts read from the transcript (``compaction_workstate_parts``)
are parsed back from the old block, so they survive later compactions until a newer one replaces them.
"""

from __future__ import annotations

import logging
import time
from typing import Any

from session_rules.turns import is_compaction_summary_message

logger = logging.getLogger("agent.compaction_workstate")

WORKSTATE_HEADING = "[Where the work stood when the context was compacted — copied by Hermes from the live state]"
WORKSTATE_END = "[End of the copied work state]"
REQUEST_MAX_CHARS = 4000
LAST_MESSAGE_MAX_CHARS = 1500
PROC_OUTPUT_MAX_CHARS = 600
PROC_COMMAND_MAX_CHARS = 300
MAX_ITEMS = 8
SMALL_TRANSCRIPT_TOKENS = 20_000


def _clip(text: str, limit: int) -> str:
    text = (text or "").strip()
    return text if len(text) <= limit else text[:limit].rstrip() + " …(cut)"


def _running_processes(agent: Any) -> list:
    """Background processes this chat started that still run."""
    from tools.process_registry import process_registry

    owners = {str(o) for o in (getattr(agent, "task_id", ""), getattr(agent, "session_id", ""),
                               *(getattr(agent, "_process_owner_task_ids", None) or ())) if o}
    found: dict[str, Any] = {}
    for owner in sorted(owners):
        for session in process_registry.running_owned_by(owner):
            found.setdefault(session.id, session)
    return list(found.values())


def _open_subagents(agent: Any) -> list[dict[str, Any]]:
    """Subagents of this chat that still run."""
    from tools.delegate_tool_registry import _list_payload

    return _list_payload(agent)["subagents"]


def _last_user_request(messages: list[dict[str, Any]]) -> str:
    from agent.conversation_compression import _is_real_user_message, _message_text

    for msg in reversed(messages):
        if isinstance(msg, dict) and msg.get("role") == "user" and _is_real_user_message(msg):
            if msg.get("display_kind") == "steer":
                from agent.conversation_compression_scaffolding import user_authored_text
                return user_authored_text(msg) or ""
            text = _message_text(msg)
            from tools.todo_tool import TODO_INJECTION_HEADER

            for head in (WORKSTATE_HEADING, TODO_INJECTION_HEADER):
                cut = text.find(head)
                text = text[:cut] if cut >= 0 else text
            return text.strip()
    return ""


def _last_agent_message(messages: list[dict[str, Any]]) -> str:
    from agent.conversation_compression import _message_text

    for msg in reversed(messages):
        if isinstance(msg, dict) and msg.get("role") == "assistant" and not is_compaction_summary_message(msg):
            text = _message_text(msg).strip()
            if text:
                return text
    return ""


def _started(ts: float) -> str:
    try:
        return time.strftime("%Y-%m-%d %H:%M", time.localtime(float(ts))) if ts else "unknown"
    except (TypeError, ValueError, OverflowError, OSError):
        return "unknown"


def build(agent: Any, messages: list[dict[str, Any]], kept: list[dict[str, Any]] | None = None) -> str:
    """The work-state block for the compaction of *messages* (the whole transcript before it), or ``""`` when
    there is nothing to say. A request or agent message still whole in *kept* (the new context) is not copied."""
    from agent.conversation_compression import _message_text

    kept_text = "\n".join(_message_text(m) for m in (kept or []) if isinstance(m, dict))
    lines: list[str] = []
    from agent.model_metadata import estimate_messages_tokens_rough

    # A short transcript keeps its last turns whole; copying them would only make the result larger.
    small = estimate_messages_tokens_rough(messages) < SMALL_TRANSCRIPT_TOKENS
    request = "" if small else _last_user_request(messages)
    if request and request in kept_text:
        request = ""
    if request:
        lines.append("Current request (the user's last message, verbatim):\n" + _clip(request, REQUEST_MAX_CHARS))
    last = "" if small else _last_agent_message(messages)
    if last and last.strip() in kept_text:
        last = ""
    if last:
        lines.append("Your last message before the compaction (its next step is yours to carry out):\n"
                     + _clip(last, LAST_MESSAGE_MAX_CHARS))
    lines += _parts(messages, kept_text, results_only=small, parent_agent=agent)
    for label, getter, render in (
        ("Background processes still running (poll or wait on them; do not start them again)",
         _running_processes, _render_process),
        ("Subagents still running (their results arrive on their own; do not dispatch them again)",
         _open_subagents, _render_subagent),
    ):
        try:
            items = getter(agent)
        except Exception:  # health: allow BLE001 -- the work state must never cost a compaction
            logger.warning("Reading %s failed; left out of the work state", label.split(" (")[0], exc_info=True)
            continue
        if items:
            shown = items if render is _render_subagent else items[:MAX_ITEMS]
            extra = f"\n- … and {len(items) - len(shown)} more" if len(items) > len(shown) else ""
            lines.append(label + ":\n" + "\n".join(render(i) for i in shown) + extra)
    goal = _goal_block(agent)
    if goal:
        lines.append(goal)
    if not lines:
        return ""
    return WORKSTATE_HEADING + "\n" + "\n\n".join(lines) + "\n" + WORKSTATE_END


def previous_block(messages: list[dict[str, Any]]) -> str:
    """The body of the newest work-state block in *messages* (``""`` when there is none)."""
    from agent.conversation_compression import _message_text

    for msg in reversed(messages):
        if not isinstance(msg, dict) or msg.get("role") != "user":
            continue
        text = _message_text(msg) or ""
        start = text.rfind(WORKSTATE_HEADING)
        if start >= 0:
            end = text.find(WORKSTATE_END, start)
            return text[start + len(WORKSTATE_HEADING):end if end >= 0 else len(text)]
    return ""


def _parts(messages: list[dict[str, Any]], kept_text: str, *, results_only: bool, parent_agent: Any) -> list[str]:
    from agent import compaction_workstate_parts as wp

    try:
        old = previous_block(messages)
        parts = wp.merge(wp.from_messages(messages, parent_agent=parent_agent), wp.parse(old) if old else wp.Parts())
        if results_only:
            parts = wp.Parts(results=parts.results)
        return wp.drop_kept(parts, kept_text).render()
    except Exception:  # health: allow BLE001 -- the work state must never cost a compaction
        logger.warning("Reading the plan, open items and built tools failed; left out of the work state",
                       exc_info=True)
        return []


GOAL_LABEL = "The goal set for this chat (from the goal store; a goal is done only when its gates pass):"


def _goal_block(agent: Any) -> str:
    """The chat's active or paused goal with its criteria and gates, rendered from the goal store."""
    try:
        from hermes_cli import goals

        ids = getattr(goals, "agent_goal_session_ids", None)
        sids = [str(i) for i in (ids(agent) if callable(ids) else ()) if i] or [str(getattr(agent, "session_id", "") or "")]
        state = next((s for s in (goals.load_goal(sid) for sid in dict.fromkeys(sids) if sid) if s is not None), None)
        if state is None or state.status not in ("active", "paused"):
            return ""
        body = _render_goal(state)
        plan = getattr(goals, "render_goal", None)  # the goal plan's steps and edit gates, where goals keep them
        extra = plan(state) if callable(plan) else ""
        if extra:
            body = f"{body}\n{extra}"
        return f"{GOAL_LABEL}\n{body}" if body else ""
    except Exception:  # health: allow BLE001 -- the work state must never cost a compaction
        logger.warning("Reading the goal failed; left out of the work state", exc_info=True)
        return ""


def _render_goal(state: Any) -> str:
    lines = [f"- Goal ({state.status}): {_clip(state.goal, 1000)}"]
    if state.has_contract():
        lines.append(state.contract.render_block())
    for i, text in enumerate(state.subgoals or [], start=1):
        lines.append(f"- Criterion {i}: {_clip(text, 300)}")
    for gate in state.gates or []:
        last = ("not run yet" if gate.last_exit_code is None
                else ("passed" if gate.last_exit_code == 0 else f"failed with exit {gate.last_exit_code}"))
        lines.append(f"- Gate: `{_clip(gate.command, 300)}` must pass (last run: {last}, {gate.attempts} attempts)")
    if state.paused_reason:
        lines.append(f"- Paused: {_clip(state.paused_reason, 300)}")
    return "\n".join(lines)


def _render_process(session: Any) -> str:
    out = _clip(str(getattr(session, "output_buffer", "") or "")[-PROC_OUTPUT_MAX_CHARS * 2:], PROC_OUTPUT_MAX_CHARS)
    out = ("; last output: " + out.replace("\n", " | ")) if out else ""
    return (f"- {session.id} (pid {getattr(session, 'pid', None)}, started {_started(getattr(session, 'started_at', 0))}): "
            f"`{_clip(str(session.command), PROC_COMMAND_MAX_CHARS)}`{out}")


def _render_subagent(record: dict[str, Any]) -> str:
    goal = " ".join(str(record.get("goal") or "").split())
    current = (record.get("todo") or {}).get("current") or []
    if current:
        goal = " ".join(str(current[0].get("content") or goal).split())
    return f"- {record.get('subagent_id')} ({record.get('status') or 'running'}): {_clip(goal, 100)}"


def strip(content: Any) -> Any:
    """*content* without any work-state block (str, or a list of text parts)."""
    if isinstance(content, str):
        while (start := content.find(WORKSTATE_HEADING)) >= 0:
            end = content.find(WORKSTATE_END, start)
            content = (content[:start].rstrip() + content[end + len(WORKSTATE_END):]) if end >= 0 else content[:start].rstrip()
        return content
    if isinstance(content, list):
        return [({**p, "text": strip(p["text"])} if isinstance(p, dict) and isinstance(p.get("text"), str) else p)
                for p in content]
    return content


def fold(agent: Any, compressed: list[dict[str, Any]], messages: list[dict[str, Any]]) -> None:
    """Replace any earlier work-state block in *compressed* with a fresh one, at the end (in place)."""
    from agent.authorship import COMPACTION, injected, user_row
    from agent.context_compressor import _append_text_to_content
    from agent.conversation_compression import _message_text, _replace_message_content

    for i in range(len(compressed) - 1, -1, -1):
        msg = compressed[i]
        if not isinstance(msg, dict) or msg.get("role") != "user":
            continue
        old = msg.get("content")
        new = strip(old)
        if new == old:
            continue
        if msg.get("_workstate_synthetic") and not _message_text({"role": "user", "content": new}).strip():
            compressed.pop(i)
        else:
            _replace_message_content(msg, new)
    block = build(agent, messages, compressed)
    if not block:
        return
    tail = compressed[-1] if compressed and isinstance(compressed[-1], dict) else None
    if tail is not None and tail.get("role") == "user":
        existing = tail.get("content")
        _replace_message_content(tail, _append_text_to_content(existing, f"\n\n{block}" if existing else block))
    else:
        compressed.append(user_row(block, injected(COMPACTION), _workstate_synthetic=True))
