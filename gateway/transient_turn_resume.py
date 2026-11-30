"""Resume a chat turn that ended on a transient provider error (``agent.transient_resume``).

When a gateway turn ends failed with a transient transport verdict after the agent's own retry window, a
resume is scheduled for that chat: after ``agent.transient_resume_delay`` seconds (doubling per attempt) a
producer wake carrying ``RESUME_TEXT`` is committed to the session's FIFO the way a restart continuation is
(``gateway.turn_handoff``), or, on a classic route, admitted as an internal event. At most
``agent.transient_resume_attempts`` resumes follow one another; a human message or a turn that does not end
on a transient failure starts over, and any turn end cancels a resume still waiting. API-server sessions
are never resumed: their client owns the next turn.
"""
from __future__ import annotations

import asyncio
import logging
from typing import Any, Optional

from agent.transient_resume import DISPLAY_TEXT, RESUME_TEXT, delay_for, is_transient_failure, settings

logger = logging.getLogger(__name__)

PRODUCER = "transient-resume"
_sleep = asyncio.sleep


def _settings(runner) -> tuple[int, float]:
    pinned = getattr(runner, "_transient_resume_settings", None)
    if isinstance(pinned, tuple):
        return pinned
    try:
        from gateway.run import _load_gateway_config
        return settings(_load_gateway_config())
    except Exception:
        return settings(None)


def _tasks(runner) -> dict:
    tasks = getattr(runner, "_transient_resume_tasks", None)
    if not isinstance(tasks, dict):
        tasks = runner._transient_resume_tasks = {}
    return tasks


def _counts(runner) -> dict:
    counts = getattr(runner, "_transient_resume_counts", None)
    if not isinstance(counts, dict):
        counts = runner._transient_resume_counts = {}
    return counts


def _is_resume(event) -> bool:
    return getattr(event, "text", None) == RESUME_TEXT


def note_turn_end(runner, event, source, session_key, agent_result) -> Optional[float]:
    """Record a finished turn of ``session_key``; schedule a resume when it ended on a transient provider
    error and the budget allows. Returns the wait before the resume, or None when none was scheduled."""
    tasks, counts = _tasks(runner), _counts(runner)
    pending = tasks.pop(session_key, None)
    if pending is not None and pending is not asyncio.current_task() and not pending.done():
        pending.cancel()
    if not getattr(event, "internal", False) and not _is_resume(event):
        counts.pop(session_key, None)
    if not is_transient_failure(agent_result):
        counts.pop(session_key, None)
        return None
    from gateway.config import Platform
    if getattr(source, "platform", None) == Platform.API_SERVER:
        return None
    attempts, first_delay = _settings(runner)
    attempt = counts.get(session_key, 0) + 1
    if attempt > attempts:
        counts.pop(session_key, None)
        if attempts:
            logger.warning("Turn of %s ended on a transient provider error again; %d automatic resume(s) spent, "
                           "leaving it for the user", session_key, attempts)
        return None
    counts[session_key] = attempt
    wait = delay_for(attempt, first_delay)
    logger.warning("Turn of %s ended on a transient provider error (%s); resuming it automatically in %.0fs "
                   "(%d/%d)", session_key, agent_result.get("failure_reason"), wait, attempt, attempts)
    tasks[session_key] = asyncio.ensure_future(_resume_later(runner, source, session_key, wait))
    return wait


async def _resume_later(runner, source, session_key, wait: float) -> None:
    await _sleep(wait)
    tasks = _tasks(runner)
    if tasks.get(session_key) is asyncio.current_task():
        tasks.pop(session_key, None)
    try:
        result = await _admit(runner, source)
    except Exception:
        logger.warning("Could not queue the automatic resume of %s", session_key, exc_info=True)
        return
    logger.info("Automatic resume of %s after a transient provider error: %s", session_key, result)


async def _admit(runner, source) -> str:
    from gateway import session_automation, wake
    adapter = runner._adapter_for_source(source)
    if adapter is None:
        return "no adapter"
    metadata = {"display_kind": "internal_notification", "display_text": DISPLAY_TEXT}
    if await session_automation.admit_route_wake(runner, adapter, source, RESUME_TEXT, PRODUCER, metadata):
        return "queued"
    if not wake.adapter_supports_push(adapter):
        return "not queued"
    from gateway.platforms.event import MessageEvent, MessageType
    await wake.admit_internal_event(adapter, MessageEvent(
        text=RESUME_TEXT, message_type=MessageType.TEXT, source=source, internal=True))
    return "admitted"
