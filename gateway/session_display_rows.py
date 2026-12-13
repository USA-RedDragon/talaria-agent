"""What the owner shows a local session's viewers that is not conversation, stored where it happened.

A slash command with its output and a lifecycle notice (``/goal``'s "Goal achieved") are display-only
rows (agent/display_rows.py): a reload shows them, the model never reads them. The owner's own entries
(``slash.exec``, ``command.dispatch``, ``session.mutate`` compress, the goal judge's verdict) write them
here, through the session's physical target, as a note does (gateway/session_completion_notes.py).
A row that cannot be stored never fails the command that showed it.
"""
from __future__ import annotations

import logging
from functools import partial
from typing import Any, Callable, Optional

logger = logging.getLogger(__name__)


async def _store(authority, session_id: str, write: Callable[[Any, str], Optional[int]]) -> bool:
    try:
        from gateway.session_persistence import authority_persistence
        from gateway.session_runtime_workers import tracked_write
        from gateway.session_viewer_close import _physical_target
        target = _physical_target(authority, session_id)
        row = await tracked_write(authority, partial(write, authority_persistence(authority).messages, target))
        if row is None:
            logger.error("a display row for session %s was not stored (target %s): the write returned no row", session_id, target)
        return row is not None
    except Exception as exc:
        logger.error("failed to store a display row for session %s: %s: %s", session_id, type(exc).__name__, exc,
                     exc_info=True)
        return False


async def record_command(authority, session_id: str, command: str, output: str) -> bool:
    """The typed command line and what it answered, as one row."""
    from agent.display_rows import record_slash_command
    return await _store(authority, session_id, lambda messages, target: record_slash_command(messages, target, command, output))


async def record_notice(authority, session_id: str, text: str) -> bool:
    """A notice the viewers saw live."""
    from agent.display_rows import record_lifecycle_notice
    return await _store(authority, session_id, lambda messages, target: record_lifecycle_notice(messages, target, text))


def compress_report(result: Any) -> str:
    """The text Hermes' clients print after ``/compress`` (the hub's ``compressReport``)."""
    if not isinstance(result, dict):
        return ""
    lines = result.get('lines')
    if isinstance(lines, list) and lines:
        return '\n'.join(str(line) for line in lines)
    summary = result.get('summary')
    if not isinstance(summary, dict):
        return 'Compressed'
    return '\n'.join(str(summary[key]) for key in ('headline', 'token_line', 'note') if summary.get(key))
