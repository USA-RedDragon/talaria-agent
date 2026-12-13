"""Rows for what the person saw that is not conversation: a slash command with its output, a lifecycle notice.

They are stored as ``user``-role rows of a Hermes authorship kind (never the user's), kept as display-only
history (``messages.append_display_only``), so a reload shows them where they happened and the model never
reads them.
"""

from __future__ import annotations

import logging
from typing import Any, Optional

from session_rules.authorship import LIFECYCLE_NOTICE, SLASH_COMMAND

logger = logging.getLogger(__name__)

SLASH_COMMAND_DISPLAY_KIND = SLASH_COMMAND
LIFECYCLE_NOTICE_DISPLAY_KIND = LIFECYCLE_NOTICE
# Longest output kept on a row: a command's answer is a short report, never a document.
_MAX_OUTPUT = 20000


def record_slash_command(messages: Any, session_id: str, command: str, output: str) -> Optional[int]:
    """The command line (the row's content) and its output (``display_metadata.output``), as one row."""
    command, output = (command or "").strip(), (output or "")
    if not command or not session_id:
        return None
    return _append(messages, session_id, command, SLASH_COMMAND_DISPLAY_KIND, {"output": output[:_MAX_OUTPUT]}, SLASH_COMMAND)


def record_lifecycle_notice(messages: Any, session_id: str, text: str) -> Optional[int]:
    """A notice the turn showed live (a safety refusal, say), where it happened."""
    text = (text or "").strip()
    if not text or not session_id:
        return None
    return _append(messages, session_id, text, LIFECYCLE_NOTICE_DISPLAY_KIND, {}, LIFECYCLE_NOTICE)


def _append(messages: Any, session_id: str, content: str, display_kind: str, metadata: dict, kind: str) -> Optional[int]:
    try:
        return int(messages.append_display_only(session_id, content, display_kind, metadata, kind))
    except Exception as exc:
        # A notice that could not be stored must never fail the command or the turn that showed it.
        logger.error("failed to store a %s row for session %s: %s: %s", display_kind, session_id, type(exc).__name__, exc,
                     exc_info=True)
        return None
