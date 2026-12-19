"""Project the delegation inbox onto an inference, not onto its transcript."""

import logging
from typing import Any

from agent.message_sanitization import _sanitize_surrogates

logger = logging.getLogger(__name__)


def read_pending_reminder(agent: Any) -> str:
    """Read the current inbox without consuming it. A broken inbox must not block a turn."""
    try:
        from tools.delegation_inbox import pending_reminder

        text = pending_reminder(agent)
        return _sanitize_surrogates(text.strip()) if isinstance(text, str) else ""
    except ModuleNotFoundError as exc:
        # The inbox and its consumer can be wired/rolled out independently.
        if exc.name != "tools.delegation_inbox":
            logger.debug("Delegation inbox unavailable", exc_info=True)
        return ""
    except Exception:
        logger.debug("Delegation reminder lookup failed", exc_info=True)
        return ""


def reminder_tokens(text: str) -> int:
    """Rough extra input: the text plus a small allowance for the wire carrier."""
    from agent.model_metadata import estimate_tokens_rough

    return estimate_tokens_rough(text) + 4 if text else 0


def append_wire_reminder(payload: dict, mode: str, text: str) -> dict:
    """Copy only the wire tail; keep tool result blocks, cached prefix and source payload intact.

    Anthropic and Converse carry text after the tool-result blocks of the same user turn.
    Chat Completions and Responses keep the tool outputs as their own items and follow them
    with a request-local user carrier (not a user turn in Hermes history).
    """
    key = "input" if mode == "codex_responses" else "messages"
    rows = payload.get(key)
    if not text or not isinstance(rows, list):
        return payload
    if mode == "codex_responses":
        tail = {"type": "message", "role": "user", "content": [{"type": "input_text", "text": text}]}
        return {**payload, key: [*rows, tail]}

    part = {"text": text}
    if mode != "bedrock_converse":
        part["type"] = "text"
    last = rows[-1] if rows else {}
    native_blocks = mode in ("anthropic_messages", "bedrock_converse")
    # Do not create adjacent user rows for strict chat templates. A row-level marker,
    # unlike a block-level one, would cover appended content: use a new row for it.
    if last.get("role") == "user" and "cache_control" not in last:
        content = last.get("content")
        if isinstance(content, list):
            return {**payload, key: [*rows[:-1], {**last, "content": [*content, part]}]}
        if isinstance(content, str):
            if native_blocks:
                prefix = [{**part, "text": content}] if content.strip() else []
                content = [*prefix, part]
            else:
                content = content + "\n\n" + text
            return {**payload, key: [*rows[:-1], {**last, "content": content}]}
    tail = {"role": "user", "content": [part] if native_blocks else text}
    return {**payload, key: [*rows, tail]}
