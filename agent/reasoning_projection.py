"""One-way projection of assistant rows. Never use this for provider history.

The durable reasoning_details and codex_reasoning_items columns are private replay
records, not UI data. They include signed thinking, encrypted checkpoints and even
whole native transcripts. The readable mirrors are reasoning / reasoning_content.
Project on read as well as write: older rows and cached snapshots predate masking.
"""
from __future__ import annotations

import json
from contextlib import contextmanager

from hermes_constants import reset_hermes_home_override, set_hermes_home_override

from agent.redact_phone_policy import redact_assistant_reply, redaction_batch


_PRIVATE = ('reasoning_details', 'codex_reasoning_items', 'anthropic_content_blocks',
            '_anthropic_content_blocks', 'bedrock_content_blocks')


def _scrub(text, memo):
    if memo is not None and text in memo:
        return text
    visible = redact_assistant_reply(text)
    if memo is not None and visible == text:
        memo.add(text)
    return visible


def _message_items(value, memo):
    """Keep the visible Responses fallback, never opaque fields. A key can span parts."""
    encoded = isinstance(value, str)
    if encoded:
        try:
            value = json.loads(value)
        except ValueError:
            return None
    if not isinstance(value, list):
        return None
    out = []
    for item in value:
        if not isinstance(item, dict) or item.get('type') != 'message' or item.get('role') != 'assistant':
            continue
        parts = item.get('content')
        if not isinstance(parts, list):
            continue
        text = ''.join(part['text'] for part in parts if isinstance(part, dict) and isinstance(part.get('text'), str))
        visible = {'role': 'assistant', 'type': 'message',
                   'content': [{'type': 'output_text', 'text': _scrub(text, memo)}]}
        if item.get('phase') in ('commentary', 'final_answer', 'analysis'):
            visible['phase'] = item['phase']
        out.append(visible)
    return json.dumps(out, ensure_ascii=False) if encoded else out


def public_message(row: dict) -> dict:
    return _public_message(row, None)


def _public_message(row, memo):
    """Copy before masking: the caller may hold the same row for the next API request."""
    if not isinstance(row, dict) or row.get('role') != 'assistant':
        return row
    out = row.copy()
    for key in _PRIVATE:
        if out.get(key) is not None:
            del out[key]
    for key in ('reasoning', 'reasoning_content', 'display_reasoning'):
        if out.get(key) is not None:
            out[key] = _scrub(out[key], memo) if isinstance(out[key], str) else None
    if out.get('codex_message_items') is not None:
        out['codex_message_items'] = _message_items(out['codex_message_items'], memo)
    return out


@contextmanager
def owning_home(home):
    token = set_hermes_home_override(str(home)) if home is not None else None
    try:
        yield
    finally:
        if token is not None:
            reset_hermes_home_override(token)


def public_history(rows, home=None):
    with owning_home(home), redaction_batch():
        return [public_message(row) for row in rows]
