"""Incremental display of public Codex narration, never final-answer accounting."""

import re

from agent.agent_runtime_helpers import _TOOL_CALL_TAG_NAMES
from agent.memory_context import fence_recalled_context
from agent.think_scrubber import THINK_TAG_NAMES
from agent.redact import _plugin_patterns, redact_sensitive_text
from agent.redact_secret_sources import source_prefix_start
from agent.redact_vault_values import vault_prefix_start
from gateway.stream_consumer_redact import settled_end


# Quoted JSON can span whitespace or include escapes. Keep its contents
# until the closing quote, including when a chunk ends on the escape.
_OPEN_VALUE = re.compile(r'''(?:[:=]|--?[\w-]+)\s*(?:"(?:[^"\\]|\\.)*|'(?:[^'\\]|\\.)*)\Z''', re.DOTALL)

_HIDDEN = '|'.join(map(re.escape, (*THINK_TAG_NAMES, *_TOOL_CALL_TAG_NAMES, 'function')))
_OPEN_THINK = re.compile(rf'<((?:[\w.-]+:)?(?:{_HIDDEN}))\b[^>]*>', re.IGNORECASE)


def _stable_prefix(text):
    """Keep the last token and open multi-word matches out of the public prefix."""
    # Plugins supply arbitrary regular expressions, not necessarily token patterns.
    if _plugin_patterns():
        return ''
    # A boundary chosen for a token must not cut through an exact secret
    # (which can contain spaces), or vice versa. Recheck each shorter cut.
    while text:
        end = min(settled_end(text), vault_prefix_start(text), source_prefix_start(text))
        opened = _OPEN_VALUE.search(text)
        if opened:
            end = min(end, opened.start())
        if end == len(text):
            break
        text = text[:end]
    return text.rstrip()


class CommentaryStream:
    """A private preview cursor for one Responses attempt, reset at each item.done."""

    def __init__(self, agent):
        self.agent = agent
        self.raw = self.sent = ''

    def _send(self, visible):
        if visible and visible != '(empty)' and visible.startswith(self.sent) and visible != self.sent:
            if self.agent._deliver_to_stream_callbacks(visible[len(self.sent):]):
                self.sent = visible

    def feed(self, delta):
        if (getattr(self.agent, 'stream_delta_callback', None) is None and
                getattr(self.agent, '_stream_callback', None) is None) or getattr(self.agent, '_hold_stream', False):
            return
        self.raw += delta

        # Closed inline think spans are stripped by the history projection too.
        # Until closed, withhold even inline spans (not just block openers).
        raw = self.raw
        # A split tag is still literal prose to whole-message scrubbers.
        if raw.rfind('<') > raw.rfind('>'):
            raw = raw[:raw.rfind('<')]
        for tag in _OPEN_THINK.finditer(raw):
            if '</' + tag.group(1).lower() + '>' not in raw[tag.end():].lower():
                raw = raw[:tag.start()]
                break
        text = fence_recalled_context(self.agent._strip_think_blocks(raw).lstrip())
        stable = _stable_prefix(text)
        if stable:
            preview = redact_sensitive_text(stable)
            # Context on the right can change an assignment or token mask.
            if text.rstrip() == stable or redact_sensitive_text(text).startswith(preview):
                self._send(preview)

    def finish(self, text):
        if not self.sent:
            self.raw = ''
            self.agent._fire_streamed_codex_commentary(text)
            return
        visible = self.agent._visible_commentary(text)
        self._send(visible)
        streamed = bool(self.sent) and self.sent == visible
        self.raw = self.sent = ''
        self.agent._fire_streamed_codex_commentary(text, already_streamed=streamed)
