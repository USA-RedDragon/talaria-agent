"""Incremental display of public Codex narration, never final-answer accounting."""

import re

from agent.agent_runtime_helpers import _TOOL_CALL_TAG_NAMES
from agent.memory_context import fence_recalled_context
from agent.think_scrubber import THINK_TAG_NAMES
from gateway.stream_consumer_redact import settled_reply

_HIDDEN = '|'.join(map(re.escape, (*THINK_TAG_NAMES, *_TOOL_CALL_TAG_NAMES, 'function')))
_OPEN_THINK = re.compile(rf'<((?:[\w.-]+:)?(?:{_HIDDEN}))\b[^>]*>', re.IGNORECASE)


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
        self._send(settled_reply(text, commentary=True))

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
