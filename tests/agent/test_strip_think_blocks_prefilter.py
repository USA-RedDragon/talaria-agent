"""strip_think_blocks skips its ~20 regex passes when the text has no tag they could match.

A tool round strips the same assistant reply several times (storage, interim delivery, the
streamed-text comparison), and every call ran each case-insensitive pattern over the whole
reply. Every pattern needs a ``<`` followed by one of the reasoning / tool-call tag names, so one
scan for that decides whether any pass can change the text. Output must stay byte-identical.
"""

from __future__ import annotations

import random

import pytest

import agent.agent_runtime_helpers as helpers
from agent.agent_runtime_helpers import strip_think_blocks


class _Spy:
    def __init__(self, pattern):
        self.pattern, self.calls = pattern, 0

    def sub(self, repl, text):
        self.calls += 1
        return self.pattern.sub(repl, text)


def _reference(content):
    content = helpers._flatten_content_text(content) if content else ""
    for pattern in helpers._THINK_STRIP_PATTERNS if content else ():
        content = pattern.sub("", content)
    return content


def test_plain_reply_runs_no_pattern(monkeypatch) -> None:
    spies = tuple(_Spy(p) for p in helpers._THINK_STRIP_PATTERNS)
    monkeypatch.setattr(helpers, "_THINK_STRIP_PATTERNS", spies)
    reply = "Here is the plan.\n\n- a < b and c > d\n- `x<y>` is fine\n" * 200
    assert strip_think_blocks(None, reply) == reply
    assert sum(s.calls for s in spies) == 0


def test_reply_with_a_tag_still_runs_every_pattern(monkeypatch) -> None:
    spies = tuple(_Spy(p) for p in helpers._THINK_STRIP_PATTERNS)
    monkeypatch.setattr(helpers, "_THINK_STRIP_PATTERNS", spies)
    assert strip_think_blocks(None, "<think>x</think>answer") == "answer"
    assert all(s.calls == 1 for s in spies)


_PIECES = [
    "a", " ", "\n", "\t", ".", ":", "<", ">", "/", "=", '"', "İ", "ı", "ſ", "K",
    "<think>", "</think>", "<THINK>", "<Thinking>", "</thinking>", "<reasoning>", "</reaſoning>",
    "<thought>", "</thought>", "<REASONING_SCRATCHPAD>", "<思考>", "</思考>", "<mm:think>", "</mm:think>",
    "<tool_call>", "</tool_call>", "<ns:function_calls>", "</ns:function_calls>", "<tool_result x=1>",
    "<function name=f>", "<function=x>", "</function>", "<arg_key>", "</arg_value>", "wait</arg_value>",
    "process_manage<arg_key>", "<toolcall>", "</TOOLCALL>", "<thi", "nk>", "<tool_", "call>",
    "<funct", "ion name=\"x\">", "<arg_", "key>", "<thınk>", "<functıon name=a>",
]


@pytest.mark.parametrize("seed", range(6))
def test_output_identical_to_unfiltered_passes(seed: int) -> None:
    rng = random.Random(seed)
    for _ in range(2500):
        text = "".join(rng.choice(_PIECES) for _ in range(rng.randint(0, 14)))
        assert strip_think_blocks(None, text) == _reference(text), repr(text)


def test_list_content_identical() -> None:
    content = [{"type": "text", "text": "<think>r</think>hi"}, {"type": "thinking", "text": "x"}, "tail"]
    assert strip_think_blocks(None, content) == _reference(content) == "hitail"
