"""Strict redaction at every compaction text boundary (issue #43666 item 2).

Compaction summaries persist across sessions and re-enter every subsequent
summarizer prompt, so ``_redact_compaction_text()`` applies strict mode
(``force=True, redact_url_credentials=True``) at each boundary:

- serializer input (``_serialize_for_summary``: message content + tool args)
- deterministic fallback summary (``_build_static_fallback_summary``)
- summarizer LLM output (``_generate_summary`` return / ``_previous_summary``)
- focus text (manual ``/compress <focus>`` and ``_derive_auto_focus_topic``)
- previous-summary re-entry into the iterative-update prompt

Every test disables the global redaction flag (simulating
``security.redact_secrets: false``) to prove ``force=True`` still redacts at
the persistence boundary, and uses an OAuth-callback-style URL to prove
``redact_url_credentials=True`` strips opaque URL tokens that default-mode
redaction deliberately passes through.
"""

from unittest.mock import MagicMock, patch

import pytest

from agent.context_compressor import (
    ContextCompressor,
    SUMMARY_PREFIX,
    _redact_compaction_text,
)

SECRET = "sk-proj-" + ("a" * 40)
OAUTH_URL = (
    "https://localhost/callback?code=opaque-code-123"
    "&access_token=opaque-token-456&state=keep"
)


@pytest.fixture(autouse=True)
def _redaction_globally_disabled(monkeypatch):
    """Simulate security.redact_secrets: false — force=True must still win."""
    monkeypatch.setattr("agent.redact._REDACT_ENABLED", False)


def _compressor() -> ContextCompressor:
    with patch(
        "agent.context_compressor.get_model_context_length",
        return_value=100000,
    ):
        return ContextCompressor(model="test/model", quiet_mode=True)


def _response(content: str):
    mock_response = MagicMock()
    mock_response.choices = [MagicMock()]
    mock_response.choices[0].message.content = content
    return mock_response


def _assert_clean(text: str):
    assert SECRET not in text
    assert "sk-proj-" not in text
    assert "code=opaque-code-123" not in text
    assert "access_token=opaque-token-456" not in text
    assert "code=***" in text
    assert "access_token=***" in text
    assert "state=keep" in text


def test_helper_is_strict_even_when_redaction_disabled():
    result = _redact_compaction_text(f"key {SECRET} url {OAUTH_URL}")
    _assert_clean(result)
    # None-safety: helper is used on optional fields.
    assert _redact_compaction_text(None) == ""


def test_serializer_input_redacts_content_and_tool_args():
    c = _compressor()
    messages = [
        {"role": "user", "content": f"token {SECRET} url {OAUTH_URL}"},
        {
            "role": "assistant",
            "content": None,
            "tool_calls": [
                {
                    "id": "call-1",
                    "function": {
                        "name": "terminal",
                        "arguments": (
                            f'{{"command": "curl {OAUTH_URL}",'
                            f' "note": "{SECRET}"}}'
                        ),
                    },
                }
            ],
        },
        {"role": "tool", "tool_call_id": "call-1", "content": f"got {SECRET}"},
    ]

    serialized = c._serialize_for_summary(messages)

    _assert_clean(serialized)


def test_fallback_summary_redacts_secrets():
    c = _compressor()
    turns = [
        {"role": "user", "content": f"deploy with {SECRET} via {OAUTH_URL}"},
        {"role": "assistant", "content": f"ran curl {OAUTH_URL}"},
    ]

    summary = c._build_static_fallback_summary(turns, reason="test outage")

    _assert_clean(summary)


def test_summary_output_redacts_llm_echoed_secrets():
    c = _compressor()
    leaked = f"Summary leaked OPENAI_API_KEY {SECRET} and {OAUTH_URL}"

    with patch(
        "agent.context_compressor.call_llm", return_value=_response(leaked)
    ):
        summary = c._generate_summary([{"role": "user", "content": "hi"}])

    assert summary is not None
    _assert_clean(summary)
    # The stored iterative-update seed must be clean too.
    _assert_clean(c._previous_summary)


def test_manual_focus_topic_redacted_before_summary_prompt():
    c = _compressor()
    turns = [
        {"role": "user", "content": "Summarize safely"},
        {"role": "assistant", "content": "OK"},
    ]

    with patch(
        "agent.context_compressor.call_llm",
        return_value=_response("## Goal\nSafe summary."),
    ) as mock_call:
        result = c._generate_summary(
            turns, focus_topic=f"manual focus {SECRET} {OAUTH_URL}"
        )

    assert result is not None
    prompt = "\n".join(m["content"] for m in mock_call.call_args.kwargs["messages"])
    _assert_clean(prompt)


def test_auto_focus_topic_redacted():
    c = _compressor()

    focus = c._derive_auto_focus_topic(
        [
            {"role": "assistant", "content": "older assistant turn"},
            {"role": "user", "content": f"focus has {SECRET} and {OAUTH_URL}"},
        ]
    )

    assert focus is not None
    _assert_clean(focus)


def test_previous_summary_redacted_before_iterative_prompt_reentry():
    """Legacy persisted summaries may predate compaction redaction."""
    c = _compressor()
    c._previous_summary = f"Old summary leaked {SECRET} and {OAUTH_URL}"

    with patch(
        "agent.context_compressor.call_llm",
        return_value=_response("updated summary"),
    ) as mock_call:
        result = c._generate_summary(
            [
                {"role": "user", "content": "new turn"},
                {"role": "assistant", "content": "new work"},
            ]
        )

    assert result is not None
    prompt = "\n".join(m["content"] for m in mock_call.call_args.kwargs["messages"])
    assert "PREVIOUS SUMMARY:" in prompt
    _assert_clean(prompt)
    # After generation, _previous_summary holds the new (clean) LLM output —
    # the leaked secret must not have survived anywhere in it.
    assert SECRET not in c._previous_summary
    assert "access_token=opaque-token-456" not in c._previous_summary


def test_resumed_handoff_summary_redacted_before_iterative_prompt():
    """Persisted handoff messages may contain pre-fix secrets after resume."""
    with patch(
        "agent.context_compressor.get_model_context_length",
        return_value=100000,
    ):
        c = ContextCompressor(
            model="test/model",
            threshold_percent=0.85,
            protect_first_n=1,
            protect_last_n=1,
            quiet_mode=True,
        )
    old_summary = f"RESUMED-SUMMARY leaked {SECRET} and {OAUTH_URL}"
    messages = [
        {"role": "system", "content": "system prompt"},
        {"role": "user", "content": f"{SUMMARY_PREFIX}\n{old_summary}"},
        {"role": "assistant", "content": "handoff acknowledged after resume"},
        {"role": "user", "content": "new user turn after resume"},
        {"role": "assistant", "content": "new assistant work after resume"},
        {"role": "user", "content": "more new work after resume"},
        {"role": "assistant", "content": "latest tail response"},
        {"role": "user", "content": "final active request stays in tail"},
    ]

    with patch(
        "agent.context_compressor.call_llm",
        return_value=_response("updated summary"),
    ) as mock_call:
        c.compress(messages)

    prompt = "\n".join(m["content"] for m in mock_call.call_args.kwargs["messages"])
    assert "PREVIOUS SUMMARY:" in prompt
    _assert_clean(prompt)

def _force_full_scans(monkeypatch):
    import re

    from agent import redact, redact_headers

    always = re.compile("")
    monkeypatch.setitem(vars(redact), "_DOTTED_TOKEN_GATE", always)
    monkeypatch.setitem(vars(redact), "_TELEGRAM_GATE", always)
    monkeypatch.setitem(vars(redact_headers), "_HEADER_SUFFIX", always)


def test_compaction_strict_scan_cpu(monkeypatch):
    import json
    import time
    from statistics import median

    from tests.agent.test_codex_round_cpu import history

    rows = history()
    for i, row in enumerate(rows):
        if row["role"] == "tool":
            log = "".join(
                f"{n}| [task {i}] test_cases/example_{n}.py::test_{i}_row_{n} PASSED 🟢\n"
                for n in range(90)
            )
            row["content"] = json.dumps(dict(output=log, exit_code=0), ensure_ascii=False)
    calls = []

    def summarize(self, messages, *args, **kwargs):
        calls.append(messages)
        return "## Active Task\nReview modules.\n## Progress\n" + "Inspected modules. " * 65

    monkeypatch.setattr(ContextCompressor, "_call_summary_llm", summarize)
    costs = {True: [], False: []}
    expected = None
    for gated in [True, False, False, True, False, True, True, False]:
        c = _compressor()
        calls.clear()
        with monkeypatch.context() as mp:
            if not gated:
                _force_full_scans(mp)
            start = time.thread_time_ns()
            result = c.compress(rows, current_tokens=205000, force=True)
            costs[gated].append((time.thread_time_ns() - start) / 1e6)
        assert calls and len(result) < len(rows)
        if expected is None:
            expected = [row["role"] for row in result]
        assert [row["role"] for row in result] == expected
    assert median(costs[True]) < 0.85 * median(costs[False]), costs


def test_compaction_strict_scan_bytes(monkeypatch):
    import json
    import random

    from agent.redact_headers import SECRET_HEADER_NAME_LIST

    c = _compressor()
    for seed in range(128):
        rng = random.Random(seed)
        header = rng.choice((*SECRET_HEADER_NAME_LIST, "Cookie", "Set-Cookie"))
        header = header.swapcase().replace("I", "İ").replace("K", "K")
        secret = "opaque-test-value-" + str(seed)
        nested = json.dumps({"inner": {"MY_API_KEY": secret, "note": 'a\\b"c'}})
        token = rng.choice([
            "mfa." + "-" * 84,
            "a" * 32 + "." + "B" * 16,
            "bot１２３４５６７８:" + "_" * 30,
            "12345678:" + "A" * 29,
            "mfa." + "a" * 83,
        ])
        rows = [
            {"role": "tool", "content": f"{header} \t: {secret}\n{token}"},
            {"role": "tool", "content": json.dumps({"nested": nested})},
            {"role": "user", "content": [
                {"type": "text", "text": OAUTH_URL},
                {"type": "image_url", "image_url": {"url": "data:image/png;base64,YQ=="}},
            ]},
        ]
        with monkeypatch.context() as mp:
            _force_full_scans(mp)
            expected = c._serialize_for_summary(rows).encode()
        assert c._serialize_for_summary(rows).encode() == expected, seed


def test_json_scan_preserves_escaped_values_and_scales():
    import json
    import random
    import re
    import time
    from statistics import median

    from agent.redact import _JSON_ANY_KEY_FIELD_RE

    reference = re.compile(r'("([A-Za-z0-9_.\-]{1,128}+)")\s*+:\s*+"((?:[^"\\\n]|\\.)++)"')
    rng = random.Random(399)
    for _ in range(512):
        value = "".join(rng.choices('Aa0"\\\n\t\r🌐', k=rng.randrange(80)))
        encoded = json.dumps({"DB_PASSWORD": value}, ensure_ascii=False)
        text = f'{encoded} "a": "{value}" "b":"tail"'
        assert _JSON_ANY_KEY_FIELD_RE.findall(text) == reference.findall(text)

    log = json.dumps({"output": "test_cases/fixture.py::test_one PASSED\n" * 8000})
    costs = {True: [], False: []}
    for fast in [True, False, False, True] * 2:
        pattern = _JSON_ANY_KEY_FIELD_RE if fast else reference
        start = time.thread_time_ns()
        match = pattern.fullmatch(log, 1, len(log) - 1)
        costs[fast].append(time.thread_time_ns() - start)
        assert match and match[3] == log[12:-2]
    assert median(costs[True]) < median(costs[False]) * 0.7, costs
