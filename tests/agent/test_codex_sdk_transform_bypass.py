"""Regression tests for the SDK request-transform bypass (#93650).

``responses.create`` re-walks the whole request body against the
``ResponseCreateParams`` union graph client-side, holding the GIL. #93650
documents that walk wedging for 12+ hours on a ~1.4 MB conversation and
freezing the entire agent — no in-process watchdog can fire while the GIL
is held, and no socket kill helps a pre-network hang. Bulk wire-format
fields are therefore routed through ``extra_body``, which the SDK merges
into the JSON body *after* the transform.
"""

import json
import sys
import types
from types import SimpleNamespace
from unittest.mock import MagicMock

import httpx
import openai

sys.modules.setdefault("fire", types.SimpleNamespace(Fire=lambda *a, **k: None))
sys.modules.setdefault("firecrawl", types.SimpleNamespace(Firecrawl=object))
sys.modules.setdefault("fal_client", types.SimpleNamespace())

from agent import phase_cpu
from agent.codex_round import create_stream
from agent.sdk_transform_bypass import (
    _is_plain_json_data,
    bypass_sdk_request_transform as _bypass_sdk_request_transform,
)


def _wire_kwargs():
    return {
        "model": "gpt-5.6-sol",
        "instructions": "You are Hermes.",
        "input": [
            {"role": "user", "content": [{"type": "input_text", "text": "Ping"}]},
            {"type": "function_call_output", "call_id": "c1", "output": "ok"},
        ],
        "tools": [{"type": "function", "name": "terminal", "parameters": {}}],
        "store": False,
        "stream": True,
        "timeout": 1800.0,
    }


def _send_wire_requests(requests):
    seen = []

    def capture(request):
        seen.append(json.loads(request.content))
        return httpx.Response(200, headers={"Content-Type": "text/event-stream"}, content=b"data: [DONE]\n\n")

    agent = SimpleNamespace(provider="openai-codex", _codex_round_cache={})
    with openai.OpenAI(api_key="fixture", base_url="https://example.invalid", max_retries=0,
                       http_client=httpx.Client(transport=httpx.MockTransport(capture))) as client:
        for kwargs in requests:
            with phase_cpu.phase("provider.send.openai_codex"):
                stream = create_stream(agent, client, kwargs)
            stream.close()
    return seen


def test_wire_prefix_counts_plain_sdk_fallback():
    before = phase_cpu.snapshot()
    kwargs = _wire_kwargs()
    assert _send_wire_requests([kwargs])[0]["input"] == kwargs["input"]
    key = "request_cache.wire_input.bypass_short"
    assert phase_cpu.snapshot()[key]["count"] - before.get(key, {}).get("count", 0) == 1


def test_wire_prefix_reports_cold_hit_append_and_revision():
    send = "provider.send.openai_codex"
    before = phase_cpu.snapshot()
    kwargs = _wire_kwargs()
    rows = [{"role": "user", "content": f"message {i}"} for i in range(8)]
    appended = [*rows, {"role": "user", "content": "appended"}]
    changed = [{"role": "user", "content": "changed"}, *appended[1:]]
    seen = _send_wire_requests({**kwargs, "input": items} for items in (rows, rows, appended, changed))
    assert [body["input"] for body in seen] == [rows, rows, appended, changed]
    assert all(body["tools"] == kwargs["tools"] for body in seen)
    after = phase_cpu.snapshot()

    def count(name):
        return after.get(name, {}).get("count", 0) - before.get(name, {}).get("count", 0)

    assert count(f"{send}.wire_miss") == 2
    assert count(f"{send}.wire_hit") == 4
    assert count(f"{send}.wire_append") == 1
    assert count(f"{send}.wire_rebuild") == 1
    assert count(f"{send}.wire_serialize") == 4
    assert count("request_cache.wire_input.hit") == 2
    assert count("request_cache.wire_input.miss") == 2
    assert count("request_cache.wire_input.invalidate_revision") == 1
    assert count("request_cache.wire_tools.hit") == 3
    assert count("request_cache.wire_tools.miss") == 1
    assert count("request_cache.wire_scalars.hit") == 3
    assert count("request_cache.wire_scalars.miss") == 1


def test_wire_prefix_reports_oversize_on_cold_send_and_warm_eviction(monkeypatch):
    from agent import codex_round

    monkeypatch.setattr(codex_round, "_INPUT_BUDGET", 4096)
    before = phase_cpu.snapshot()
    kwargs = _wire_kwargs()
    rows = [{"role": "user", "content": f"message {i}"} for i in range(8)]
    oversized = [*rows, {"role": "user", "content": "x" * 2048}]
    sent = (oversized, rows, oversized, oversized)
    assert [body["input"] for body in _send_wire_requests({**kwargs, "input": items} for items in sent)] == list(sent)

    after = phase_cpu.snapshot()
    for reason, count in {"skip_size": 3, "invalidate_size": 1, "hit": 1, "miss": 3}.items():
        name = f"request_cache.wire_input.{reason}"
        assert after.get(name, {}).get("count", 0) - before.get(name, {}).get("count", 0) == count, name


def test_wire_prefix_budget_is_shared_but_snapshots_are_lane_private(monkeypatch):
    from agent import codex_round as wire
    from openai._base_client import openapi_dumps

    monkeypatch.setattr(wire, "_INPUT_BUDGET", 11 * 1024 * 1024)
    lanes = [{}, {}, {}]
    calls = []

    def dumps(value):
        calls.append(len(value))
        return openapi_dumps(value)

    def send(index):
        rows = [{"content": str(index) + "x" * 2**21}]
        assert wire._array(lanes[index], "input", rows, dumps) == openapi_dumps(rows)

    for index in (0, 1, 0, 2, 0, 1):
        send(index)
    assert calls == [1] * 4
    lanes[1].clear()
    send(2)
    send(0)
    assert calls == [1] * 5


class TestIsPlainJsonData:


    def test_rejects_non_string_dict_keys(self):
        assert not _is_plain_json_data({1: "a"})

    def test_rejects_generators(self):
        assert not _is_plain_json_data(item for item in ())


class TestBypassSdkRequestTransform:
    def test_moves_bulk_fields_to_extra_body(self):
        kwargs = _wire_kwargs()
        original_input = kwargs["input"]

        bypassed = _bypass_sdk_request_transform(kwargs)

        assert "input" not in bypassed
        assert "tools" not in bypassed
        assert bypassed["extra_body"]["input"] is original_input
        assert bypassed["extra_body"]["tools"] == kwargs["tools"]
        # Scalar configuration stays on the typed path.
        assert bypassed["model"] == "gpt-5.6-sol"
        assert bypassed["stream"] is True
        assert bypassed["timeout"] == 1800.0
        # The caller's mapping is untouched.
        assert kwargs["input"] is original_input
        assert "extra_body" not in kwargs

    def test_merges_with_existing_extra_body_and_keeps_caller_precedence(self):
        kwargs = _wire_kwargs()
        caller_extra = {"prompt_cache_retention": "24h", "input": "explicit-wins"}
        kwargs["extra_body"] = caller_extra

        bypassed = _bypass_sdk_request_transform(kwargs)

        # An explicit extra_body entry wins, exactly as the SDK's
        # post-transform merge would have resolved the collision.
        assert bypassed["extra_body"]["input"] == "explicit-wins"
        assert bypassed["extra_body"]["prompt_cache_retention"] == "24h"
        assert bypassed["extra_body"]["tools"] == kwargs["tools"]
        assert caller_extra == {
            "prompt_cache_retention": "24h",
            "input": "explicit-wins",
        }

    def test_non_json_field_stays_on_typed_sdk_path(self):
        kwargs = _wire_kwargs()
        kwargs["input"] = [{"role": "user", "content": object()}]

        bypassed = _bypass_sdk_request_transform(kwargs)

        assert bypassed["input"] == kwargs["input"]
        assert bypassed["extra_body"] == {"tools": kwargs["tools"]}

    def test_string_input_stays_in_place(self):
        kwargs = _wire_kwargs()
        kwargs["input"] = "plain prompt"
        kwargs.pop("tools")

        bypassed = _bypass_sdk_request_transform(kwargs)

        assert bypassed is kwargs

    def test_env_escape_hatch_restores_passthrough(self, monkeypatch):
        monkeypatch.setenv("HERMES_CODEX_SDK_TRANSFORM", "1")
        kwargs = _wire_kwargs()

        assert _bypass_sdk_request_transform(kwargs) is kwargs


class TestRunCodexStreamRoutesPayloadViaExtraBody:
    def _make_agent(self):
        from run_agent import AIAgent

        agent = AIAgent(
            api_key="test-key",
            base_url="https://chatgpt.com/backend-api/codex",
            model="gpt-5.6-sol",
            quiet_mode=True,
            skip_context_files=True,
            skip_memory=True,
        )
        agent._interrupt_requested = False
        return agent

    def test_create_receives_input_via_extra_body(self):
        from agent.codex_runtime import run_codex_stream

        agent = self._make_agent()
        events = [
            SimpleNamespace(
                type="response.completed",
                response=SimpleNamespace(
                    id="r1",
                    status="completed",
                    output=[],
                    usage=None,
                ),
            )
        ]
        mock_client = MagicMock()
        mock_client.responses.create.return_value = iter(events)

        run_codex_stream(agent, _wire_kwargs(), client=mock_client)

        create_kwargs = mock_client.responses.create.call_args.kwargs
        assert "input" not in create_kwargs
        assert "tools" not in create_kwargs
        assert create_kwargs["stream"] is True
        assert create_kwargs["extra_body"]["input"][0]["role"] == "user"
        assert create_kwargs["extra_body"]["tools"][0]["name"] == "terminal"
