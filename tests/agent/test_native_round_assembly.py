import json
import time
from copy import deepcopy
from statistics import median
from types import SimpleNamespace

import pytest

from agent import usage_anchor
from tests.agent import test_codex_round_cpu as round_replay

pytest_plugins = ("tests.agent.test_codex_round_cpu",)

_FLAG = "TALARIA_NATIVE_ROUND"


def _arm(monkeypatch, enabled):
    if enabled is None:
        monkeypatch.delenv(_FLAG, raising=False)
    else:
        monkeypatch.setenv(_FLAG, "on" if enabled else "off")


def _packet(agent, rows, *, current=301):
    packet, approx, pressure = round_replay.request(agent, rows, current=current)
    wire = json.dumps([packet["input"], packet.get("tools")], separators=(",", ":"))
    return wire, approx, pressure, agent._request_pressure_anchored


def test_native_round_uses_fast_exact_usage_prefix_check(monkeypatch):
    from agent import codex_round

    rows = round_replay.history()
    cache = {}
    anchor = usage_anchor.capture_usage_anchor(205000, 350, rows, round_cache=cache)
    compare = codex_round.matches
    calls = []

    def count(saved, current):
        calls.append(current)
        return compare(saved, current)

    monkeypatch.setattr(codex_round, "matches", count)
    for mode in (None, "off", "ON", "on"):
        if mode is None:
            monkeypatch.delenv(_FLAG, raising=False)
        else:
            monkeypatch.setenv(_FLAG, mode)
        assert usage_anchor.anchored_context_tokens(rows, anchor, round_cache=cache) == 205350
        assert bool(calls) == (mode not in (None, "on"))
        calls.clear()
    rows[1]["tool_calls"][0]["function"]["arguments"] += "changed"
    assert usage_anchor.anchored_context_tokens(rows, anchor, round_cache=cache) is None


def test_native_prefix_preserves_exact_json_equivalence(monkeypatch):
    from agent.codex_round import assembly_prefix_matcher, snapshot

    class Key(str):
        pass

    class Items(list):
        pass

    payload = {"value": [{"kind": 1, "zeros": [0.0, 1.0]}]}
    saved = snapshot(payload)
    _arm(monkeypatch, True)
    matches = assembly_prefix_matcher()
    assert matches(saved, deepcopy(payload))
    for revision in (
        {"value": [{"kind": True, "zeros": [0.0, 1.0]}]},
        {"value": [{"kind": 1.0, "zeros": [0.0, 1.0]}]},
        {"value": [{"kind": 1, "zeros": [-0.0, 1.0]}]},
        {"value": [{"zeros": [0.0, 1.0], "kind": 1}]},
        {Key("value"): payload["value"]},
        {"value": Items(payload["value"])},
    ):
        assert not matches(saved, revision)


@pytest.mark.parametrize("force_ascii", [False, True])
def test_native_outbound_sanitize_keeps_exact_rewrites_and_skips_ascii(monkeypatch, force_ascii):
    from agent import message_sanitization as sanitize

    class Box(dict):
        pass

    calls = []
    fix = sanitize._fix_str_field

    def observe(container, key, transform):
        if transform is sanitize._sanitize_surrogates:
            calls.append(key)
        return fix(container, key, transform)

    monkeypatch.setattr(sanitize, "_fix_str_field", observe)
    actual = []
    for enabled in (False, True):
        _arm(monkeypatch, enabled)
        tools = [{"description": "ok é", "nested": {"text": "clean"}}]
        agent = SimpleNamespace(provider="openai-codex", api_mode="codex_responses",
                                _force_ascii_payload=force_ascii, tools=tools)
        payload = {"input": [{"content": ["yes", "a\ud800é", Box(text="c\udfff")]}],
                   "tools": tools, "extra_body": {"value": [None, 0, True, "🌏"]}}
        sanitize.sanitize_outbound_kwargs(agent, payload)
        actual.append(json.dumps(payload))
        assert (payload["tools"] is tools) is not force_ascii
        assert tools[0]["description"] == "ok é"
        assert len(calls) == (1 if enabled else 6)
        calls.clear()
    assert actual[0] == actual[1]


def test_native_assembly_preserves_exact_input_and_usage_through_edits(replay, monkeypatch):
    agent, _, _ = replay
    original = round_replay.compressed_history(agent)
    original[1]["codex_reasoning_items"] = [
        dict(type="reasoning", encrypted_content="SEALED", summary=[dict(text="first")],
             _issuer_kind="codex_backend", _issuer_model=agent.model)
    ]
    original[1]["tool_calls"][0]["function"]["arguments"] = '{ "value":1, "word":"é" }'
    rows = [deepcopy(original), deepcopy(original)]
    caches = [{}, {}]
    before = usage_anchor.capture_usage_anchor(205000, 350, original, delegation_reminder_tokens=33)
    for edited, cache, enabled in zip(rows, caches, (False, True), strict=True):
        _arm(monkeypatch, enabled)
        assert usage_anchor.capture_usage_anchor(
            205000, 350, edited, round_cache=cache, delegation_reminder_tokens=33
        ) == before
    agent._usage_anchor = before
    for step in range(12):
        results = []
        for edited, cache, enabled in zip(rows, caches, (False, True), strict=True):
            _arm(monkeypatch, enabled)
            agent._codex_round_cache = cache
            edited.extend(round_replay.tool_round(230 + step))
            if step == 1:
                edited[1]["tool_calls"][0]["function"]["arguments"] = '{"value":true,"word":"é"}'
            if step == 2:
                edited[1]["tool_calls"][0]["function"]["arguments"] = original[1]["tool_calls"][0]["function"]["arguments"]
            if step == 3:
                edited[1]["codex_reasoning_items"][0]["summary"][0]["text"] = "sibling 🧭"
            if step == 4:
                item = edited[1]["codex_reasoning_items"][0]
                item["type"] = item.pop("type")
            if step == 5:
                edited[0]["content"] = [dict(type="text", text="pixel\ud800"),
                                        dict(type="image_url", image_url=dict(url="data:image/png;base64,YQ=="))]
            if step == 6:
                edited[0] = deepcopy(original[0])
            if step == 7:
                edited[-1]["content"] = {"unsupported": ("tuple",)}
            if step == 8:
                edited[:] = [dict(role="user", content="Compacted summary")] + edited[-12:]
            if step == 9:
                agent.request_overrides = {"input": [dict(role="user", content="x\ud800")]}
            if step == 10:
                agent.request_overrides = {}
            old = json.dumps(edited, default=repr)
            results.append(_packet(agent, edited, current=min(301, len(edited) - 1)))
            packet = round_replay.request(agent, edited, current=min(301, len(edited) - 1))[0]
            packet["input"][0].clear()
            if not enabled and step == 9:
                agent.request_overrides = {}
            assert json.dumps(edited, default=repr) == old
        assert results[0] == results[1]
        assert results[1][-1] == (step in {0, 2, 3, 4, 6, 7})
        if step == 0:
            assert "SEALED" in results[1][0]
        if step == 5:
            assert "input_image" in results[1][0]
        if step == 9:
            assert "x\\ufffd" in results[1][0]


def test_native_assembly_copies_cached_outputs_without_resnapshotting(replay, monkeypatch):
    from agent import codex_round

    agent, _, _ = replay
    rows = round_replay.compressed_history(agent)
    snapshot = codex_round.snapshot
    large = []

    def count(value):
        if type(value) is list and len(value) >= 300:
            large.append(len(value))
        return snapshot(value)

    monkeypatch.setattr(codex_round, "snapshot", count)
    expected = _packet(agent, rows)
    for enabled in (False, True, None):
        _arm(monkeypatch, enabled)
        large.clear()
        assert _packet(agent, rows) == expected
        assert bool(large) is (enabled is False)


def test_native_assembly_detaches_plain_tool_schemas_and_falls_back(replay, monkeypatch):
    from agent import prompt_caching
    from agent.conversation_loop import _redecorate_prompt_cache_for_provider

    class Box(dict):
        pass

    agent, _, _ = replay
    calls = []
    original = prompt_caching.copy.deepcopy

    def count(value, *args, **kwargs):
        if value is agent.tools:
            calls.append(value)
        return original(value, *args, **kwargs)

    monkeypatch.setattr(prompt_caching.copy, "deepcopy", count)
    for enabled in (False, True, None):
        _arm(monkeypatch, enabled)
        shared = {"type": "string"}
        agent.tools = [{"name": "fixture", "cache_control": {"type": "ephemeral"},
                        "parameters": {"a": shared, "b": shared}}]
        _, _, clean = _redecorate_prompt_cache_for_provider(agent, [], tools_for_api=agent.tools)
        assert list(clean[0]) == ["name", "parameters"]
        assert clean[0]["parameters"]["a"] is clean[0]["parameters"]["b"]
        clean[0]["parameters"]["a"]["type"] = "number"
        assert shared == {"type": "string"}
        assert len(calls) == (1 if enabled is False else 0)
        calls.clear()
    agent.tools[0]["parameters"]["a"] = Box(type="string")
    _, _, clean = _redecorate_prompt_cache_for_provider(agent, [], tools_for_api=agent.tools)
    assert type(clean[0]["parameters"]["a"]) is Box
    assert len(calls) == 1


def test_native_round_assembly_cpu(replay, monkeypatch):
    agent, _, _ = replay
    original = round_replay.compressed_history(agent)

    def run(flags):
        arms = []
        for enabled in flags:
            _arm(monkeypatch, enabled)
            rows = deepcopy(original)
            cache = agent._codex_round_cache = {}
            anchor = agent._usage_anchor = usage_anchor.capture_usage_anchor(
                205000, 350, rows, round_cache=cache
            )
            _packet(agent, rows)
            arms.append((rows, cache, anchor, enabled))
        samples = []
        for step in range(40):
            pair = [None, None]
            times = [0, 0]
            for index in ((1, 0) if step % 2 else (0, 1)):
                rows, agent._codex_round_cache, agent._usage_anchor, enabled = arms[index]
                _arm(monkeypatch, enabled)
                rows.extend(round_replay.tool_round(230 + step))
                start = time.thread_time_ns()
                packet, approx, pressure = round_replay.request(agent, rows, current=301)
                times[index] = (time.thread_time_ns() - start) / 1e6
                wire = json.dumps([packet["input"], packet.get("tools")], separators=(",", ":"))
                pair[index] = (wire, approx, pressure)
            assert pair[0] == pair[1]
            assert pair[0][2] >= 205350
            if step >= 4:
                samples.append(times)
        return [median(arm) for arm in zip(*samples)], median(right / left for left, right in samples)

    for label, flags in (("control off/off", (False, False)), ("candidate off/on", (False, True))):
        (left, right), ratio = run(flags)
        print(f"assembly with usage CPU ms: {label} {left:.3f}/{right:.3f}; paired ratio {ratio:.3f}")
