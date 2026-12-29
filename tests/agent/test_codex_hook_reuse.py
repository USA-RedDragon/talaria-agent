import json
from copy import deepcopy

from tests.agent import test_codex_round_cpu as rounds

pytest_plugins = ("tests.agent.test_codex_round_cpu",)


def test_request_hook_and_clean_prefix_accounting(replay, monkeypatch):
    from agent import phase_cpu
    from hermes_cli import lifecycle

    agent, _, _ = replay
    monkeypatch.delenv("TALARIA_NATIVE_ROUND", raising=False)
    monkeypatch.setattr(lifecycle, "has_hook", lambda name: name == "pre_api_request")
    monkeypatch.setattr(lifecycle, "_observe", lambda *args, **kwargs: None)
    monkeypatch.setattr(lifecycle, "_plugin_hooks", lambda *args, **kwargs: [])
    rows = rounds.history()[:21]
    before = phase_cpu.snapshot()
    for i in range(3):
        rows.extend(rounds.tool_round(200 + i))
        rounds.request(agent, rows)
    after = phase_cpu.snapshot()

    def count(key):
        return after.get(key, {}).get("count", 0) - before.get(key, {}).get("count", 0)

    for name in (
        "middleware",
        "cache_warming",
        "hook_payload",
        "hook_observer",
        "hook_plugins",
    ):
        assert count("model.request_assembly." + name) >= 3, name
    for field in ("clean_messages", "clean_input"):
        assert count(f"request_cache.{field}.miss") == 2
        assert count(f"request_cache.{field}.hit") == 1
    assert count("request_cache.hook_input.miss") >= 1
    assert count("request_cache.hook_tools.hit") >= 2


def test_hook_growing_and_wide_replay_only_sanitizes_new_rows(replay, monkeypatch):
    agent, _, _ = replay
    check = type(agent)._is_sensitive_hook_key
    seen = []

    def observe(key):
        seen.append(key)
        return check(key)

    monkeypatch.setattr(type(agent), "_is_sensitive_hook_key", staticmethod(observe))
    for pairs, wide in ((25, False), (150, True)):
        monkeypatch.setenv("HERMES_PLUGIN_PAYLOAD_MAX_CHARS", "50000")
        rows = rounds.history()[: 1 + 2 * pairs]
        if wide:
            for row in rows:
                if row["role"] == "tool":
                    row["content"] += "🌍"
        packet = rounds.request(agent, rows)[0]
        packet["input"][0]["authorization"] = "private"
        for i in range(4):
            if i == 2:
                packet["input"][1]["content"] = [{"text": "edited"}]
                monkeypatch.setenv("HERMES_PLUGIN_PAYLOAD_MAX_CHARS", "2000000")
            if i:
                packet["input"].pop()
            packet["input"].extend(
                [
                    {"role": "user", "content": f"append {i}"},
                    {"role": "user", "content": f"notice {i}"},
                ]
            )
            original = deepcopy(packet)
            expected = agent._sanitize_hook_payload(
                {
                    "method": "POST",
                    "body": {k: v for k, v in packet.items() if k != "timeout"},
                }
            )
            seen.clear()
            actual = agent._api_request_payload_for_hook(packet)
            assert json.dumps(actual) == json.dumps(expected)
            assert packet == original
            assert "private" not in str(actual)
            if i in (1, 3):
                assert seen.count("authorization") == 0, (pairs, wide)
                assert seen.count("role") <= 4
            if "body" in actual:
                actual["body"]["input"][0].clear()


def test_oversized_hook_skips_building_unused_full_graph(replay, monkeypatch):
    agent, _, _ = replay
    monkeypatch.setenv("HERMES_PLUGIN_PAYLOAD_MAX_CHARS", "50000")
    packet = rounds.request(agent, rounds.history())[0]
    agent._codex_round_cache = {}
    expected = agent._sanitize_hook_payload(
        {"method": "POST", "body": {k: v for k, v in packet.items() if k != "timeout"}}
    )
    assert agent._api_request_payload_for_hook(packet) == expected
    cache = agent._codex_round_cache["hook_rows"]
    assert ("input", 50) in cache
    assert ("input", 200) not in cache
    assert ("tools", 200) not in cache
    packet["metadata"] = {"data": b"custom"}
    expected = agent._sanitize_hook_payload(
        {"method": "POST", "body": {k: v for k, v in packet.items() if k != "timeout"}}
    )
    assert agent._api_request_payload_for_hook(packet) == expected
    assert ("tools", 200) in cache


def test_hook_cold_build_detaches_only_source_rows(monkeypatch):
    from agent import codex_round
    from agent.api_request_hooks import ApiRequestHooksMixin

    original = codex_round._estimate_snapshot
    cloned = []

    def count(value):
        if type(value) is dict:
            cloned.append(value)
        return original(value)

    monkeypatch.setattr(codex_round, "_estimate_snapshot", count)
    monkeypatch.setenv("HERMES_PLUGIN_PAYLOAD_MAX_CHARS", "50000")
    rows = [{"role": "tool", "output": "x" * 32} for _ in range(201)]
    payload = {"method": "POST", "body": {"input": rows}}
    result = ApiRequestHooksMixin._sanitize_hook_payload(payload, request_cache={})
    assert result == ApiRequestHooksMixin._sanitize_hook_payload(payload)
    assert len(cloned) == 200


def test_hook_caps_and_unsupported_tail_match_uncached_payload(replay, monkeypatch):
    from agent import codex_round

    agent, _, _ = replay
    rows = [{"value": n, "cookie": "private"} for n in range(202)]
    packet = {"messages": rows, "tools": [{"name": "read"}]}
    for count in (1, 49, 50, 51, 199, 200, 201, 202, 12):
        packet["messages"] = rows[:count]
        for limit in (1000, 5500, 50000):
            monkeypatch.setenv("HERMES_PLUGIN_PAYLOAD_MAX_CHARS", str(limit))
            expected = agent._sanitize_hook_payload({"method": "POST", "body": packet})
            assert json.dumps(
                agent._api_request_payload_for_hook(packet)
            ) == json.dumps(expected)
    monkeypatch.setattr(codex_round, "_MAX_BYTES", 4096)
    for value in (b"custom", "x" * 8192):
        packet["messages"].extend([{"data": value}, {"new": True}])
        expected = agent._sanitize_hook_payload({"method": "POST", "body": packet})
        assert agent._api_request_payload_for_hook(packet) == expected
        saved = agent._codex_round_cache["hook_rows"]["messages", 200][0]
        assert len(saved) < len(packet["messages"]) - 1
        del packet["messages"][-2:]
