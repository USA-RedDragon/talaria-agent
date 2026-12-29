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

    for name in ("middleware", "cache_warming", "hook_payload", "hook_observer", "hook_plugins"):
        assert count("model.request_assembly." + name) >= 3, name
    for field in ("clean_messages", "clean_input"):
        assert count(f"request_cache.{field}.miss") == 2
        assert count(f"request_cache.{field}.hit") == 1
    assert count("request_cache.hook_input.miss") >= 1
    assert count("request_cache.hook_tools.hit") >= 2
