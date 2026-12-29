from copy import deepcopy

from tests.agent import test_codex_round_cpu as rounds

pytest_plugins = ("tests.agent.test_codex_round_cpu",)


def test_wide_transcript_append_reuses_both_projections(replay, monkeypatch):
    from agent import codex_responses_adapter as adapter
    from agent import turn_context

    agent, _, _ = replay
    rows = rounds.compressed_history(agent)
    for row in rows:
        if row["role"] == "tool":
            row["content"] += "🌍"
    cold = rounds.request(agent, rows, current=301)
    cache = agent._codex_round_cache
    assert not cache.get("clean_messages") and not cache.get("clean_input")
    assert len(cache["history"][1]) < len(rows) - 1
    rows.extend(rounds.tool_round(199))
    assert rounds.request(agent, rows, current=301) != cold
    projected = []
    rendered = []
    stamp = turn_context.stamped_reasoning_tokens
    convert = adapter._tool_output_items

    def price(row):
        projected.append(row)
        return stamp(row)

    def render(row, **kwargs):
        rendered.append(row)
        return convert(row, **kwargs)

    monkeypatch.setattr(turn_context, "stamped_reasoning_tokens", price)
    monkeypatch.setattr(adapter, "_tool_output_items", render)
    rows.extend(rounds.tool_round(200))
    original = deepcopy(rows)
    actual = rounds.request(agent, rows, current=301)
    assert len(projected) <= 3
    assert len(rendered) == 1
    assert rows == original
    rows[-8]["content"] = "changed"
    revised = rounds.request(agent, rows, current=301)
    assert revised != actual
    agent._codex_round_cache = None
    assert revised == rounds.request(agent, rows, current=301)
    assert actual == rounds.request(agent, original, current=301)


def test_warm_append_skips_clean_message_and_input_surrogate_scans(replay, monkeypatch):
    from agent import message_sanitization as sanitize

    monkeypatch.delenv("TALARIA_NATIVE_ROUND", raising=False)
    agent, _, _ = replay
    rows = rounds.compressed_history(agent)
    fixes = []
    fix = sanitize._fix_str_field

    def observe(container, key, transform):
        if key in ("content", "output"):
            fixes.append(key)
        return fix(container, key, transform)

    monkeypatch.setattr(sanitize, "_fix_str_field", observe)
    packet = rounds.request(agent, rows, current=301)[0]
    assert fixes.count("content") >= 300
    assert fixes.count("output") >= 160
    assert rounds.request(agent, rows, current=301)[0] == packet
    fixes.clear()
    rows.extend(rounds.tool_round(200))
    rounds.request(agent, rows, current=301)
    assert fixes.count("content") <= 2
    assert fixes.count("output") <= 1
    packet["input"][1]["content"][0]["text"] = "edited\udfff"
    sanitize.sanitize_outbound_kwargs(agent, packet)
    assert packet["input"][1]["content"][0]["text"] == "edited�"
    rows[2]["content"] = "changed\ud800"
    actual = rounds.request(agent, rows, current=301)
    agent._codex_round_cache = None
    assert actual == rounds.request(agent, rows, current=301)


def test_clean_input_budget_and_fallback(replay, monkeypatch):
    from agent import codex_round
    from agent.message_sanitization import sanitize_outbound_kwargs

    monkeypatch.delenv("TALARIA_NATIVE_ROUND", raising=False)

    class Box(dict):
        pass

    agent, _, _ = replay
    rows = [{"text": "a" * 300} for _ in range(10)]
    rows[-2] = Box(text="custom\udfff")
    rows[-1] = "scalar\udfff"
    packet = {"input": rows, "model": "model\ud800"}
    monkeypatch.setattr(codex_round, "_ESTIMATE_TEXT_BYTES", 1600)
    sanitize_outbound_kwargs(agent, packet)
    assert not agent._codex_round_cache.get("clean_input")
    sanitize_outbound_kwargs(agent, packet)
    assert 0 < len(agent._codex_round_cache["clean_input"][0]) < 8
    assert rows[-2]["text"] == "custom�"
    assert rows[-1] == "scalar�"
    assert packet["model"] == "model�"
    rows[1]["text"] = "dirty\udfff"
    rows[-1] = "changed\ud800"
    sanitize_outbound_kwargs(agent, packet)
    assert rows[1]["text"] == "dirty�"
    assert rows[-1] == "changed�"
    assert "clean_input" not in agent._codex_round_cache
