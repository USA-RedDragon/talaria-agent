import json
from copy import deepcopy
from unittest.mock import patch

import httpx
import openai

from agent import model_metadata, turn_context
from agent.transports import chat_completions
from tests.agent.test_codex_round_cpu import history, request, tool_round


def test_openrouter_round_reuses_only_matching_strict_history(monkeypatch):
    from run_agent import AIAgent

    monkeypatch.setattr(model_metadata, "fetch_model_metadata", lambda **kw: {})
    base = "https://openrouter.ai/api/v1"
    agent = AIAgent(
        model="deepseek/deepseek-v3.2",
        provider="openrouter",
        api_key="fixture",
        base_url=base,
        quiet_mode=True,
        skip_context_files=True,
        skip_memory=True,
        session_id="router-test",
    )
    agent._current_turn_timestamp = 1700000000
    agent._empty_content_retries = 0
    agent.is_subagent = True
    rows = history()[:21]
    call = rows[1]["tool_calls"][0]
    call.update(
        call_id="internal", extra_content={"google": {"thought_signature": "proof"}}
    )
    bodies = []

    def capture(req):
        bodies.append(req.content)
        return httpx.Response(200, json={"choices": []})

    def assemble(cache):
        before = deepcopy(rows)
        agent._codex_round_cache = cache
        with (
            patch.object(
                turn_context,
                "stamped_reasoning_tokens",
                wraps=turn_context.stamped_reasoning_tokens,
            ) as project,
            patch.object(
                model_metadata,
                "_estimate_message_tokens_cached",
                wraps=model_metadata._estimate_message_tokens_cached,
            ) as price,
        ):
            kwargs, tokens, pressure = request(agent, rows)
        client.chat.completions.create(**kwargs)
        assert rows == before
        return (bodies[-1], tokens, pressure), (project.call_count, price.call_count)

    try:
        with openai.OpenAI(
            api_key="fixture",
            base_url=base,
            http_client=httpx.Client(transport=httpx.MockTransport(capture)),
        ) as client:
            cache = {}
            for signed in (False, True, False):
                monkeypatch.setattr(
                    chat_completions,
                    "_profile_replays_tool_call_signatures",
                    lambda provider: signed,
                )
                expected, _ = assemble(None)
                actual, _ = assemble(cache)
                assert actual == expected
                wire = next(
                    row
                    for row in json.loads(actual[0])["messages"]
                    if row.get("tool_calls")
                )
                assert "call_id" not in wire["tool_calls"][0]
                assert ("extra_content" in wire["tool_calls"][0]) is signed
                rows.extend(tool_round(len(rows)))
                expected, cold = assemble(None)
                actual, warm = assemble(cache)
                assert actual == expected
                assert min(cold) >= len(rows)
                assert warm[0] <= 3, warm
                assert warm[1] <= 2, warm
                call["function"]["arguments"] = json.dumps({"file": str(len(rows))})
                assert assemble(cache)[0] == assemble(None)[0]
    finally:
        agent.close()
