"""Tests for gateway /goal verdict-message delivery.

The judge verdict message ("✓ Goal achieved", "⏸ budget exhausted", etc.)
must reach the user after each turn. Before this fix the code checked
``hasattr(adapter, "send_message")`` — but adapters expose ``send()``,
never ``send_message``, so the check always evaluated False and users
never saw verdicts. This test locks in the fix.
"""

from __future__ import annotations

import asyncio
import json
from datetime import datetime
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import MagicMock, patch

import pytest

from gateway.config import GatewayConfig, Platform, PlatformConfig
from gateway.session import SessionEntry, SessionSource, build_session_key


@pytest.fixture()
def hermes_home(tmp_path, monkeypatch):
    home = tmp_path / ".hermes"
    home.mkdir()
    monkeypatch.setattr(Path, "home", lambda: tmp_path)
    monkeypatch.setenv("HERMES_HOME", str(home))

    from hermes_cli import goals

    goals._DB_CACHE.clear()
    # Pre-warm the SessionDB cache from this SYNC context. The tests call
    # GoalManager.set() on the event-loop thread, where _get_session_db()
    # refuses to construct SessionDB inline (loop-liveness guard) and only
    # waits _DB_BOOTSTRAP_LOOP_WAIT_S for a background bootstrap. On a loaded
    # CI runner the init overruns that window, the goal write is silently
    # dropped by design, and the continuation path no-ops — the recurring
    # sends == [] flake. Warming here uses the direct construction path, so
    # the loop-thread set() always finds a cached DB.
    goals._get_session_db()
    yield home
    goals._DB_CACHE.clear()


def _make_source() -> SessionSource:
    return SessionSource(
        platform=Platform.TELEGRAM,
        user_id="u1",
        chat_id="c1",
        user_name="tester",
        chat_type="dm",
    )


class _RecordingAdapter:
    """Minimal adapter that records send() invocations."""

    def __init__(self) -> None:
        self._pending_messages: dict = {}
        self.sends: list[dict] = []

    async def send(self, chat_id: str, content: str, reply_to=None, metadata=None):
        self.sends.append({"chat_id": chat_id, "content": content, "metadata": metadata})

        class _R:
            success = True
            message_id = "mock-msg"

        return _R()


def _make_runner_with_adapter(session_id: str | None = None):
    from gateway.run import GatewayRunner
    import uuid

    runner = object.__new__(GatewayRunner)
    runner.config = GatewayConfig(
        platforms={Platform.TELEGRAM: PlatformConfig(enabled=True, token="***")},
    )
    runner.adapters = {}
    runner._running_agents = {}

    src = _make_source()
    # Default to a unique session_id so parallel runs
    # don't see each other's GoalManager state (DEFAULT_DB_PATH gets frozen at
    # module-import time, defeating per-test HERMES_HOME monkeypatches).
    session_entry = SessionEntry(
        session_key=build_session_key(src),
        session_id=session_id or f"goal-sess-{uuid.uuid4().hex[:8]}",
        created_at=datetime.now(),
        updated_at=datetime.now(),
        platform=Platform.TELEGRAM,
        chat_type="dm",
    )

    runner.session_store = MagicMock()
    runner.session_store.get_or_create_session.return_value = session_entry
    runner.session_store._generate_session_key.return_value = build_session_key(src)

    adapter = _RecordingAdapter()
    runner.adapters[Platform.TELEGRAM] = adapter
    return runner, adapter, session_entry, src


async def _drain_until(condition, timeout=5.0):
    """Yield to the event loop until ``condition()`` is truthy (bounded).

    The goal-continuation path finishes its sends/enqueues on spawned tasks;
    a fixed 0.05s sleep raced them on loaded CI runners (#88975). Returns as
    soon as the condition holds — the asserts after the call stay exact.
    """
    deadline = asyncio.get_event_loop().time() + timeout
    while not condition() and asyncio.get_event_loop().time() < deadline:
        await asyncio.sleep(0.01)


@pytest.mark.asyncio
async def test_goal_verdict_continue_enqueues_continuation(hermes_home):
    """When the judge says continue, both the 'continuing' status and the
    continuation-prompt event must be delivered. The continuation prompt is
    routed through the adapter's pending-messages FIFO so the goal loop
    proceeds on the next turn."""
    runner, adapter, session_entry, src = _make_runner_with_adapter()

    from hermes_cli.goals import GoalManager

    mgr = GoalManager(session_entry.session_id)
    mgr.set("polish the docs")

    with patch("hermes_cli.goals.judge_goal", return_value=("continue", "still needs work", False, None, False)):
        await runner._post_turn_goal_continuation(
            session_entry=session_entry,
            source=src,
            final_response="here's a partial edit",
        )
        await _drain_until(lambda: adapter.sends and adapter._pending_messages)

    # Status line sent back
    assert len(adapter.sends) == 1
    assert "Continuing toward goal" in adapter.sends[0]["content"]
    # Continuation prompt enqueued for next turn
    assert adapter._pending_messages, "continuation prompt must be enqueued in pending_messages"


@pytest.mark.asyncio
async def test_goal_verdict_budget_exhausted_sends_pause(hermes_home):
    """When the budget is exhausted, a '⏸ Goal paused' message must be sent
    and no further continuation enqueued."""
    runner, adapter, session_entry, src = _make_runner_with_adapter()

    from hermes_cli.goals import GoalManager, save_goal

    mgr = GoalManager(session_entry.session_id, default_max_turns=2)
    state = mgr.set("tiny goal", max_turns=2)
    state.turns_used = 2
    save_goal(session_entry.session_id, state)

    with patch("hermes_cli.goals.judge_goal", return_value=("continue", "keep going", False, None, False)):
        await runner._post_turn_goal_continuation(
            session_entry=session_entry,
            source=src,
            final_response="still partial",
        )
        await _drain_until(lambda: adapter.sends)

    assert len(adapter.sends) == 1
    content = adapter.sends[0]["content"]
    assert "paused" in content.lower()
    assert "turns used" in content.lower()
    # No continuation enqueued when budget is exhausted
    assert not adapter._pending_messages


@pytest.mark.asyncio
@pytest.mark.parametrize("explicit_goal", [True, False], ids=["configured-goal", "profile-main"])
async def test_gateway_goal_judge_uses_chat_model_profile(hermes_home, monkeypatch, explicit_goal):
    from agent import auxiliary_client as aux
    from hermes_cli.goals import GoalManager

    runner, adapter, entry, source = _make_runner_with_adapter()
    deepseek = "deepseek/deepseek-v4.1-flash-1214"
    main_model = "deepseek/other" if explicit_goal else deepseek
    settings = {"auxiliary": {"goal_judge": {"provider": "openrouter", "model": deepseek}}} if explicit_goal else {}
    (hermes_home / "model-profiles.json").write_text(json.dumps({
        "profiles": [{"id": "open-weights", "name": "Open weights", "settings": settings}],
        "chats": {entry.session_id: {"profile": "open-weights"}},
    }))
    (hermes_home / "config.yaml").write_text(
        "model: {provider: claude-pool, default: 'claude-sonnet-5-5[1m]'}\n"
        "auxiliary: {goal_judge: {provider: custom, model: qwen3.6-35b-a3b-iq4xs}}\n"
    )
    runner._session_state(entry.session_key).turn.agent = SimpleNamespace(
        provider="openrouter", model=main_model, session_id=entry.session_id,
    )
    await asyncio.to_thread(GoalManager(entry.session_id).set, "fix the synthetic issue")
    calls = []

    def fake_client(provider, model, **_):
        def create(**kwargs):
            calls.append((provider, kwargs["model"]))
            return SimpleNamespace(choices=[SimpleNamespace(message=SimpleNamespace(
                content='{"verdict":"done","reason":"issue fixed"}',
            ))])
        return SimpleNamespace(chat=SimpleNamespace(completions=SimpleNamespace(create=create))), model

    monkeypatch.setattr(aux, "_get_cached_client", fake_client)
    await runner._post_turn_goal_continuation(
        session_entry=entry, source=source, final_response="I fixed the synthetic issue.",
    )

    assert calls == [("openrouter", deepseek)]
    assert any("Goal achieved" in send["content"] for send in adapter.sends)


@pytest.mark.asyncio
@pytest.mark.parametrize("failure,empty_fallback", [("http", False), ("http", True), ("unavailable", True)],
                         ids=["verdict", "empty", "no-client"])
async def test_gateway_goal_judge_falls_back_to_session_runtime(hermes_home, monkeypatch, failure, empty_fallback):
    import httpx
    from openai import APIStatusError

    from agent import auxiliary_client as aux
    from hermes_cli.goals import GoalManager

    runner, adapter, entry, source = _make_runner_with_adapter()
    (hermes_home / "config.yaml").write_text(
        "model: {provider: claude-pool, default: global-main}\n"
        "auxiliary:\n  goal_judge:\n    provider: custom\n    model: unavailable-judge\n"
        "    retries: 0\n    fallback_chain: [{provider: claude-pool, model: global-fallback}]\n"
    )
    endpoint = "https://session-endpoint.example/v1"
    (hermes_home / "model-profiles.json").write_text(json.dumps({
        "profiles": [{"id": "judge-outage", "name": "Judge outage", "settings": {
            "auxiliary": {"goal_judge": {"provider": "custom", "model": "unavailable-judge",
                                         "base_url": "https://judge.example/v1"}},
        }}],
        "chats": {entry.session_id: {"profile": "judge-outage"}},
    }))
    runner._session_state(entry.session_key).turn.agent = SimpleNamespace(
        provider="openrouter", model="deepseek/session-model", session_id=entry.session_id,
        base_url=endpoint, api_key="test-session-key", api_mode="chat_completions",
    )
    mgr = GoalManager(entry.session_id)
    await asyncio.to_thread(mgr.set, "fix the synthetic issue")
    calls = []
    selected = []

    def client_for(provider, model, base_url):
        def create(**kwargs):
            calls.append((provider, kwargs["model"]))
            if model == "unavailable-judge":
                response = httpx.Response(502, request=httpx.Request("POST", "https://judge.example/v1"))
                raise APIStatusError("bad gateway", response=response, body=None)
            content = "   " if empty_fallback else '{"verdict":"done","reason":"issue fixed"}'
            return SimpleNamespace(choices=[SimpleNamespace(message=SimpleNamespace(content=content))])
        return SimpleNamespace(base_url=base_url, chat=SimpleNamespace(completions=SimpleNamespace(create=create))), model

    def fallback_client(provider, model, **kwargs):
        selected.append((provider, model, kwargs))
        return client_for(provider, model, kwargs.get("explicit_base_url"))

    def primary_client(provider, model, **_):
        if failure == "unavailable" and model == "unavailable-judge":
            return None, None
        return client_for(provider, model, "https://judge.example/v1")

    monkeypatch.setattr(aux, "_get_cached_client", primary_client)
    monkeypatch.setattr(aux, "resolve_provider_client", fallback_client)
    monkeypatch.setattr(runner, "_enqueue_goal_continuation", lambda *_: asyncio.sleep(0))
    await runner._post_turn_goal_continuation(
        session_entry=entry, source=source, final_response="I fixed the synthetic issue.",
    )

    if failure == "http":
        assert calls[0] == ("custom", "unavailable-judge")
    else:
        assert len(calls) == 1
    assert calls[-1] == ("openrouter", "deepseek/session-model")
    assert selected[-1][2]["explicit_base_url"] == endpoint
    assert selected[-1][2]["explicit_api_key"] == "test-session-key"
    assert selected[-1][2]["api_mode"] == "chat_completions"
    state = await asyncio.to_thread(GoalManager, entry.session_id)
    assert state.state.consecutive_parse_failures == 0
    if empty_fallback:
        assert state.state.consecutive_transport_failures == 1
    else:
        assert any("Goal achieved" in send["content"] for send in adapter.sends)


@pytest.mark.asyncio
@pytest.mark.parametrize("phase", ["judge", "gate"])
async def test_goal_verdict_is_discarded_when_turn_generation_is_invalidated(hermes_home, monkeypatch, phase):
    from threading import Event

    from hermes_cli import goals

    runner, adapter, entry, source = _make_runner_with_adapter()
    generation = runner._begin_session_run_generation(entry.session_key)
    manager = goals.GoalManager(entry.session_id)
    await asyncio.to_thread(manager.set, "finish the synthetic goal")
    started, release = Event(), Event()
    judge_calls = []

    def block():
        started.set()
        assert release.wait(5)

    def judge(*args, **kwargs):
        judge_calls.append(True)
        if phase == "judge":
            block()
        return "continue", "another step needed", False, None, False

    def gate(*args, **kwargs):
        block()
        return False, 1, "synthetic gate failed"

    if phase == "gate":
        await asyncio.to_thread(manager.add_gate, "fixture-command")
        monkeypatch.setattr(goals, "_gate_workspace", lambda: (str(hermes_home), None))
        monkeypatch.setattr(goals, "run_gate", gate)
    monkeypatch.setattr(goals, "judge_goal", judge)
    task = asyncio.create_task(runner._post_turn_goal_continuation(
        session_entry=entry, source=source, final_response="work started", run_generation=generation,
    ))
    try:
        assert await asyncio.to_thread(started.wait, 5)
        runner._begin_session_run_generation(entry.session_key)
    finally:
        release.set()
        await task

    manager = await asyncio.to_thread(goals.GoalManager, entry.session_id)
    assert manager.state.turns_used == 0
    assert not adapter.sends
    assert not adapter._pending_messages
    assert len(judge_calls) == int(phase == "judge")


