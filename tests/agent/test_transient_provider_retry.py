"""A transient provider outage (relay failure, DNS gaierror, dropped connection) keeps the turn alive for
``agent.transient_retry_window`` seconds (default 600) of jittered backoff, each wait capped near 60 s,
instead of ending after a few quick attempts and five ladder cycles. Non-transient errors keep their
current fast end."""
from __future__ import annotations

import socket
from unittest.mock import MagicMock, patch

import pytest

from agent.error_classifier import TRANSIENT_REASONS, classify_api_error
from agent.turn_retry_state import TurnRetryState
from tests.agent.test_turn_recovery_autorecover import _Agent, _Err, _settle


class RelayError(RuntimeError):
    """What an account-pool relay raises when its upstream connection cannot be made."""


RELAY_DNS = "relay failure gaierror: [Errno -3] Temporary failure in name resolution (Connection dropped)"


@pytest.mark.parametrize("error", [
    socket.gaierror(-3, "Temporary failure in name resolution"),
    RelayError("relay failure gaierror"),
    RelayError("relay failure: Connection dropped"),
    RuntimeError("Connection dropped"),
    RelayError(RELAY_DNS),
])
def test_relay_and_dns_failures_classify_as_transient(error):
    classified = classify_api_error(error, provider="claude-pool", model="claude-opus-5-5")
    assert classified.reason in TRANSIENT_REASONS
    assert classified.retryable is True


@pytest.mark.real_retry_backoff
def test_ladder_keeps_going_for_the_whole_window_with_capped_jittered_waits():
    agent = _Agent(cycles=5)
    agent._transient_retry_window = 600.0
    retry = TurnRetryState(primary_recovery_attempted=True)
    waits = []
    from agent import turn_recovery_autorecover as ladder
    real = ladder.ladder_wait_seconds

    def recording(cycle, api_error):
        waits.append(real(cycle, api_error))
        return waits[-1]

    with patch.object(ladder, "ladder_wait_seconds", recording):
        actions = []
        for _ in range(200):
            verdict, _ = _settle(agent, _Err(503, "Service temporarily unavailable"), retry=retry)
            actions.append(verdict.action)
            if verdict.action != "continue":
                break
    cycles = actions.count("continue")
    assert actions[-1] == "return"
    assert cycles > 5
    assert all(w <= 60 * 1.2 + 1e-6 for w in waits)
    total = sum(waits)
    assert 600 - 72 <= total <= 600 + 72
    assert any("gave up" in s for s in agent.statuses)


def test_window_zero_keeps_the_cycle_bound():
    agent = _Agent(cycles=5)
    agent._transient_retry_window = 0
    spent = TurnRetryState(primary_recovery_attempted=True, auto_recovery_cycles_used=5)
    verdict, _ = _settle(agent, _Err(503, "down"), retry=spent)
    assert verdict.action == "return"


def test_non_transient_error_never_waits_in_the_window():
    agent = _Agent(cycles=5)
    agent._transient_retry_window = 600.0
    verdict, retry = _settle(agent, _Err(401, "Incorrect API key provided"))
    assert verdict.result.get("nonretryable") and retry.auto_recovery_cycles_used == 0
    assert agent.statuses == []


@pytest.fixture()
def loop_agent():
    from run_agent import AIAgent

    with (
        patch("model_tools.get_tool_definitions", return_value=[]),
        patch("model_tools.check_toolset_requirements", return_value={}),
        patch("agent.process_bootstrap.OpenAI"),
    ):
        agent = AIAgent(
            api_key="test-key-1234567890",
            base_url="https://openrouter.ai/api/v1",
            quiet_mode=True,
            skip_context_files=True,
            skip_memory=True,
        )
        agent.client = MagicMock()
        agent._cached_system_prompt = "You are helpful."
        agent._use_prompt_caching = False
        agent.tool_delay = 0
        agent.compression_enabled = False
        agent.save_trajectories = False
        agent._fallback_chain = []
        agent._try_recover_primary_transport = lambda *a, **k: False
        agent.statuses = []
        agent._emit_diagnostic_status = lambda message, *a, **k: agent.statuses.append(str(message))
        yield agent


def _run(agent, side_effect):
    agent.client.chat.completions.create.side_effect = side_effect
    waited = []

    def fake_wait(agent_, wait_time, *a, **k):
        waited.append(wait_time)
        return None

    with patch("agent.turn_recovery.interruptible_backoff_sleep", fake_wait), \
            patch("agent.turn_api_error.interruptible_backoff_sleep", fake_wait), \
            patch("time.sleep", return_value=None):
        return agent.run_conversation("hello"), waited


def test_agent_defaults_to_a_ten_minute_window(loop_agent):
    assert loop_agent._transient_retry_window == 600.0


@pytest.mark.real_retry_backoff
def test_relay_outage_then_recovery_completes_the_turn(loop_agent):
    from tests.agent.test_run_agent import _mock_response
    failures = 24
    calls = {"n": 0}

    def provider(*a, **k):
        calls["n"] += 1
        if calls["n"] <= failures:
            raise RelayError(RELAY_DNS)
        return _mock_response(content="back online", finish_reason="stop")

    result, waited = _run(loop_agent, provider)
    assert calls["n"] == failures + 1
    assert result.get("failed") is not True
    assert result["final_response"] == "back online"
    assert sum(waited) < 600 + 72 + 3 * 60


@pytest.mark.real_retry_backoff
def test_outage_past_the_window_ends_the_turn_as_retryable_transient(loop_agent):
    result, waited = _run(loop_agent, RelayError(RELAY_DNS))
    assert result["failed"] is True
    assert result["failure_retryable"] is True
    assert result["failure_reason"] in {r.value for r in TRANSIENT_REASONS}
    ladder = [w for w in waited if w >= 12]
    assert len(ladder) > 5
    assert any("gave up" in s for s in loop_agent.statuses)


def test_non_transient_error_ends_fast(loop_agent):
    class AuthError(Exception):
        status_code = 401

    result, waited = _run(loop_agent, AuthError("Incorrect API key provided"))
    assert result["failed"] is True
    assert result["failure_retryable"] is False
    assert not any("retrying automatically" in s for s in loop_agent.statuses)
