"""A card nobody answered is not a refusal.

Relift's flagged commands waited out ``approvals.timeout`` (30 min) and the agent was then told the user had
NOT consented and to stop for good. Nobody had answered. The agent is told the card expired unanswered, that
this is not a denial, and that the same action may be tried again later (it asks again). An explicit deny keeps
its hard stop.
"""
import pytest

from tools import approval
from tools.approval_context import reset_current_session_key, set_current_session_key

RETRYABLE = "may retry"


@pytest.fixture()
def gateway(monkeypatch):
    key = "agent:test:timeout-retry"
    monkeypatch.setattr(approval.approval_context, "_get_approval_timeout", lambda: 0.1)
    monkeypatch.setattr(approval.approval_context, "_get_approval_mode", lambda: "manual")
    monkeypatch.setattr(approval, "_presence", lambda cb=None: (None, False, True, False))
    token = set_current_session_key(key)
    approval.register_gateway_notify(key, lambda data: None)
    yield key
    approval.unregister_gateway_notify(key)
    reset_current_session_key(token)


def _assert_retryable(result):
    assert result["approved"] is False
    assert result["outcome"] == "timeout"
    assert result["user_consent"] is False
    msg = result["message"]
    assert "unanswered" in msg and "not a denial" in msg.lower()
    assert RETRYABLE in msg
    assert "do not retry" not in msg.lower()
    assert "has not consented" not in msg.lower()
    assert "Silence is not consent" in msg  # nothing ran


def test_a_gateway_card_that_expires_tells_the_agent_it_may_retry(gateway):
    _assert_retryable(approval.check_all_command_guards("rm -rf /var/data", "local"))


def test_an_execute_code_card_that_expires_tells_the_agent_it_may_retry(gateway):
    _assert_retryable(approval.check_execute_code_guard("print('safe test')", "local"))


def test_a_cli_prompt_that_expires_tells_the_agent_it_may_retry(monkeypatch):
    from unittest.mock import patch
    monkeypatch.setenv("HERMES_INTERACTIVE", "1")
    with patch("hermes_cli.config.load_config_readonly", return_value={"approvals": {"mode": "manual"}}):
        result = approval.check_all_command_guards(
            "rm -rf /var/data", "local", approval_callback=lambda *a, **kw: "timeout")
    _assert_retryable(result)


def test_an_explicit_deny_still_stops_the_agent(monkeypatch):
    from unittest.mock import patch
    monkeypatch.setenv("HERMES_INTERACTIVE", "1")
    with patch("hermes_cli.config.load_config_readonly", return_value={"approvals": {"mode": "manual"}}):
        result = approval.check_all_command_guards(
            "rm -rf /var/data", "local", approval_callback=lambda *a, **kw: "deny")
    assert result["outcome"] == "denied"
    assert "Do NOT retry" in result["message"]
