"""MCP trust-gate approval scopes: what a prompt offers is what the answer does.

The ``trust: untrusted`` gate offers Once / Session / Always and honours them per (server, tool)
through the real gateway approval queue; consent prompts (elicitation, sampling, payment fill) offer Once / Session / Always / Deny on every
surface and remember the answer under their remember_key.
"""

from unittest.mock import patch

import pytest

from gateway.session_context import clear_session_vars, set_session_vars
from hermes_cli.config import load_config
from tools import approval, approval_prompt, mcp_tool
from tools import mcp_tool_handlers as handlers
from tools.approval_context import reset_current_session_key, set_current_session_key


@pytest.fixture(autouse=True)
def _isolated_approval_state(monkeypatch):
    monkeypatch.setattr(approval, "_session_approved", {})
    monkeypatch.setattr(approval, "_permanent_approved", set())
    monkeypatch.setattr(approval, "_permanent_approved_by_home", {})
    monkeypatch.setattr(approval, "_permanent_baseline_by_home", {})
    with patch.dict(mcp_tool._server_trust_levels, {"srv": "untrusted"}, clear=True), \
         patch.dict(mcp_tool._tool_read_only_hints, {}, clear=True), \
         patch.dict(mcp_tool._server_cost_policies, {}, clear=True):
        yield


class _Chat:
    """A messaging chat answering every approval card it is sent with ``choice``."""

    def __init__(self, session_key: str, choice: str):
        self.session_key, self.choice, self.cards = session_key, choice, []

    def __enter__(self):
        self._vars = set_session_vars(platform="telegram", session_key=self.session_key)
        self._key = set_current_session_key(self.session_key)
        approval.register_gateway_notify(self.session_key, self._answer)
        return self

    def __exit__(self, *exc):
        approval.unregister_gateway_notify(self.session_key)
        reset_current_session_key(self._key)
        clear_session_vars(self._vars)

    def _answer(self, data: dict) -> None:
        self.cards.append(dict(data))
        approval.resolve_gateway_approval(self.session_key, self.choice, request_id=data["request_id"])


@pytest.mark.parametrize("choice", ["session", "always"])
def test_session_and_always_answers_stop_the_next_prompt_for_that_tool_only(choice):
    with _Chat("tg:chat-a", choice) as chat:
        assert handlers._trust_gate_check("srv", "write") is None
        assert handlers._trust_gate_check("srv", "write") is None
        assert handlers._trust_gate_check("srv", "other") is None  # a sibling tool still asks
    assert len(chat.cards) == 2
    assert chat.cards[0]["allow_session"] is True and chat.cards[0]["allow_permanent"] is True

    with _Chat("tg:chat-b", "deny") as other:
        blocked = handlers._trust_gate_check("srv", "write")
    allowlist = load_config().get("command_allowlist") or []
    if choice == "session":  # another chat is not covered, and nothing reached config
        assert blocked is not None and len(other.cards) == 1
        assert "mcp:srv/write" not in allowlist
    else:
        assert blocked is None and other.cards == []
        assert "mcp:srv/write" in allowlist


def test_handler_rechecks_gate_when_rediscovery_drops_read_only_hint(monkeypatch):
    hints = iter([True, False])
    asked = []
    monkeypatch.setattr(handlers, "_tool_is_read_only", lambda _s, _t: next(hints))
    monkeypatch.setattr(handlers, "_trust_gate_check", lambda *_a, **_kw: None)
    monkeypatch.setattr(handlers, "_check_circuit_breaker", lambda _s: None)
    monkeypatch.setattr(handlers, "_acquire_call_server", lambda _s, _t: (object(), None))
    monkeypatch.setattr(
        handlers, "_ask_for_call",
        lambda server, tool, _charge, _booked, **_kw: asked.append((server, tool)) or "blocked-by-recheck")
    monkeypatch.setattr(handlers, "_dispatch", lambda *_a, **_kw: pytest.fail("must not dispatch"))

    handler = handlers._make_tool_handler("srv", "write", 10.0)

    assert handler({}) == "blocked-by-recheck"
    assert asked == [("srv", "write")]


@pytest.mark.parametrize("choice", ["session", "always"])
def test_consent_offers_every_choice_and_records_under_its_remember_key(choice):
    """Elicitation-style consent: the card offers Once / Session / Always / Deny and a session or always
    answer is remembered under the card's remember_key, so the same ask is not repeated."""
    key = "mcp_elicitation:camera"
    with _Chat("tg:chat-c", choice) as chat:
        assert approval_prompt.request_elicitation_consent(
            "Use the camera?", "server asks", remember_key=key) == "accept"
        assert approval_prompt.request_elicitation_consent(
            "Use the camera?", "server asks", remember_key=key) == "accept"
    assert len(chat.cards) == 1
    assert chat.cards[0]["allow_session"] is True and chat.cards[0]["allow_permanent"] is True
    assert chat.cards[0]["pattern_keys"] == [key]
    assert approval.is_approved("tg:chat-c", key)

    with _Chat("tg:chat-d", "deny") as other:
        blocked = approval_prompt.request_elicitation_consent(
            "Use the camera?", "server asks", remember_key=key)
    if choice == "session":  # another chat is not covered
        assert blocked == "decline" and len(other.cards) == 1
    else:
        assert blocked == "accept" and other.cards == []


def test_consent_once_answer_remembers_nothing(monkeypatch):
    key = "mcp_elicitation:mic"
    with _Chat("tg:chat-e", "once") as chat:
        assert approval_prompt.request_elicitation_consent("Use the mic?", "asks", remember_key=key) == "accept"
        assert approval_prompt.request_elicitation_consent("Use the mic?", "asks", remember_key=key) == "accept"
    assert len(chat.cards) == 2
    assert approval._session_approved == {}

    asked = []
    monkeypatch.setattr("tools.terminal_tool._get_approval_callback",
                        lambda: lambda *a, **kw: asked.append(kw) or "once")
    monkeypatch.setattr(approval_prompt._ctx, "_no_user_can_answer", lambda: False)
    assert approval_prompt.request_elicitation_consent("Fill card?", "pay", remember_key="vault_fill:x") == "accept"
    assert asked[0].get("allow_session", True) is True and asked[0]["allow_permanent"] is True
    assert approval._session_approved == {} and approval._permanent_approved == set()


def test_always_exempt_consent_offers_once_session_and_deny():
    with _Chat("tg:chat-f", "always") as chat:
        assert approval_prompt.request_elicitation_consent(
            "Pay?", "pay", remember_key="vault_pay:x", always_exempt="a payment is never pre-approved") == "accept"
    assert chat.cards[0]["allow_session"] is True and chat.cards[0]["allow_permanent"] is False
    assert chat.cards[0]["always_exempt"]
    assert approval._permanent_approved == set()


def test_consent_without_a_remember_key_is_refused():
    from tools.approval_scope import UnscopedApproval

    with pytest.raises(TypeError):
        approval_prompt.request_elicitation_consent("Use the camera?", "server asks")
    with pytest.raises(UnscopedApproval):
        approval_prompt.request_elicitation_consent("Use the camera?", "server asks", remember_key="")
