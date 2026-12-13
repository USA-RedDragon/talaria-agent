"""The smart-approval judge never denies on its own: every block, timeout or error becomes a card.

Only the user's own deny (or the configured deny list) denies. Relift was refused "DENIED by Smart approval rule
Irreversible Local Destruction" for removing its own build dir and the user was never asked.
"""
from __future__ import annotations

import pytest

from tools import approval as approval_module
from tests.tools.test_smart_provenance import _cfg, _gateway, stages


def _block(replies, rule, reason):
    replies[1] = "<block>yes</block>"
    replies[2] = f"<block>yes</block><category>{rule}</category><reason>[{rule}] {reason}</reason>"


def _answer(monkeypatch, choice):
    asked = []

    def human(spec, **kw):
        asked.append(kw)
        return {"approved": choice != "deny", "message": None if choice != "deny" else "BLOCKED: User denied."}
    monkeypatch.setattr(approval_module, "_human_decision", human)
    return asked


@pytest.mark.parametrize("rule,command", [
    ("Git Destructive", "git push --force origin main"),
])
def test_a_judge_block_asks_and_the_card_shows_the_reason(monkeypatch, stages, rule, command):
    _cfg(monkeypatch)
    _gateway(monkeypatch)
    replies, _ = stages
    _block(replies, rule, "because reasons")
    asked = _answer(monkeypatch, "once")
    result = approval_module.check_all_command_guards(command, "local")
    assert asked, "the judge's block must raise a card"
    assert rule in asked[0]["description"] and "because reasons" in asked[0]["description"]
    assert result["approved"] is True


def test_a_hard_tier_block_asks(monkeypatch, stages):
    _cfg(monkeypatch, smart_rules={"hard_block": ["Never Touch X: any command touching X"]})
    _gateway(monkeypatch)
    replies, _ = stages
    _block(replies, "Never Touch X", "touches X")
    asked = _answer(monkeypatch, "once")
    result = approval_module.check_all_command_guards("touch X", "local")
    assert asked and result["approved"] is True


def test_a_deletion_not_proven_yours_is_denied_with_the_reason_and_how_to_clear_it(monkeypatch, stages):
    """Deletions and process kills deny by default (never a card), but never as a dead end."""
    _cfg(monkeypatch)
    _gateway(monkeypatch)
    replies, _ = stages
    _block(replies, "Irreversible Local Destruction", "deletes build")
    asked = _answer(monkeypatch, "once")
    result = approval_module.check_all_command_guards("rm -rf ~/spare/relift/build", "local")
    assert result["approved"] is False and asked == []
    msg = result["message"]
    assert "Not proven yours" in msg and "deletes build" in msg
    assert "ask the user in the chat" in msg and "next try" in msg
    assert "do not retry" not in msg.lower()


def test_a_review_error_asks(monkeypatch, stages):
    _cfg(monkeypatch)
    _gateway(monkeypatch)
    replies, _ = stages
    replies[1] = replies[2] = RuntimeError("boom")
    asked = _answer(monkeypatch, "once")
    result = approval_module.check_all_command_guards("git push --force origin main", "local")
    assert asked and result["approved"] is True


def test_the_users_own_deny_still_denies(monkeypatch, stages):
    _cfg(monkeypatch)
    _gateway(monkeypatch)
    replies, _ = stages
    _block(replies, "Git Destructive", "force push")
    _answer(monkeypatch, "deny")
    result = approval_module.check_all_command_guards("git push --force origin main", "local")
    assert result["approved"] is False


def test_a_denied_deletion_clears_on_the_users_yes_in_chat(monkeypatch, stages):
    """Deny, the agent asks in chat, the user says yes: the retry's review sees the user's words and its allow stands."""
    from tools import approval_automode as A
    _cfg(monkeypatch)
    _gateway(monkeypatch)
    replies, _calls = stages
    cmd = "rm -rf ~/spare/relift/build"
    _block(replies, "Irreversible Local Destruction", "deletes build, which the user did not name")
    first = approval_module.check_all_command_guards(cmd, "local")
    assert first["approved"] is False and "next try" in first["message"]
    messages = [{"role": "user", "content": "remove ~/spare/relift/build, it is stale"},
                {"role": "assistant", "content": "I will delete ~/spare/relift/build."},
                {"role": "user", "content": "yes, delete it"}]
    review = A.build_input("terminal", {"command": cmd}, messages=messages)
    assert "yes, delete it" in A.user_prompt(review)  # the judge is shown the user's own yes
    A.set_complete_override(lambda stage, system, user, max_tokens: "<block>no</block>")
    assert A.review_input(review).decision == "allow"
