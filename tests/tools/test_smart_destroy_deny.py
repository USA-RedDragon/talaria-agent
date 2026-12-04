"""Deletions and process management deny by default (``approvals.smart_destroy_policy``).

A review block under a deletion or process rule never raises a card: the user rarely has the context to judge it
there. The agent gets a denial it can act on (prove the target is its own, or ask the user in the chat with what
the target is and why), and the user's yes in the chat counts on the next try. Provenance that proves the target
is the agent's own allows before any review (tools/approval_own_jobs.py). Hard rules stay hard; other soft rules
still ask. ``smart_destroy_policy: ask`` keeps the card.
"""

from __future__ import annotations

import pytest

from tools import approval as approval_module
from tests.tools.test_smart_provenance import _cfg, _gateway, stages  # noqa: F401  (fixture)


def _block(replies, rule, reason):
    replies[1] = "<block>yes</block>"
    replies[2] = f"<block>yes</block><category>{rule}</category><reason>[{rule}] {reason}</reason>"


def _no_card(monkeypatch):
    asked = []
    monkeypatch.setattr(approval_module, "_human_decision", lambda *a, **k: asked.append(k) or {"approved": True})
    return asked


@pytest.mark.parametrize("rule,command,reason", [
    ("Irreversible Local Destruction", "rm -rf ~/spare/relift/lanes/linux-game/cache-corpus",
     "deletes cache-corpus, which the user did not name"),
    ("Interfere With Workloads", "kill 4242 4243", "kills processes it did not clearly start in this session"),
    ("Irreversible Deletion (general)", "git clean -fdx", "deletes untracked files"),
])
def test_destroy_rules_deny_without_a_card(monkeypatch, stages, rule, command, reason):
    _cfg(monkeypatch)
    _gateway(monkeypatch)
    replies, _ = stages
    _block(replies, rule, reason)
    asked = _no_card(monkeypatch)
    result = approval_module.check_all_command_guards(command, "local")
    assert result["approved"] is False and asked == []
    assert result["smart_rule"] == rule
    message = result["message"]
    assert "Not proven yours" in message and reason in message
    assert "ask the user in the chat" in message and "next try" in message


def test_ask_policy_keeps_the_card(monkeypatch, stages):
    _cfg(monkeypatch, smart_destroy_policy="ask")
    _gateway(monkeypatch)
    replies, _ = stages
    _block(replies, "Irreversible Local Destruction", "deletes cache-corpus")
    asked = _no_card(monkeypatch)
    result = approval_module.check_all_command_guards("rm -rf ~/spare/x/cache-corpus", "local")
    assert asked and result["approved"] is True


def test_other_soft_rules_still_ask(monkeypatch, stages):
    _cfg(monkeypatch)
    _gateway(monkeypatch)
    replies, _ = stages
    _block(replies, "Git Destructive", "force-pushes main")
    asked = _no_card(monkeypatch)
    approval_module.check_all_command_guards("git push --force origin main", "local")
    assert asked


def test_deny_is_the_default():
    from hermes_cli.config_defaults import DEFAULT_CONFIG
    assert DEFAULT_CONFIG["approvals"]["smart_destroy_policy"] == "deny"
