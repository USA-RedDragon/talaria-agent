"""Smart approval's judge, for a pool chat whose accounts are all out, moves to the pooled API credit provider
(``claude-credits``) when the plugin has it, and so uses the one key selection every call of that provider uses; a
plugin without it keeps the per-account estimate. A chat on ``claude-credits`` is a chat on an API-key provider:
both stages run on it. The model call and the plugin's credit module are faked; routing and card text are real."""

from __future__ import annotations

import sys
from types import SimpleNamespace

import pytest

from tests.tools.test_smart_provenance_judge_account import (  # noqa: F401  (fixtures and helpers)
    API, POOL_CHAT, PoolExhausted, _chat, _credit, _credits, _review, models,
)
from tools import approval_judge_route as R

CREDITS_CHAT = _chat("claude-credits")


class _PooledCredits:
    """The claude-accounts credits module as far as the judge reads it: keys() and pick()."""

    def __init__(self, *rows):
        self.rows = [SimpleNamespace(acct=SimpleNamespace(id=i), left=left, available=left != 0) for i, left in rows]
        self.picked: list = []

    def keys(self):
        return list(self.rows)

    def pick(self, rows, session_id, skip=()):
        self.picked.append(session_id)
        return next((r for r in rows if r.available), None)


@pytest.fixture()
def pooled(models, monkeypatch):
    def install(*rows):
        module = _PooledCredits(*rows)
        monkeypatch.setitem(sys.modules, R.ACCOUNTS_CREDITS, module)
        return module
    yield install
    sys.modules.pop(R.ACCOUNTS_CREDITS, None)


def test_pool_exhausted_moves_both_stages_to_the_pooled_credits(models, pooled):
    models.down["claude-pool"] = PoolExhausted("All Claude accounts are at their limit. The first frees up at 10:09 PM.")
    credits = pooled(("jaam", 12.5), ("caam", 71.25))
    v = _review(POOL_CHAT)
    assert models.providers() == [(1, "claude-pool"), (1, "claude-credits"), (2, "claude-credits")]
    assert v.decision == "block" and v.detail["judge_account"] == "claude-credits"
    assert v.card_text.endswith("Reviewed on API credits.")
    assert credits.picked == [None]  # asked once: the provider chooses the key for each call by itself


def test_the_choice_is_the_total_credit_left(pooled):
    pooled(("jaam", 12.5), ("caam", 71.25), ("maam", None))
    assert R.claude_api_credit_choice() == ("claude-credits", 83.75)


def test_no_key_that_can_serve_asks_the_user_with_the_pool_words(models, pooled):
    models.down["claude-pool"] = PoolExhausted("All Claude accounts are at their limit. The first frees up at 10:09 PM.")
    pooled(("jaam", 0), ("caam", 0))
    v = _review(POOL_CHAT)
    assert {p for _s, p in models.providers()} == {"claude-pool"}
    assert v.decision == "unsure" and v.detail["unavailable"] == "pool" and "API credits" not in v.card_text


def test_a_plugin_without_the_pooled_provider_keeps_the_per_account_estimate(models):
    models.down["claude-pool"] = PoolExhausted("All Claude accounts are at their limit.")
    _credits(jaam=_credit("jaam", 12.5), caam=_credit("caam", 71.25))
    v = _review(POOL_CHAT)
    assert v.detail["judge_account"] == "claude-api-caam"


def test_a_broken_credits_module_does_not_stop_the_review_from_asking(models, monkeypatch):
    models.down["claude-pool"] = PoolExhausted("All Claude accounts are at their limit.")
    monkeypatch.setitem(sys.modules, R.ACCOUNTS_CREDITS, SimpleNamespace(keys=lambda: 1 / 0, pick=lambda *a: None))
    v = _review(POOL_CHAT)
    assert v.decision == "unsure" and {p for _s, p in models.providers()} == {"claude-pool"}


def test_a_chat_on_the_pooled_credits_runs_both_judge_stages_on_them(models):
    v = _review(CREDITS_CHAT)
    assert models.providers() == [(1, "claude-credits"), (2, "claude-credits")]
    assert v.detail["judge_account"] == "claude-credits" and v.card_text.endswith("Reviewed on API credits.")


def test_the_chosen_credits_failing_is_named_on_the_card(models, pooled):
    models.down["claude-pool"] = PoolExhausted("All Claude accounts are at their limit.")
    models.down["claude-credits"] = RuntimeError("API Error: 429 rate limit")
    pooled(("caam", 5.0))
    v = _review(POOL_CHAT)
    assert v.decision == "unsure" and "all Claude accounts are at their limit; API credits: it is at its usage limit" in v.card_text
