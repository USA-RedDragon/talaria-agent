"""A smart-approval review never holds a tool call past ``REVIEW_BUDGET_S``: a judge that has not
decided by then (slow, rate limited, retrying across routes) gives way to the approval card at once,
and the card offers once, this chat, always and deny."""
import threading
import time

import pytest

from tools import approval_automode as A


@pytest.fixture()
def slow_judge(monkeypatch):
    release = threading.Event()

    def complete(stage, system, user, max_tokens):
        release.wait(30)
        return "<block>no</block>"

    monkeypatch.setattr(A, "_self_hosted_judge", lambda stage: False)
    monkeypatch.setattr(A, "REVIEW_BUDGET_S", 0.5)
    monkeypatch.setattr(A, "REVIEW_RETRIES", 0)  # the retry has its own tests (test_smart_provenance_review_retry)
    A.set_complete_override(complete)
    yield release
    release.set()
    A.set_complete_override(None)


def _review():
    return A.review_input(A.ReviewInput(lines=["User: capture the packets"], action="{}"))


def test_a_slow_judge_gives_way_to_the_card_at_the_budget(slow_judge):
    started = time.monotonic()
    verdict = _review()
    elapsed = time.monotonic() - started
    assert 0.4 <= elapsed < 2
    assert verdict.decision == "unsure" and verdict.detail.get("unavailable") == "timeout"
    assert verdict.card_text.startswith("Smart approval could not review this: the review model was unavailable")
    assert "Approve or deny it yourself." in verdict.card_text


def test_a_fast_judge_is_unchanged(monkeypatch):
    monkeypatch.setattr(A, "_self_hosted_judge", lambda stage: False)
    A.set_complete_override(lambda stage, system, user, max_tokens: "<block>no</block>")
    try:
        assert _review().decision == "allow"
    finally:
        A.set_complete_override(None)


def test_the_default_budget_is_fifteen_seconds():
    assert A.REVIEW_BUDGET_S == 15.0


def _smart_gateway(monkeypatch, session_key="budget-test"):
    from tools import approval, approval_context
    cfg = {"mode": "smart", "smart_provenance": True}
    monkeypatch.setattr(approval_context, "_get_approval_config", lambda: cfg)
    monkeypatch.setattr(approval_context, "_get_approval_mode", lambda: "smart")
    monkeypatch.setattr(approval, "_YOLO_MODE_FROZEN", False)
    monkeypatch.setenv("HERMES_EXEC_ASK", "1")
    monkeypatch.setenv("HERMES_SESSION_KEY", session_key)
    monkeypatch.delenv("HERMES_CRON_SESSION", raising=False)
    approval.clear_session(session_key)
    approval._permanent_approved.clear()
    return approval


def test_a_timed_out_review_shows_the_card_at_once(monkeypatch, slow_judge):
    approval = _smart_gateway(monkeypatch)
    asked = []

    def human(spec, **k):
        asked.append(k)
        return {"approved": False, "message": "BLOCKED: denied by the user."}

    monkeypatch.setattr(approval, "_human_decision", human)
    started = time.monotonic()
    result = approval.check_all_command_guards("tcpdump -i eth0 -c 3", "local")
    assert time.monotonic() - started < 3
    assert result["approved"] is False
    assert len(asked) == 1 and asked[0]["review_blocked"] is True
    assert asked[0]["description"].startswith("Smart approval could not review this")
    # The card is the standard one: no option is taken away (once, this chat, always, deny).
    assert asked[0].get("allow_permanent", True) is not False
