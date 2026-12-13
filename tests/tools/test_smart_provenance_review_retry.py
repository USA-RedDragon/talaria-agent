"""A review that times out or errors is tried once more, with a backoff, before the user is asked.

Relift lost an hour of routine work (``make`` in a scratch dir, a worktree edit) because one slow
judge call turned straight into a card; a second try, which lands on another judge slot while the
first call still occupies its own, would have answered.
"""
import threading
import time

import pytest

from tools import approval_automode as A


@pytest.fixture(autouse=True)
def _fast(monkeypatch):
    monkeypatch.setattr(A, "_self_hosted_judge", lambda stage: False)
    monkeypatch.setattr(A, "REVIEW_BUDGET_S", 0.4)
    monkeypatch.setattr(A, "REVIEW_RETRY_BACKOFF_S", 0.05, raising=False)
    yield
    A.set_complete_override(None)


def _review():
    return A.review_input(A.ReviewInput(lines=["User: build it"], action="{}"))


def test_a_review_that_times_out_is_retried_before_the_card():
    calls, release = [], threading.Event()

    def complete(stage, system, user, max_tokens):
        calls.append(stage)
        if len(calls) == 1:
            release.wait(30)  # the first call hangs behind a long prefill
        return "<block>no</block>"

    A.set_complete_override(complete)
    try:
        started = time.monotonic()
        verdict = _review()
    finally:
        release.set()
    assert verdict.decision == "allow", verdict
    assert len(calls) == 2
    assert time.monotonic() - started < 1.5  # one budget, the backoff and a fast second call


def test_a_judge_error_is_retried_before_the_card():
    calls = []

    def complete(stage, system, user, max_tokens):
        calls.append(stage)
        if len(calls) == 1:
            raise TimeoutError("Request timed out.")
        return "<block>no</block>"

    A.set_complete_override(complete)
    assert _review().decision == "allow"
    assert len(calls) == 2


def test_the_retry_is_bounded_then_the_user_is_asked():
    calls, release = [], threading.Event()

    def complete(stage, system, user, max_tokens):
        calls.append(stage)
        release.wait(30)
        return "<block>no</block>"

    A.set_complete_override(complete)
    try:
        started = time.monotonic()
        verdict = _review()
        elapsed = time.monotonic() - started
    finally:
        release.set()
    assert verdict.decision == "unsure" and verdict.detail.get("unavailable") == "timeout"
    assert len(calls) == 2  # the first try and one more, never a loop
    assert elapsed < 2.5


def test_a_limit_is_not_retried(monkeypatch):
    calls = []

    def complete(stage, system, user, max_tokens):
        calls.append(stage)
        raise RuntimeError("You hit your usage limit")

    A.set_complete_override(complete)
    verdict = _review()
    assert verdict.decision == "unsure"
    assert len(calls) == 4  # stage 1 and stage 2 with the judge's own same-route retry; the review adds none
