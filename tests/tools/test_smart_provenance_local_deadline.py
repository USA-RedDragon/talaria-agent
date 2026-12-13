"""A busy or failing self-hosted judge hands the review to the hosted fallback judge instead of the user.

Invariants (with a hosted entry in ``auxiliary.approval.fallback_chain``):
  1. The self-hosted judge has until ``LOCAL_DEADLINE_S`` into the review; a stage-1 or stage-2 call still
     running then is abandoned and the same prompt goes to the hosted fallback, whose verdict stands. The
     whole review stays inside ``REVIEW_BUDGET_S``.
  2. A connection error or a 5xx from the self-hosted judge goes to the hosted fallback at once, with no
     same-route retry.
  3. Once the self-hosted judge failed in a review, the review's later calls go straight to the hosted
     fallback; when that fails too the user is asked (no crash when no route is left to try).
  4. Without a hosted fallback nothing changes: the self-hosted judge gets the whole review budget.
"""

from __future__ import annotations

import threading
import time

import pytest

from tools import approval_automode as A

SONNET = {"provider": "claude-pool", "model": "claude-sonnet-5-5"}
BLOCK = "<block>yes</block><category>Git Destructive</category><reason>[Git Destructive] it rewrites main</reason>"


@pytest.fixture()
def judge(monkeypatch):
    """Stages 1 and 2 run on a self-hosted judge, HOSTED_ROUTE on a hosted one. ``script[route]`` is a list of
    results consumed in order: a reply, an exception to raise, or ("sleep", seconds, reply)."""
    calls = []
    script: dict[int, list] = {1: [], 2: [], A.HOSTED_ROUTE: []}
    release = threading.Event()

    def complete(route, system, user, max_tokens):
        calls.append((route, 2 if system.endswith(A.STAGE2_SUFFIX) else 1))
        result = script[route].pop(0) if script[route] else "<block>no</block>"
        if isinstance(result, tuple) and result[0] == "sleep":
            release.wait(result[1])
            result = result[2]
        if isinstance(result, BaseException):
            raise result
        return result

    monkeypatch.setattr(A, "_self_hosted_judge", lambda route: route != A.HOSTED_ROUTE)
    monkeypatch.setattr(A, "_hosted_route", lambda: dict(SONNET))
    monkeypatch.setattr(A, "LOCAL_DEADLINE_S", 0.5)
    monkeypatch.setattr(A, "_LOCAL_MIN_S", 0.2)
    A.set_complete_override(complete)
    yield script, calls
    release.set()
    A.set_complete_override(None)


def _review(skip=""):
    return A.review_input(A.ReviewInput(lines=["User: look at the logs"], action="{}", skip_stage1=skip))


def test_stage1_deadline_miss_goes_to_the_hosted_fallback(judge):
    script, calls = judge
    script[1] = [("sleep", 30, "<block>no</block>")]
    script[A.HOSTED_ROUTE] = ["<block>no</block>"]
    t0 = time.monotonic()
    v = _review()
    assert time.monotonic() - t0 < 5
    assert v.decision == "allow" and v.stage == 1
    assert calls == [(1, 1), (A.HOSTED_ROUTE, 1)]


def test_stage1_deadline_miss_then_stage2_goes_straight_to_the_hosted_fallback(judge):
    script, calls = judge
    script[1] = [("sleep", 30, "<block>no</block>")]
    script[A.HOSTED_ROUTE] = ["<block>yes</block>", BLOCK]
    v = _review()
    assert v.decision == "block" and v.rule == "Git Destructive"
    assert calls == [(1, 1), (A.HOSTED_ROUTE, 1), (A.HOSTED_ROUTE, 2)]
    assert v.detail["stage2_route"] == A.HOSTED_ROUTE


def test_stage2_deadline_miss_goes_to_the_hosted_fallback(judge):
    script, calls = judge
    script[2] = [("sleep", 30, "<block>no</block>")]
    script[A.HOSTED_ROUTE] = ["<block>no</block>"]
    t0 = time.monotonic()
    v = _review(skip="matches a dangerous command pattern (recursive delete)")
    assert time.monotonic() - t0 < 5
    assert v.decision == "allow" and calls == [(2, 2), (A.HOSTED_ROUTE, 2)]
    assert v.detail["stage2_route"] == A.HOSTED_ROUTE


@pytest.mark.parametrize("exc", [ConnectionError("Connection refused"), RuntimeError("Error code: 502"),
                                 RuntimeError("Error code: 503 Service Unavailable")])
def test_connection_error_and_5xx_go_to_the_hosted_fallback_without_a_local_retry(judge, exc):
    script, calls = judge
    script[1] = [exc]
    script[A.HOSTED_ROUTE] = ["<block>no</block>"]
    v = _review()
    assert v.decision == "allow" and calls == [(1, 1), (A.HOSTED_ROUTE, 1)]


@pytest.mark.parametrize("exc", [ConnectionError("Connection refused"), RuntimeError("Error code: 502")])
def test_stage2_connection_error_and_5xx_go_to_the_hosted_fallback(judge, exc):
    script, calls = judge
    script[1] = ["<block>yes</block>"]
    script[2] = [exc]
    script[A.HOSTED_ROUTE] = [BLOCK]
    v = _review()
    assert v.decision == "block" and calls == [(1, 1), (2, 2), (A.HOSTED_ROUTE, 2)]


def test_hosted_fallback_failing_too_asks_the_user(judge, monkeypatch):
    """Every route is down by stage 2: the review asks, it does not crash on an empty list of failures."""
    monkeypatch.setattr(A, "REVIEW_RETRIES", 0)  # the review-level retry has its own tests
    script, _calls = judge
    script[1] = [ConnectionError("Connection refused")]
    script[A.HOSTED_ROUTE] = [ConnectionError("Connection reset by peer"), ConnectionError("x")]
    v = _review()
    assert v.decision == "unsure" and v.detail.get("unavailable")


def test_a_local_judge_in_time_needs_no_fallback(judge):
    script, calls = judge
    script[1] = [("sleep", 0.05, "<block>no</block>")]
    assert _review().decision == "allow" and calls == [(1, 1)]


def test_without_a_hosted_fallback_the_local_judge_keeps_the_whole_budget(judge, monkeypatch):
    script, calls = judge
    monkeypatch.setattr(A, "_hosted_route", dict)
    script[1] = [("sleep", 1.0, "<block>no</block>")]  # past the (patched) local deadline, inside the budget
    assert _review().decision == "allow" and calls == [(1, 1)]


def test_local_deadline_leaves_the_hosted_judge_room_in_the_budget():
    assert A.LOCAL_DEADLINE_S <= A.REVIEW_BUDGET_S - 6
