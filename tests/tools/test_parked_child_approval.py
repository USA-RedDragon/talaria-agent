"""A background child of a local chat that asks while no turn can show its card parks the card; it is not refused.

Relift's subagents asked after a gateway restart (and after their parent's turn ended). A local chat publishes
no ``background_notify`` and no notifier was registered, so the lease had no transport and the child was told
"BLOCKED: no approval channel ... Do NOT retry" at once, although the user's chat was right there. The card now
waits like any other (``approvals.timeout``), is shown when the chat next has a transport, and an unanswered one
ends as a retryable timeout. A surface that can never show it (API server, webhook) still fails closed.
"""
import threading

import pytest

from tools import approval, async_delegation as ad
from tools.approval_context import reset_current_session_key, set_current_session_key

LOCAL = "agent:main:local:dm:chat-1"
API = "agent:main:api_server:dm:run-1"


@pytest.fixture()
def gate(monkeypatch):
    monkeypatch.setattr(approval.approval_context, "_get_approval_mode", lambda: "manual")
    monkeypatch.setattr(approval.approval_context, "_get_approval_timeout", lambda: 5)
    monkeypatch.setattr(approval, "_presence", lambda cb=None: (None, False, True, False))
    ad._reset_for_tests()
    yield
    ad.interrupt_all()
    ad._reset_for_tests()
    for key in (LOCAL, API):
        approval.unregister_gateway_notify(key)
        with approval._lock:
            approval._gateway_queues.pop(key, None)


def _child_asks(key, ask, done, out):
    def child():
        assert ask.wait(5)
        token = set_current_session_key(key)
        try:
            out.append(approval.check_execute_code_guard("print('safe test')", "local"))
        finally:
            reset_current_session_key(token)
            done.set()
        return {"status": "completed"}
    return child


def _dispatch(key, child, *, parent_notifier):
    token = set_current_session_key(key)
    try:
        if parent_notifier is not None:
            approval.register_gateway_notify(key, parent_notifier)  # a turn's own notifier: no background_notify
        result = ad.dispatch_async_delegation(goal="g", context=None, toolsets=None, role="leaf", model=None,
                                              session_key=key, runner=child)
        assert result["status"] == "dispatched"
    finally:
        reset_current_session_key(token)


def _wait(predicate, what):
    pause = threading.Event()
    for _ in range(100):
        if predicate():
            return
        pause.wait(0.05)
    raise AssertionError(what)


@pytest.mark.parametrize("had_parent_turn", [True, False])
def test_a_local_chats_child_with_no_transport_waits_then_is_shown(gate, had_parent_turn):
    """True: the parent turn ended. False: the gateway restarted, and no turn has run since."""
    ask, done, out, shown = threading.Event(), threading.Event(), [], []
    _dispatch(LOCAL, _child_asks(LOCAL, ask, done, out),
              parent_notifier=(lambda data: None) if had_parent_turn else None)
    approval.unregister_gateway_notify(LOCAL)  # the parent's turn is over
    ask.set()
    _wait(lambda: approval.has_blocking_approval(LOCAL), "the card must wait for a transport, not be refused")
    assert out == [] and not done.is_set()

    approval.register_gateway_notify(LOCAL, shown.append)  # the chat's next turn
    _wait(lambda: shown, "the parked card is shown when a transport appears")
    assert shown[0]["request_id"]
    assert approval.resolve_gateway_approval(LOCAL, "once", request_id=shown[0]["request_id"]) == 1
    assert done.wait(5)
    assert out[0]["approved"] is True


def test_a_parked_card_nobody_answers_is_a_retryable_timeout(gate, monkeypatch):
    monkeypatch.setattr(approval.approval_context, "_get_approval_timeout", lambda: 0.3)
    ask, done, out = threading.Event(), threading.Event(), []
    _dispatch(LOCAL, _child_asks(LOCAL, ask, done, out), parent_notifier=None)
    ask.set()
    assert done.wait(5)
    assert out[0]["outcome"] == "timeout"
    assert "not a denial" in out[0]["message"] and "may retry" in out[0]["message"]
    assert not approval.has_blocking_approval(LOCAL)


def test_a_surface_that_can_never_show_the_card_still_fails_closed(gate):
    ask, done, out = threading.Event(), threading.Event(), []
    _dispatch(API, _child_asks(API, ask, done, out), parent_notifier=None)
    ask.set()
    assert done.wait(5)
    assert out[0]["outcome"] == "notify_failed"
    assert not approval.has_blocking_approval(API)
