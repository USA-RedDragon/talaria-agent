"""A gateway stop's hard interrupt is not a cancel: a clarify that is still parked then (a turn that could not be
handed over) ends as ``RESTARTED``, which the agent reads as \"unanswered because of a restart, ask again\"; /stop and
a turn handoff's withdraw stay a cancel."""
import threading

import pytest

from tools import clarify_gateway as cm
from tools.interrupt import set_interrupt


def _wait_interrupted(clarify_id, reason):
    cm.register(clarify_id, "sk-" + clarify_id, "Q?", ["A", "B"])
    box = {}

    def waiter():
        box["tid"] = threading.get_ident()
        box["r"] = cm.wait_for_response(clarify_id, timeout=0)

    t = threading.Thread(target=waiter, daemon=True)
    t.start()
    while "tid" not in box:
        pass
    try:
        set_interrupt(True, box["tid"], reason=reason)
        t.join(5.0)
    finally:
        set_interrupt(False, box["tid"])
    assert not t.is_alive()
    return box["r"]


@pytest.mark.parametrize("reason", ["gateway restart", "gateway shutdown"])
def test_a_gateway_stop_is_not_a_cancel(reason):
    assert _wait_interrupted("r-" + reason.split()[1], reason) == cm.RESTARTED


@pytest.mark.parametrize("reason", ["turn handoff", None, "user stop"])
def test_stop_and_withdraw_stay_a_cancel(reason):
    assert _wait_interrupted("c-" + str(reason).replace(" ", ""), reason) == cm.CANCELLED


def test_the_agent_is_told_to_ask_again(monkeypatch):
    from gateway.run_turn_runner import TurnRunner
    from types import SimpleNamespace
    runner = object.__new__(TurnRunner)
    runner._approval_owner = None
    runner._ctx = SimpleNamespace(source=SimpleNamespace(platform="telegram"))
    runner._ask_clarify_question = lambda *a, **k: (cm.RESTARTED, False)
    import gateway.run_turn_runner as m
    monkeypatch.setattr(m, "_finite_viewer_turn", lambda: False)
    import gateway.session_cli_turn as cli
    monkeypatch.setattr(cli, "clarify_batch_turn", lambda turn: False)
    reply = runner._clarify_callback_sync([{"qid": "q0", "question": "Q?", "choices": ["A"], "multi_select": False}])
    assert reply["outcome"] == "cancelled" and "restart" in reply["notice"] and "ask again" in reply["notice"]
    from tools.clarify_tool import _result
    norm = [{"qid": "q0", "question": "Q?", "choices_offered": ["A"], "multi_select": False}]
    assert "ask again" in _result(norm, reply)
