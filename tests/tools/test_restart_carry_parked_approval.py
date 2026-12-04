"""The per-turn carry (gateway.restart_turn_handoff_per_turn) and a background subagent parked on its own approval.

Once the old gateway released the profile, the hub sends every answer to the next gateway, so an approval a carried
subagent waits on in the old process can no longer be answered there. The carry held such a subagent to the end of its
boundary window (the carry ceiling, ~17 minutes) and then cut it with a deny. Now:

- the carry hands it over at once: its wait is withdrawn the way a chat turn's parked prompt is (no durable result),
  it stops at that boundary, and the card's record rides with its handoff state (``prompts``);
- the next gateway registers the card under its old id before the subagent runs again, the subagent's stored step
  runs the same call again, and the call adopts that card (same id), which stays listed and answerable there.
"""

import threading
import time

import pytest

from agent import turn_boundary_handoff as boundary
from tests.waiting import wait_until
from tools import approval as A
from tools import approval_gateway_wait as wait_mod
from tools import delegate_tool_handoff as handoff
from tools import prompt_handoff
from tools.interrupt import set_interrupt

ROUTE = "agent:main:local:dm:parked-approval"
REQUEST = {"command": "kill 2330477", "description": "kill a process", "pattern_key": "kill",
           "pattern_keys": ["kill"], "subagent": "port the shaders"}


@pytest.fixture(autouse=True)
def clean(monkeypatch):
    monkeypatch.setattr(wait_mod._ctx, "_fire_approval_hook", lambda name, **kw: None)
    monkeypatch.setattr(wait_mod._ctx, "_get_approval_timeout", lambda: 1800)
    monkeypatch.setattr(handoff, "_registry_progress", lambda child: {})
    import tools.delegate_tool_subunits as subunits
    monkeypatch.setattr(subunits, "hand_off", lambda _agent: [])
    monkeypatch.setattr(subunits, "carry_to_boundaries", lambda _agent: [])
    A._gateway_queues.pop(ROUTE, None)
    prompt_handoff.clear()
    yield
    A._gateway_queues.pop(ROUTE, None)
    prompt_handoff.clear()


class _ParkedChild:
    """A subagent in a tool round whose terminal call waits on its gateway approval card on a tool worker thread,
    and whose loop, once that call returns, stops at the next boundary the handoff asked for."""

    def __init__(self):
        self.session_id = "child-0"
        self._execution_thread_id = 7_000_001
        self._tool_worker_threads, self._tool_worker_threads_lock = set(), threading.Lock()
        self.reasons, self.notified, self.result = [], [], []

    def get_activity_summary(self):
        return {"current_tool": "terminal"}

    def interrupt(self, message=None, *, tool_reason=None, **_kw):
        self.reasons.append(tool_reason)
        with self._tool_worker_threads_lock:
            for tid in self._tool_worker_threads:
                set_interrupt(True, tid)

    def hard_interrupt(self, message=None, *, tool_reason=None):
        self.reasons.append(("hard", tool_reason))

    def start(self):
        def tool_call():
            tid = threading.get_ident()
            with self._tool_worker_threads_lock:
                self._tool_worker_threads.add(tid)
            try:
                self.result.append(wait_mod._await_gateway_decision(ROUTE, self.notified.append, dict(REQUEST)))
            finally:
                set_interrupt(False, tid)
                with self._tool_worker_threads_lock:
                    self._tool_worker_threads.discard(tid)
            # The loop's next boundary: a withdrawn turn stops there whatever the request's top-only flag says.
            if boundary.stop_here(self, tool_round=True):
                self._execution_thread_id = None
                capture = getattr(self, "_handoff_capture", None)
                if capture is not None:
                    capture()
        self.thread = threading.Thread(target=tool_call, daemon=True)
        self.thread.start()
        wait_until(lambda: self.notified and wait_mod.parked_on(self._tool_worker_threads), what="the card")
        return self.notified[0]["request_id"]


def test_a_subagent_parked_on_its_approval_is_handed_over_at_once():
    child = _ParkedChild()
    request_id = child.start()
    state = {}
    started = time.monotonic()
    # A boundary window as long as the real carry's: before the fix the child sat in its wait until it ran out.
    handoff._handoff_fn({0: child})(started, state, boundary_until=started + 120)
    elapsed = time.monotonic() - started
    child.thread.join(5)
    assert elapsed < 10, f"the carry held the parked subagent for {elapsed:.1f}s"
    assert child.reasons[0] == boundary.WITHDRAW_TOOL_REASON  # withdrawn like a chat turn's parked prompt
    assert child.result and child.result[0]["choice"] == "deny" and child.result[0].get("cancelled")
    prompts = state["0"]["prompts"]
    assert [p["prompt_id"] for p in prompts] == [request_id]
    assert prompts[0]["session_key"] == ROUTE and prompts[0]["data"]["command"] == REQUEST["command"]
    assert prompts[0]["data"]["subagent"]  # its card names the subagent on the next gateway too
    assert A.list_gateway_approvals(ROUTE) == []  # nothing left waiting in the old process


def test_a_subagent_that_parks_later_in_the_carry_is_handed_over_then():
    child = _ParkedChild()
    state = {}
    started = time.monotonic()
    worker = threading.Thread(target=handoff._handoff_fn({0: child}), args=(started, state),
                              kwargs={"boundary_until": started + 120}, daemon=True)
    worker.start()
    wait_until(lambda: boundary.requested(child), what="the boundary request")
    request_id = child.start()  # its tool round raises the card after the carry began
    worker.join(10)
    assert not worker.is_alive()
    assert [p["prompt_id"] for p in state["0"]["prompts"]] == [request_id]


def test_the_next_gateway_lists_the_same_card_and_the_rerun_call_adopts_it():
    """The resumed subagent's call raises the approval again: it adopts the card registered from the handoff state
    (same id, no fresh prompt), the card is listed again through the subagent's own transport, and an answer by
    that id reaches the call."""
    child = _ParkedChild()
    request_id = child.start()
    state = {}
    started = time.monotonic()
    handoff._handoff_fn({0: child})(started, state, boundary_until=started + 120)
    child.thread.join(5)

    # The next gateway: the card is back under its old id before the subagent runs again.
    assert handoff._restore_prompts(state["0"]) == [(ROUTE, request_id)]
    assert [p["request_id"] for p in A.list_gateway_approvals(ROUTE)] == [request_id]  # approval.pending
    listed, result = [], []
    rerun = threading.Thread(target=lambda: result.append(
        wait_mod._await_gateway_decision(ROUTE, listed.append, dict(REQUEST))), daemon=True)
    rerun.start()
    wait_until(lambda: listed, what="the card listed again")
    assert [d["request_id"] for d in listed] == [request_id]  # the same card, not a new one
    assert A.resolve_gateway_approval(ROUTE, "once", request_id=request_id) == 1  # approval.respond
    rerun.join(5)
    assert result and result[0]["choice"] == "once" and result[0]["resolved"] is True


def test_a_card_whose_subagent_never_asks_again_leaves_with_its_unit():
    prompt = {"kind": "approval", "prompt_id": "rq-1", "session_key": ROUTE,
              "data": {**REQUEST, "request_id": "rq-1"}, "authority": {}}
    assert handoff._restore_prompts({"prompts": [prompt]}) == [(ROUTE, "rq-1")]
    assert [p["request_id"] for p in A.list_gateway_approvals(ROUTE)] == ["rq-1"]
    assert prompt_handoff.drop_unadopted(ROUTE, "rq-1") is True
    assert A.list_gateway_approvals(ROUTE) == [] and not prompt_handoff.has_approvals(ROUTE)
    assert prompt_handoff.drop_unadopted(ROUTE, "rq-1") is False


def test_a_resumed_child_handed_over_parked_runs_its_last_step_again():
    """The child's stored transcript ends with the assistant step whose call waited on the card: the resumed turn
    re-stages that step (no new user row, no resume note) so ``play_resume`` runs the call again."""
    from agent.turn_boundary_handoff import adopt_turn
    history = [{"role": "user", "content": "port the shaders"},
               {"role": "assistant", "content": "", "tool_calls": [
                   {"id": "c1", "type": "function", "function": {"name": "terminal", "arguments": "{}"}}]}]
    child = type("C", (), {})()
    staged = list(history)
    assert adopt_turn(staged, child) == "port the shaders"
    assert staged == [] and [r["role"] for r in child._resume_turn_rows] == ["assistant"]
    assert boundary.pending_tool_calls(child._resume_turn_rows)[1]  # the waited call runs again
