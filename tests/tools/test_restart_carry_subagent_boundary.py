"""The per-turn carry (gateway.restart_turn_handoff_per_turn) and the background subagents it hands over.

- An agent whose turn ended no longer names the thread that ran it: thread idents are reused at once, so a subagent
  stopped for the restart while it waited aimed its interrupt at whatever ran on that ident next (another chat's
  foreground device command ended with ``[Command interrupted]``, exit 130).
- A subagent in a turn is carried to its next step boundary like a chat turn: its model call and its tool round
  finish on the old gateway and it stops at the top of its next iteration, so the next gateway repeats no call.
- A unit whose children all finished during the carry is still handed over: the next gateway owns the chats.
"""

import threading
import time

import pytest

import run_agent
from agent import conversation_loop, turn_boundary_handoff as boundary
from agent.turn_context import _bind_interrupt_scope
from tests.waiting import wait_until
from tools import async_delegation as ad
from tools import delegate_tool_handoff as handoff
from tools.interrupt import is_interrupted, is_thread_interrupted, set_interrupt


def _bare_agent():
    from run_agent import AIAgent
    agent = AIAgent.__new__(AIAgent)
    agent._interrupt_requested = False
    agent._interrupt_message = None
    agent._hard_interrupt_requested = threading.Event()
    agent._execution_thread_id = None
    agent._interrupt_thread_signal_pending = False
    agent._active_children = []
    agent._active_children_lock = threading.Lock()
    agent.quiet_mode = True
    agent.provider, agent.model, agent._base_url = "openrouter", "test/model", "http://localhost:1234"
    agent.session_id = "child-0"
    return agent


@pytest.fixture
def one_turn(monkeypatch):
    """``run_conversation`` around a turn body that only binds its thread, as the real one does first."""
    import agent.turn_context as turn_context
    import agent.turn_finalizer as turn_finalizer
    import agent.voice_turn_route as voice_turn_route

    def turn(agent, *_a, **_k):
        _bind_interrupt_scope(agent, lambda: run_agent)
        return {"final_response": "", "messages": [], "completed": True}
    monkeypatch.setattr(conversation_loop, "_run_conversation_turn", turn)
    monkeypatch.setattr(turn_context, "export_current_turn_boundary", lambda _a, result, _m: result)
    monkeypatch.setattr(turn_finalizer, "settle_held_final", lambda *_a: None)
    monkeypatch.setattr(voice_turn_route, "end_voice_turn_route", lambda *_a: None)
    monkeypatch.setattr(conversation_loop, "_close_durable_failed_turn", lambda *_a: None)
    monkeypatch.setattr(conversation_loop, "_hand_back_leftover_steer", lambda *_a: None)

    def run(agent):
        seen = {}

        def body():
            seen["tid"] = threading.get_ident()
            conversation_loop.run_conversation(agent, "go")
        worker = threading.Thread(target=body)
        worker.start()
        worker.join(5)
        return seen["tid"]
    return run


def test_a_finished_turn_releases_its_thread(one_turn):
    agent = _bare_agent()
    tid = one_turn(agent)
    assert agent._execution_thread_id is None
    agent.hard_interrupt(tool_reason="gateway restart")
    assert agent._interrupt_requested is True  # the next turn still sees the stop
    assert not is_thread_interrupted(tid)


def test_a_waiting_subagent_stopped_by_the_restart_leaves_another_chats_command_running(one_turn, monkeypatch):
    """The j3 case: the subagent's turn ended (it waits on its processes); a chat's foreground command then runs on a
    thread with the same ident. The restart handoff stops the subagent at once and the command runs on."""
    monkeypatch.setattr(handoff, "_child_state", lambda child: {"session_id": child.session_id})
    import tools.delegate_tool_subunits as subunits
    monkeypatch.setattr(subunits, "hand_off", lambda _agent: [])
    child = _bare_agent()
    old = one_turn(child)
    ready, done, seen = threading.Event(), threading.Event(), {}

    def command():
        set_interrupt(False)
        seen["tid"] = threading.get_ident()
        ready.set()
        done.wait(5)
        seen["interrupted"] = is_interrupted()
        set_interrupt(False)
    worker = threading.Thread(target=command)
    worker.start()
    assert ready.wait(5)
    state = {}
    handoff._handoff_fn({0: child})(time.monotonic() + 5, state)
    done.set()
    worker.join(5)
    assert child._interrupt_requested is True and child._delegate_restart_handoff is True and set(state) == {"0"}
    assert not is_thread_interrupted(old)
    assert seen["interrupted"] is False  # whichever ident it got (Linux hands it the ended thread's)


class _TurnChild:
    """A subagent inside a turn (a model call), with the cleanup hook its run calls once it returns."""

    def __init__(self, index):
        self._execution_thread_id = 1000 + index
        self._tool_worker_threads, self._tool_worker_threads_lock = set(), threading.Lock()
        self.session_id, self.stops, self.tool = f"child-{index}", [], None

    def get_activity_summary(self):
        return {"current_tool": self.tool}

    def hard_interrupt(self, message=None, *, tool_reason=None):
        self.stops.append(tool_reason)

    def reach_boundary(self):
        """What the child's own thread does: stop at the top of its next iteration, then its cleanup."""
        assert boundary.stop_here(self)
        self._execution_thread_id = None
        self._handoff_capture()


@pytest.fixture
def quiet_state(monkeypatch):
    monkeypatch.setattr(handoff, "_child_state", lambda child: {"session_id": child.session_id})
    import tools.delegate_tool_subunits as subunits
    monkeypatch.setattr(subunits, "hand_off", lambda _agent: [])


def test_a_subagent_in_a_model_call_finishes_it_and_stops_at_its_next_boundary(quiet_state, monkeypatch):
    yields = []
    monkeypatch.setattr(handoff, "_request_tool_yield", lambda child: yields.append(child.session_id))
    busy = _TurnChild(0)
    state = {}
    started = time.monotonic()
    worker = threading.Thread(target=handoff._handoff_fn({0: busy}),
                              args=(started, state), kwargs={"boundary_until": started + 10})
    worker.start()
    wait_until(lambda: boundary.requested(busy), what="the boundary was requested")
    time.sleep(0.3)
    assert busy.stops == [] and state == {}  # its model call is not cut
    assert boundary.stop_here(busy, tool_round=True) is False  # its tool round runs (no cut tool call to resume)
    busy.reach_boundary()
    worker.join(5)
    assert not worker.is_alive() and time.monotonic() - started < 5
    assert busy.stops == [handoff.RESTART_TOOL_REASON] and busy._delegate_restart_handoff is True
    assert state == {"0": {"session_id": "child-0"}} and yields == []


def test_a_subagent_that_never_reaches_its_boundary_is_stopped_as_before(quiet_state, monkeypatch):
    monkeypatch.setattr(handoff, "YIELD_SETTLE_SECONDS", 0.3)
    yields = []
    monkeypatch.setattr(handoff, "_request_tool_yield", lambda child: yields.append(child.session_id))
    stuck = _TurnChild(1)
    stuck.tool = "terminal"
    state = {}
    started = time.monotonic()
    handoff._handoff_fn({1: stuck})(started, state, boundary_until=started + 0.3)
    assert yields == ["child-1"] and stuck.stops == [handoff.RESTART_TOOL_REASON] and set(state) == {"1"}
    assert time.monotonic() - started >= 0.6
    stuck._handoff_capture()  # its run ends later: recorded once
    assert stuck.stops == [handoff.RESTART_TOOL_REASON]


def test_a_child_handed_off_at_its_boundary_reads_as_unfinished():
    from tools.delegate_tool_child_run import _build_result_entry, _SchemaOutcome
    child = _bare_agent()
    child._delegate_restart_handoff = True
    result = {"final_response": "", "messages": [], "completed": False, "interrupted": False, "handed_off": True,
              "api_calls": 2}
    entry = _build_result_entry(child, result, 0, 1.0, _SchemaOutcome(None, None, [], 0))
    assert entry["status"] == "interrupted" and entry["exit_reason"] == "handed_off"


# ── the ledger ─────────────────────────────────────────────────────────────────────────────────────────────────


@pytest.fixture
def ledger():
    ad._reset_for_tests()
    yield
    ad._reset_for_tests()


def _unit(finish, *, release_on_handoff=True, delegation_id="deleg_call"):
    """A one-child unit whose child runs until its handoff function is called (or until ``release`` is set), then
    ends with ``finish``."""
    started, release, calls = threading.Event(), threading.Event(), []

    def runner():
        started.set()
        release.wait(10)
        return {"results": [{"task_index": 0, "status": finish, "summary": "done" if finish == "completed" else None,
                             "api_calls": 1, "duration_seconds": 1}]}

    def handoff_fn(deadline, state, boundary_until=None):
        calls.append(boundary_until)
        state["0"] = {"session_id": "child-0b"}
        if release_on_handoff:
            release.set()
    spec = {"version": 1, "parent": {"session_id": "parent-sid"}, "task_count": 1, "live_deleg_id": delegation_id,
            "children": {"0": {"goal": "task 0", "subagent_id": "sa-0-0000", "session_id": "child-0",
                               "route": {"backend": "default", "route": {}}}}}
    handle = ad.dispatch_async_delegation_batch(
        goals=["task 0"], context=None, toolsets=None, role="leaf", model="m", session_key="agent:main:local:x",
        parent_session_id="parent-sid", runner=runner, delegation_id=delegation_id, handoff=spec,
        handoff_fn=handoff_fn)
    assert handle["status"] == "dispatched" and started.wait(5)
    return handle["delegation_id"], calls, release


def test_a_unit_whose_child_finished_during_the_carry_goes_to_the_next_gateway(ledger):
    delegation_id, calls, _release = _unit("completed")
    marked = threading.Event()
    assert ad.hand_off_for_restart(0.0, 5.0, boundary_seconds=3.0, marked=marked) == 1
    assert marked.is_set() and len(calls) == 1 and calls[0] is not None
    seen = {}

    def make_runner(unit):
        seen.update(unit)
        return (lambda: {"results": [unit["kept"][0]]}), None, None, None
    ad._reset_for_tests()
    assert ad.adopt_handed_off_delegations(make_runner) == 1
    assert seen["kept"][0]["status"] == "completed" and seen["handoff"]["resume"] == []
    # The adopted unit finalizes on its own thread: let it, so it never lands on another test's record.
    wait_until(lambda: (ad._records.get(delegation_id) or {}).get("status") not in ("running", "finalizing", None),
               what="the adopted unit finished")


def test_a_unit_already_handed_off_by_the_carry_is_not_stopped_again(ledger):
    _delegation_id, calls, release = _unit("interrupted", release_on_handoff=False, delegation_id="deleg_second")
    # The carry's handoff: its child is still on the way to its boundary when this returns.
    ad.hand_off_for_restart(0.0, 0.2, boundary_seconds=0.0)
    wait_until(lambda: calls, what="the carry's handoff function")  # it runs on its own thread
    assert ad.hand_off_for_restart(0.0, 0.2) == 0  # the stop after the carry
    assert len(calls) == 1
    release.set()
