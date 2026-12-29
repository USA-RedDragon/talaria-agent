"""A background subagent waiting on its own helper across a per-turn restart (gateway.restart_turn_handoff_per_turn
with delegation.restart_handoff): the real child loops of both, a scripted model.

The subagent ended its turn to wait for its helper (0128); the restart carries the helper to its step boundary (0152)
while the subagent's stop waits for it. A helper whose model call ends its run then (a final answer) finished
normally: its result woke the subagent on the old gateway, which started a model call the stop then cut, and the
helper's result was taken there, so the next gateway's subagent never read it. Now a subagent being handed off is not
woken: the helper's result rides the handoff as a finished child and wakes the resumed subagent on the next gateway,
once, in one model call. Also covered: the helper finishing just before the restart (the subagent's wake call runs
to its end on the old gateway, which stops it at its next boundary) and just after the subagent's stop point (the
helper is handed over unfinished and resumed there).
"""
import asyncio
import json
import os
import threading
import time
from types import SimpleNamespace

import pytest

from agent import turn_boundary_handoff as boundary
from gateway import turn_boundary, turn_carry, turn_handoff
from gateway.run_shutdown import GatewayShutdownMixin
from tests.agent.test_turn_boundary_handoff import _agent as _bare_agent
from tests.agent.test_turn_boundary_handoff import _response
from tests.gateway.test_restart_carry_subagent_command import _idle, _restart
from tests.gateway.test_restart_turn_carry import _old_runner, _reserve_profile
from tests.tools import test_delegate_child_wait as child_wait
from tests.tools.test_delegate_child_wait import PARENT, _Parent, _call, _completions
from tests.fixtures.storage_read import conversation
from tests.fixtures.storage_seed import seed_session

seams = child_wait.seams
SID = "sa-0-c0de"
CHILD = "child-carry"

from tests.waiting import async_wait_until, wait_until
from tools import async_delegation as ad
from tools import delegate_tool_handoff as handoff
from tools.delegate_tool_registry import _active_subagents, _active_subagents_lock
from tests.fixtures.legacy_seed import append_message, create_session, end_session


@pytest.fixture(autouse=True)
def _adopt_without_settle(monkeypatch):
    """These tests are about what is adopted and in what order; the settle window has its own test
    (test_carry_adoption_settle.py)."""
    from gateway import turn_carry
    monkeypatch.setattr(turn_carry, "ADOPT_SETTLE_S", 0.0)



pytestmark = pytest.mark.platforms("linux")


def _finished_child(db, record=None):
    """The subagent's stored session (the next gateway rebuilds it from there)."""
    seed_session(db, PARENT, "telegram")
    seed_session(db, CHILD, "subagent", parent_session_id=PARENT,
                 model_config={"_delegate_from": PARENT, "_subagent_id": SID})

HELPER = "helper-0"
HELPER_SID = "sa-1-help"
RESULT = "zd-h1 the helper's finding"


@pytest.fixture(autouse=True)
def _clean(monkeypatch, tmp_path):
    monkeypatch.setenv("HERMES_HOME", str(tmp_path))
    monkeypatch.setattr(turn_handoff, "_handing_off", False)
    monkeypatch.setattr(turn_boundary, "_resuming", set())
    monkeypatch.setattr(turn_boundary, "_handed_off", set())
    monkeypatch.setattr(turn_carry, "_released", False)
    monkeypatch.setattr(turn_carry, "_api_target", None)
    monkeypatch.setattr(turn_carry, "_carrying", False)
    monkeypatch.setattr("agent.title_generator.maybe_auto_title", lambda *a, **k: None)

    async def noop(*_a, **_k):
        return None
    for name in ("_stop_cron", "_disconnect_messaging"):
        monkeypatch.setattr(turn_carry, name, noop)
    monkeypatch.setattr(GatewayShutdownMixin, "_stop_hand_off_processes", staticmethod(noop))
    import tools.delegate_tool_config as config
    monkeypatch.setattr(config, "_get_restart_handoff", lambda: True)
    monkeypatch.setattr("tools.delegate_tool._get_max_spawn_depth", lambda *_: 3)
    from tools.delegate_tool_routes import TaskRoute
    creds = {"model": "qwen", "provider": None, "base_url": "http://ollama.example.com/v1", "api_key": None,
             "api_mode": None}
    monkeypatch.setattr("tools.delegate_tool._routes_for",
                        lambda task_list, *_a: ([TaskRoute(creds=dict(creds), routing_cfg={})] * len(task_list), None))
    ad._reset_for_tests()
    yield
    ad._reset_for_tests()
    with _active_subagents_lock:
        _active_subagents.clear()


def _tool_call(name, args, call_id):
    return SimpleNamespace(id=call_id, type="function",
                           function=SimpleNamespace(name=name, arguments=json.dumps(args)))


def _real(db, session_id, subagent_id, depth, parent, model_calls):
    """A real agent: its own loop, its stored session, a scripted model. Its own store handle on the profile: an
    agent closes its handle when it ends, and the test still reads the store after that."""
    from persistence_assembly import open_persistence
    agent = _bare_agent(open_persistence(db.scope), session_id)
    agent.base_url = "http://ollama.example.com/v1"  # where the seams resolve the parent's endpoint again
    agent._client_kwargs = {"api_key": "local", "base_url": agent.base_url}
    for name, value in (("_delegate_restart_handoff", False), ("_delegate_live_writer", None),
                        ("_live_transcript_path", None), ("_delegate_output_schema", None), ("_delegate_images", []),
                        ("_subagent_id", subagent_id), ("model", "qwen"), ("_delegate_depth", depth),
                        ("_parent_session_id", parent)):
        setattr(agent, name, value)
    script = list(model_calls)
    agent.calls = []

    def create(**kwargs):
        agent.calls.append(kwargs)
        return script.pop(0)(**kwargs)
    agent.client.chat.completions.create.side_effect = create
    agent.valid_tool_names = {"delegate_task"}
    return agent


def _helper(db, model_calls):
    create_session(db, session_id=HELPER, source="subagent", parent_session_id=CHILD,
                      model_config={"_delegate_from": CHILD, "_subagent_id": HELPER_SID})
    helper = _real(db, HELPER, HELPER_SID, 2, CHILD, model_calls)
    helper.valid_tool_names = set()
    return helper


def _sent_texts(calls):
    """Each model call's newest user message."""
    out = []
    for call in calls:
        users = [m for m in call["messages"] if m.get("role") == "user"]
        out.append(str(users[-1].get("content")) if users else "")
    return out


class _Scene:
    """The subagent (resumed with a new message) starts its helper in the background, ends its turn and waits."""

    def __init__(self, db, seams, *, helper_calls, subagent_wake_calls):
        self.db = db
        self.helper_gate = threading.Event()
        self.subagent = _real(db, CHILD, SID, 1, PARENT, [
            lambda **_k: _response("", [_tool_call("delegate_task", {"goal": "find the bug", "background": True},
                                                   "call_d1")]),
            lambda **_k: _response("Waiting for my helper."),
            *subagent_wake_calls,
        ])
        self.helper = _helper(db, helper_calls)
        seams(self.subagent, self.helper)
        handle = _call(_Parent(), "find and fix the bug")
        self.run_id = handle["delegation_id"]

    def waiting(self):
        with _active_subagents_lock:
            return any(r.get("agent") is self.subagent and r.get("status") == "waiting"
                       for r in _active_subagents.values())


def _record_with_cwd(tmp_path):
    return None


async def _restart_and_close(runner):
    try:
        await asyncio.wait_for(_restart(runner), 30.0)
    finally:
        if getattr(runner, "_turn_carry", None) is not None and runner._turn_carry.lock_fd is not None:
            os.close(runner._turn_carry.lock_fd)


def _next_gateway(db, seams, model_calls):
    """The next gateway adopts the handed-off subagent: a fresh agent rebuilt from its stored session."""
    ad._reset_for_tests()
    with _active_subagents_lock:
        _active_subagents.clear()
    resumed = _real(db, CHILD, SID, 1, PARENT, model_calls)
    seams(resumed)
    assert ad.adopt_handed_off_delegations(handoff._resume_unit) == 1
    return resumed


def _helper_results_read(calls):
    return sum(text.count(RESULT) for text in _sent_texts(calls))


@pytest.mark.live_system_guard_bypass
@pytest.mark.asyncio
@pytest.mark.parametrize("slow_stop", [False, True], ids=["stop", "slow-stop"])
async def test_a_helper_that_finishes_during_the_carry_wakes_the_subagent_once_on_the_next_gateway(
        owner, tmp_path, seams, monkeypatch, slow_stop):
    db = owner.persistence
    if slow_stop:  # the subagent's stop takes a while after its helper ended: room for a wake to win the race
        state_of = handoff._child_state

        def slow(child):
            if getattr(child, "session_id", None) == CHILD:
                time.sleep(1.5)
            return state_of(child)
        monkeypatch.setattr(handoff, "_child_state", slow)
    _finished_child(db, record=_record_with_cwd(tmp_path))
    gate = threading.Event()

    from agent.chat_completion_helpers import _StreamingCall
    published = threading.Event()
    call = _StreamingCall._call

    def held_after_response(request):
        call(request)
        if request.agent.session_id == HELPER and request.result["response"] is not None:
            published.set()
            assert gate.wait(20)

    monkeypatch.setattr(_StreamingCall, "_call", held_after_response)

    def helper_call(**_kwargs):
        return _response(RESULT)

    old_wake = []

    def subagent_woken_here(**kwargs):
        old_wake.append(kwargs)
        time.sleep(0.5)  # a model call in flight when the stop comes
        return _response("Fixed it with the helper's finding.")

    scene = _Scene(db, seams, helper_calls=[helper_call], subagent_wake_calls=[subagent_woken_here])
    await asyncio.to_thread(wait_until, lambda: scene.waiting() and published.is_set(), timeout=20,
                            what="the helper published its final response before the carry")

    _reserve_profile(tmp_path)
    runner = _idle(_old_runner(owner, restart_turn_carry_ceiling_seconds=1080.0))
    restart = asyncio.create_task(_restart_and_close(runner))
    await asyncio.to_thread(wait_until, lambda: boundary.requested(scene.helper), timeout=20,
                            what="the helper was asked to stop at its boundary")
    gate.set()  # the helper's model call ends its run with a final answer, inside the carry
    await restart

    # Here: the helper ran once and the subagent made no model call the stop cut.
    assert len(scene.helper.calls) == 1
    assert old_wake == []
    assert len(scene.subagent.calls) == 2
    assert _completions(scene.run_id) == []
    rows = conversation(scene.db, CHILD)
    assert not any(RESULT in str(r.get("content")) for r in rows)  # not read here

    # The next gateway: the helper's result wakes the subagent once, in one model call; the helper is not run again.
    resumed_calls = []

    def resumed_model(**kwargs):
        resumed_calls.append(kwargs)
        return _response("Fixed it with the helper's finding.")
    _next_gateway(db, seams, [resumed_model])
    event = (await asyncio.to_thread(wait_until, lambda: _completions(scene.run_id), timeout=30,
                                     what="the resumed subagent's result"))[0]
    assert event["results"][0]["status"] == "completed"
    assert len(resumed_calls) == 1
    assert _helper_results_read(resumed_calls) == 1
    assert len(scene.helper.calls) == 1
    assert len(seams.built) == 3  # the subagent, its helper, the resumed subagent: no helper rebuilt to run again


@pytest.mark.live_system_guard_bypass
@pytest.mark.asyncio
async def test_a_helper_that_finished_just_before_the_restart_lets_the_woken_call_end_here(owner, tmp_path, seams):
    db = owner.persistence
    _finished_child(db, record=_record_with_cwd(tmp_path))
    in_call, release = threading.Event(), threading.Event()
    old_wake = []

    def subagent_woken_here(**kwargs):
        old_wake.append(kwargs)
        in_call.set()
        assert release.wait(20)
        return _response("Fixed it with the helper's finding.")

    scene = _Scene(db, seams, helper_calls=[lambda **_k: _response(RESULT)],
                   subagent_wake_calls=[subagent_woken_here])
    await asyncio.to_thread(in_call.wait, 20)
    assert in_call.is_set()

    _reserve_profile(tmp_path)
    runner = _idle(_old_runner(owner, restart_turn_carry_ceiling_seconds=1080.0))
    restart = asyncio.create_task(_restart_and_close(runner))
    await asyncio.to_thread(wait_until, lambda: boundary.requested(scene.subagent), timeout=20,
                            what="the subagent was asked to stop at its boundary")
    release.set()
    await restart

    # The woken call ran to its end here, once, with the helper's result; its answer ended the subagent's run, and
    # that finished result rides the handoff: the next gateway delivers it without a model call or a helper run.
    assert len(old_wake) == 1 and _helper_results_read(old_wake) == 1
    assert len(scene.helper.calls) == 1
    assert _completions(scene.run_id) == []
    resumed_calls = []
    _next_gateway(db, seams, [lambda **kw: resumed_calls.append(kw)])
    event = (await asyncio.to_thread(wait_until, lambda: _completions(scene.run_id), timeout=30,
                                     what="the subagent's result"))[0]
    assert event["results"][0]["status"] == "completed"
    assert "Fixed it with the helper's finding." in str(event["results"][0].get("summary"))
    assert resumed_calls == [] and len(old_wake) == 1


@pytest.mark.live_system_guard_bypass
@pytest.mark.asyncio
async def test_a_helper_still_running_at_the_subagents_stop_point_is_resumed_and_read_once(owner, tmp_path, seams):
    db = owner.persistence
    _finished_child(db, record=_record_with_cwd(tmp_path))
    gate = threading.Event()

    def helper_call(**_kwargs):
        gate.wait(20)  # still in its model call when the boundary window of the carry ends
        return _response("stale answer")

    scene = _Scene(db, seams, helper_calls=[helper_call], subagent_wake_calls=[])
    await asyncio.to_thread(wait_until, lambda: scene.waiting() and scene.helper.calls, timeout=20,
                            what="the subagent waits while its helper is in a model call")

    _reserve_profile(tmp_path)
    # 62 s ceiling: the subagents get 2 s for their boundaries (turn_carry.SUBAGENT_STOP_RESERVE_S is 60).
    runner = _idle(_old_runner(owner, restart_turn_carry_ceiling_seconds=62.0))
    try:
        await _restart_and_close(runner)
    finally:
        gate.set()  # the helper's call ends only after the subagent's stop point
    await asyncio.sleep(1.0)
    assert len(scene.subagent.calls) == 2
    assert _completions(scene.run_id) == []

    # The next gateway resumes the subagent, waiting, and its helper; the helper's result wakes it once.
    resumed_calls = []

    def resumed_model(**kwargs):
        resumed_calls.append(kwargs)
        return _response("Fixed it with the helper's finding.")
    resumed_helper_calls = []

    def resumed_helper(**kwargs):
        resumed_helper_calls.append(kwargs)
        return _response(RESULT)
    ad._reset_for_tests()
    with _active_subagents_lock:
        _active_subagents.clear()
    resumed = _real(db, CHILD, SID, 1, PARENT, [resumed_model])
    helper_again = _real(db, HELPER, HELPER_SID, 2, CHILD, [resumed_helper])
    helper_again.valid_tool_names = set()
    seams(resumed, helper_again)
    assert ad.adopt_handed_off_delegations(handoff._resume_unit) == 1
    event = (await asyncio.to_thread(wait_until, lambda: _completions(scene.run_id), timeout=30,
                                     what="the resumed subagent's result"))[0]
    assert event["results"][0]["status"] == "completed"
    assert len(resumed_helper_calls) == 1  # v0.23.5 stores the failed-turn notice, not the late answer: it still runs
    assert len(resumed_calls) == 1 and _helper_results_read(resumed_calls) == 1


# --- the hand-over after the carry (0156) -------------------------------------------------------------------------
# Live (p107): a helper that finished during the carry, and the restart still carried for the whole ceiling: the old
# gateway sent no process handoff, so the next gateway resumed every handed-off subagent of the instance ~18 minutes
# late. The subagent carry waited until every unit settled, and a unit that does not settle (its runner stuck after
# its children stopped, or a stop waiting on a helper that left its turn without recording its boundary) held every
# other unit and the process handoff until the end of the boundary window.

OTHER, OTHER_SID = "child-9", "sa-9-other"
_STEP = "for i in 1 2 3; do sleep 1; done; echo zd-step"


def _other_subagent(db, tmp_path, commands):
    """An unrelated background subagent of the same chat, running foreground commands one after the other."""
    seed_session(db, OTHER, "subagent", parent_session_id=PARENT,
                 model_config={"_delegate_from": PARENT, "_subagent_id": OTHER_SID})
    script = [lambda n=n, **_k: _response("", [_tool_call("terminal", {"command": f"sleep 1; echo other{n}"},
                                                          f"call_o{n}")]) for n in range(commands)]
    other = _real(db, OTHER, OTHER_SID, 1, PARENT, [*script, lambda **_k: _response("Built it.")])
    other.valid_tool_names = {"terminal"}
    return other


@pytest.fixture
def real_steps(monkeypatch, tmp_path):
    """The terminal tool for real (local backend); each command's end is recorded."""
    import model_tools
    from tools.terminal_tool import terminal_tool
    original, ends = model_tools.handle_function_call, []

    def call(name, args, *a, **k):
        if name != "terminal":
            return original(name, args, *a, **k)
        try:
            return terminal_tool(args["command"], task_id=k.get("task_id") or "zd", timeout=60)
        finally:
            ends.append(time.monotonic())
    monkeypatch.setattr("model_tools.handle_function_call", call)
    monkeypatch.setenv("TERMINAL_CWD", str(tmp_path))
    return ends


def _watching_next_gateway(monkeypatch, owner, tmp_path):
    """The next gateway's real watch of the carrier; when it reattaches the processes and adopts the subagents."""
    from tests.fixtures.legacy_seed import turn_carry_record
    from tests.gateway.test_restart_turn_carry import _NextAuthority
    log = []

    async def reattach(_runner):
        log.append(("reattach", time.monotonic()))
    monkeypatch.setattr(turn_carry, "_reattach_processes", reattach)
    monkeypatch.setattr(handoff, "resume_handed_off_delegations",
                        lambda only=None: log.append(("adopt", time.monotonic())) or 1)
    nxt = _NextAuthority(owner.persistence)
    remote = turn_carry._Remote(owner.runner, nxt, turn_carry_record(owner.persistence), tmp_path)
    nxt._turn_carrier = remote
    return log, asyncio.ensure_future(turn_carry._watch(remote))


def _frames(monkeypatch):
    sent = []
    write = turn_carry._write_frame

    def recording(carry, params):
        if params.get("type") == turn_carry.PROCESSES_HANDED:
            sent.append(time.monotonic())
        return write(carry, params)
    monkeypatch.setattr(turn_carry, "_write_frame", recording)
    return sent


def _rows():
    import sqlite3
    from hermes_constants import get_hermes_home
    with sqlite3.connect(get_hermes_home() / "state.db") as conn:
        return {r[0]: (r[1], json.loads(r[2] or "{}")) for r in
                conn.execute("SELECT delegation_id, state, task_json FROM async_delegations")}


@pytest.mark.live_system_guard_bypass
@pytest.mark.asyncio
@pytest.mark.parametrize("order", ["fallback-first", "finalize-first", "no-fallback"])
async def test_writer_timeout_carries_a_waiting_subagent(owner, tmp_path, seams, monkeypatch, order):
    from errno import ENXIO
    from shlex import quote

    from persistence import StoreContention
    from persistence.sqlite import _holder
    from tests.fixtures.storage_seed import seed_messages

    fifo = tmp_path / "job"
    os.mkfifo(fifo)
    child = child_wait._waiting_child(f"timeout 40 cat {quote(str(fifo))}")
    child._execution_thread_id = None
    seams(child)
    seed_session(owner.persistence, "child-0", "subagent")
    seed_messages(owner.persistence, "child-0", {"role": "user", "content": "run"},
                  {"role": "assistant", "content": "waiting"})
    run_id = _call(_Parent(), "run")["delegation_id"]

    def waiting():
        with _active_subagents_lock:
            return any(r.get("status") == "waiting" for r in _active_subagents.values())

    await asyncio.to_thread(wait_until, waiting, what="waiting for the job")
    failed, release, handed = threading.Event(), threading.Event(), threading.Event()
    local = threading.local()
    mutex = _holder.writer_mutex_until
    persist = ad._persist_handoff
    unsettled = ad._hand_off_unsettled

    def timeout(lock, deadline, *, db, site):
        if getattr(local, "fail", False) and "record_delegation_handoff" in site[1].co_qualname:
            raise _holder.WriterMutexTimeout("database is locked (in-process state.db writer mutex exceeded write patience)")
        return mutex(lock, deadline, db=db, site=site)

    def record(*args, **kwargs):
        if getattr(local, "fallback", False):
            if order == "finalize-first":
                release.set()
                wait_until(lambda: not ad.active_count(), what="the finalizer returned")
                assert run_id not in ad.handed_off_units()
            written = persist(*args, **kwargs)
            if written:
                handed.set()
            release.set()
            return written
        local.fail = order != "no-fallback" or not failed.is_set()
        try:
            return persist(*args, **kwargs)
        except StoreContention:
            failed.set()
            if order != "no-fallback":
                assert release.wait(10)
            raise
        finally:
            local.fail = False

    def fallback(ids):
        assert failed.wait(10)
        local.fallback = True
        unsettled(ids)

    monkeypatch.setattr(_holder, "writer_mutex_until", timeout)
    monkeypatch.setattr(ad, "_persist_handoff", record)
    monkeypatch.setattr(ad, "_hand_off_unsettled", fallback)
    if order != "no-fallback":
        monkeypatch.setattr(ad, "UNIT_SETTLE_SECONDS", 0.0)

    def open_writer():
        try:
            fd = os.open(fifo, os.O_WRONLY | os.O_NONBLOCK)
        except OSError as exc:
            if exc.errno != ENXIO:
                raise
            return None
        return os.fdopen(fd, "wb")

    with await async_wait_until(open_writer, what="the job opening its FIFO reader") as writer:
        _reserve_profile(tmp_path)
        runner = _idle(_old_runner(owner, restart_turn_carry_ceiling_seconds=120.0))
        await _restart_and_close(runner)
        await asyncio.to_thread(wait_until, lambda: not ad.active_count(), what="the carrier settled")
        assert failed.is_set()
        assert _rows()[run_id][0] == "handed_off"
        assert run_id in ad.handed_off_units()
        assert handed.is_set() == (order != "no-fallback")
        assert _completions(run_id) == []
        ad._reset_for_tests()
        with _active_subagents_lock:
            _active_subagents.clear()
        resumed = child_wait._fake_child()
        seams(resumed)
        assert ad.adopt_handed_off_delegations(handoff._resume_unit) == 1
        await asyncio.to_thread(wait_until, waiting, what="the adopted child waiting on the same job")
        assert _rows()[run_id][0] == "running"
        assert not resumed.conversations
        writer.write(b"carried-job-done\n")
    events = await asyncio.to_thread(wait_until, lambda: _completions(run_id), what="the successor result")
    assert [event["status"] for event in events] == ["completed"]
    assert _rows()[run_id][0] == "completed"
    assert len(resumed.conversations) == 1 and "carried-job-done" in resumed.conversations[0]["user_message"]


@pytest.mark.live_system_guard_bypass
@pytest.mark.asyncio
@pytest.mark.parametrize("stuck", [None, "teardown", "lost-boundary"])
async def test_the_carry_hands_every_subagent_and_the_processes_over_right_after_the_last_step(
        owner, tmp_path, seams, monkeypatch, real_steps, stuck):
    """The k13 shape: a subagent waiting on its helper, the helper in a foreground command, an unrelated subagent in
    its own commands. The old gateway hands the processes and every subagent over a few seconds after the last
    carried step ends and the next gateway adopts them within a second, whatever one unit does after its step:
    ``teardown``, the unrelated unit's runner hangs after its subagent stopped; ``lost-boundary``, the helper leaves
    its turn without recording its boundary."""
    from tools import delegate_tool_subunits as subunits
    db = owner.persistence
    _finished_child(db, record=_record_with_cwd(tmp_path))
    sent = _frames(monkeypatch)
    hang = threading.Event()
    if stuck == "lost-boundary":
        carry_helpers = subunits.carry_to_boundaries

        def losing(agent):
            events = carry_helpers(agent)
            for unit in subunits.units_of(agent):
                for child in unit.children:
                    child._handoff_capture = None  # its run ends without its cleanup recording the boundary
            return events
        monkeypatch.setattr(subunits, "carry_to_boundaries", losing)

    scene = _Scene(db, seams, helper_calls=[
        lambda **_k: _response("", [_tool_call("terminal", {"command": _STEP}, "call_h1")]),
        lambda **_k: _response(RESULT)], subagent_wake_calls=[])
    scene.helper.valid_tool_names = {"terminal"}
    await asyncio.to_thread(wait_until, lambda: len(seams.built) >= 2, timeout=20, what="subagent and helper built")
    other = _other_subagent(db, tmp_path, commands=6)
    if stuck == "teardown":
        other.release_clients = lambda: hang.wait(60)  # e.g. a client close that does not return
    seams(other)
    _call(_Parent(), "build it")
    await asyncio.to_thread(wait_until, lambda: scene.waiting() and real_steps == [] and other.calls,
                            timeout=20, what="the helper and the other subagent in their first commands")

    _reserve_profile(tmp_path)
    # 120 s ceiling: the subagents' boundary window is 60 s (turn_carry.SUBAGENT_STOP_RESERVE_S is 60).
    runner = _idle(_old_runner(owner, restart_turn_carry_ceiling_seconds=120.0))
    restart = asyncio.create_task(_restart_and_close(runner))
    try:
        await asyncio.to_thread(wait_until, turn_carry.released, timeout=20, what="the profile released")
        log, watch = _watching_next_gateway(monkeypatch, owner, tmp_path)
        await asyncio.to_thread(wait_until, lambda: sent, timeout=40, what="the process handoff")
        last_step = max(real_steps)
        bound = 3.0 + (ad.UNIT_SETTLE_SECONDS if stuck == "teardown" else 0.0) + (
            subunits._RESULT_SETTLE_SECONDS if stuck == "lost-boundary" else 0.0)
        assert sent[0] - last_step <= bound, (sent[0] - last_step, bound)
        await asyncio.to_thread(wait_until, lambda: any(k == "adopt" for k, _ in log), timeout=5,
                                what="the next gateway adopting the subagents")
        adopted = next(t for k, t in log if k == "adopt")
        assert [k for k, _ in log][:2] == ["reattach", "adopt"]
        assert adopted - sent[0] <= 1.0
        # Every unit is recorded as handed off by then, with the state its subagent had at its boundary.
        rows = _rows()
        assert len(rows) == 2 and all(state == "handed_off" for state, _ in rows.values())
        for _state, task in rows.values():
            assert task["handoff"]["resume"] == [0]
            assert task["handoff"]["children"]["0"].get("session_id") in (CHILD, OTHER)
        orchestrator = next(task for _s, task in rows.values() if task["handoff"]["children"]["0"]["session_id"] == CHILD)
        assert orchestrator["handoff"]["children"]["0"]["units"][0]["task_indexes"] == [0]  # the helper rides along
    finally:
        hang.set()
        await asyncio.wait_for(restart, 60)
    await asyncio.wait_for(watch, 5.0)
    assert len(scene.helper.calls) == 1  # its command ran once, here
    assert _completions(scene.run_id) == []  # nothing delivered here; the next gateway resumes them
    if stuck == "teardown":
        # The stuck runner settles later; the unit stays handed off and nothing is delivered from this gateway.
        await asyncio.to_thread(wait_until, lambda: not ad.active_count(), timeout=20, what="the stuck unit settled")
        assert all(state == "handed_off" for state, _ in _rows().values())
        assert _completions() == []
