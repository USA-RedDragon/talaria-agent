"""gateway.restart_turn_handoff_per_turn with a prompt nobody answers through several restarts: a turn parked on
its own clarify or approval is handed over at once at every restart, also when the prompt is one an earlier
restart handed over and the resumed call re-raised (adopted, ``tools.prompt_handoff``). The carrier never holds
it to ``restart_turn_carry_ceiling_seconds``; the prompt keeps its id on every gateway and is answered once.

Each gateway is a ``SessionAuthority`` over the one shared state.db; the process state a gateway loses when it
exits (prompt waiters, handoff lists, the carry lock) is dropped between them.
"""
import asyncio
import os
import threading
import time
from functools import partial
from types import SimpleNamespace

import pytest

from gateway import turn_boundary, turn_carry, turn_handoff
from gateway.config import GatewayConfig, Platform
from gateway.run_turn_runner import TurnRunner
from gateway.session import SessionSource, SessionStore
from gateway.session_authority import LiveSession, SessionAuthority
from tools import clarify_gateway, prompt_handoff
from tools.interrupt import set_interrupt
from tests.fixtures.legacy_seed import (admit_session_input, begin_runtime_epoch, claim_session_input, create_session,
                                        get_session_admission, owner_store, resume_record)

SID, ROUTE = "ask", "route-ask"
QUESTION, CHOICES = "Pick a color", ["blue", "green"]
CEILING = 20.0


async def _noop(*_args, **_kwargs):
    return None


def _process_state(monkeypatch):
    """What one gateway process holds in memory, fresh."""
    monkeypatch.setattr(turn_handoff, "_handing_off", False)
    monkeypatch.setattr(turn_boundary, "_resuming", set())
    monkeypatch.setattr(turn_boundary, "_handed_off", set())
    monkeypatch.setattr(turn_carry, "_released", False)
    monkeypatch.setattr(turn_carry, "_carrying", False)
    monkeypatch.setattr(turn_carry, "_api_target", None)
    prompt_handoff.clear()
    clarify_gateway.clear_session(ROUTE)
    from tools import approval as A
    with A._lock:
        A._gateway_queues.pop(ROUTE, None)
        A._gateway_notify_cbs.pop(ROUTE, None)


@pytest.fixture
def home(monkeypatch, tmp_path):
    monkeypatch.setenv("HERMES_HOME", str(tmp_path))
    monkeypatch.setattr(turn_carry, "_stop_cron", _noop)
    monkeypatch.setattr(turn_carry, "_hand_off_background", _noop)
    monkeypatch.setattr(turn_carry, "_disconnect_messaging", _noop)
    _process_state(monkeypatch)
    db = owner_store(tmp_path)
    create_session(db, SID, source="local")
    yield SimpleNamespace(path=tmp_path, db=db)
    prompt_handoff.clear()
    clarify_gateway.clear_session(ROUTE)
    db.close()


class _Agent:
    """The turn's agent: its prompt wait runs on its own thread and ends on the interrupt a withdraw sends."""

    def __init__(self):
        self.thread_id = None
        self.interrupts = 0

    def interrupt(self, **_kwargs):
        self.interrupts += 1
        set_interrupt(True, self.thread_id)


class _Gateway:
    def __init__(self, home, name):
        from gateway.runtime_ownership import process_ownership
        process_ownership.reserve([home.path])
        self.home = home
        store = SessionStore(config=GatewayConfig(), sessions_dir=home.path / ("sessions-" + name))
        store._db = home.db
        self.runner = SimpleNamespace(_draining=False, session_store=store)
        self.authority = SessionAuthority(self.runner, profile_id="default", instance_id=name, persistence=home.db,
                                          epoch=begin_runtime_epoch(home.db, instance_id=name))
        self.runner.session_authority = self.authority
        self.runner.config = GatewayConfig(
            restart_turn_handoff=True, restart_turn_handoff_boundary=True, restart_turn_handoff_wait_seconds=60.0,
            restart_turn_handoff_per_turn=True, restart_turn_carry_ceiling_seconds=CEILING)
        self.runner._restart_requested = True
        self.runner.session_authorities = None
        self.runner.session_runtime_descriptor = {"state": "ready"}
        self.runner._mark_api_runs_shutdown_requested = lambda: 0
        self.runner._active_api_run_count = lambda: 0
        self.live = LiveSession(SessionSource(platform=Platform.LOCAL, chat_id=SID), ROUTE)
        self.authority.sessions[SID] = self.live
        self.frames = []
        original = self.live.event_stream.publish

        def publish(sid, payload, event_type="message.complete", **kwargs):
            self.frames.append((event_type, dict(payload) if isinstance(payload, dict) else payload))
            return original(sid, payload, event_type=event_type, **kwargs)
        self.live.event_stream.publish = publish
        self.agent = _Agent()
        self.row = None

    def run(self, row):
        """The claimed turn runs here, in this process."""
        self.row = row
        self.live.event_stream.execution = {"authority_epoch": self.authority.epoch,
                                            "execution_generation": row["generation"],
                                            "admission_id": row["admission_id"]}
        self.authority.adopted[SID] = (row["generation"], self.agent)
        self.authority.executing[SID] = row["generation"]

    def start(self, wait):
        """The agent thread, blocked in the prompt's wait; its result lands in ``self.result``."""
        self.result = []

        def body():
            self.agent.thread_id = threading.get_ident()
            try:
                self.result.append(wait())
            finally:
                set_interrupt(False, self.agent.thread_id)
        self.thread = threading.Thread(target=body, daemon=True)
        self.thread.start()

    def prompts(self):
        return [p["prompt_id"] for p in self.live.controls.snapshot(SID, self.row["generation"])]

    def bound(self, prompt_id):
        """The listed card is the running execution's own prompt (not a subagent's, not an older turn's)."""
        _route, prompt = self.live.controls.pending[prompt_id]
        return prompt["execution_generation"] == self.row["generation"] and prompt_id not in self.live.controls.background

    def requests(self, kind):
        return [p["prompt_id"] for event_type, p in self.frames if event_type == kind + ".request"]


async def _until(predicate, timeout=5.0):
    end = time.monotonic() + timeout
    while not predicate():
        assert time.monotonic() < end, "timed out"
        await asyncio.sleep(0.01)
    await asyncio.sleep(0.05)  # the call that took it is in its wait


def _taken(kind):
    """The resumed call took the handed-over prompt and waits on it."""
    if kind == "clarify":
        return lambda: not prompt_handoff._clarify.get(ROUTE)
    return lambda: not prompt_handoff.has_approvals(ROUTE)


async def _restart(gw):
    """The per-turn restart of *gw*: its carry must hand the parked turn over at once, not at the ceiling."""
    started = time.monotonic()
    assert await asyncio.wait_for(turn_carry.carry_restart(gw.runner), CEILING + 10) is True
    elapsed = time.monotonic() - started
    os.close(gw.runner._turn_carry.lock_fd)
    assert elapsed < 5.0, f"the carrier held the parked turn for {elapsed:.1f}s"
    gw.thread.join(5.0)
    assert not gw.thread.is_alive()
    assert gw.agent.interrupts == 1 and turn_boundary._turns(gw.runner) == []  # nothing left for the 0048 stop
    row = get_session_admission(gw.home.db, admission_id=gw.row["admission_id"])
    assert row["status"] == "queued"  # back in its FIFO place, nothing settled
    record = resume_record(gw.home.db, admission_id=gw.row["admission_id"])
    assert not any(t in ("message.complete", "message.start") for t, _ in gw.frames)  # no notice, no new turn
    return record


def _next_gateway(home, name, monkeypatch, bind):
    """The gateway that takes over: the handed-over prompt waits under its id before any claim, then the claim
    resumes the turn, whose stored call adopts the prompt (no new card)."""
    _process_state(monkeypatch)  # the previous process exited
    gw = _Gateway(home, name)
    assert turn_boundary.restore_prompts(gw.runner) == 1
    turn_boundary.show_prompts(gw.runner)
    row = claim_session_input(home.db, epoch=gw.authority.epoch, session_id=SID)
    assert row["resume"]["prompts"]
    turn_boundary.claimed(gw.authority, SID, row)
    gw.run(row)
    turn = SimpleNamespace(_ctx=SimpleNamespace(_status_adapter=object(), session_key=ROUTE),
                           _approval_owner=(gw.authority, SID, row["generation"]))
    if bind:  # what TurnRunner._run_conversation_with_approval registers for the turn
        prompt_handoff.on_adopt(ROUTE, partial(TurnRunner._bind_handed_prompt, turn))
    return gw, turn


@pytest.mark.asyncio
@pytest.mark.parametrize("bind", [True, False], ids=["bound", "adopted-only"])
async def test_reraised_clarify_is_handed_over_at_once_at_every_restart(home, monkeypatch, bind):
    # Gateway 1: the turn asks; nobody answers.
    gw = _Gateway(home, "g1")
    admit_session_input(home.db, epoch=gw.authority.epoch, principal_id="p", session_id=SID, request_id="r1",
                        payload={"text": "do the thing"})
    gw.run(claim_session_input(home.db, epoch=gw.authority.epoch, session_id=SID))
    entry = clarify_gateway.register("cq-1", ROUTE, QUESTION, CHOICES)
    gw.live.controls.register_clarify(SID, gw.row["generation"], entry, timeout_s=1800)
    gw.start(lambda: clarify_gateway.wait_for_response("cq-1", timeout=600))
    record = await _restart(gw)
    assert [p["prompt_id"] for p in record["prompts"]] == ["cq-1"]

    # Two more restarts with the question still open, each on the gateway that re-raised it.
    for name in ("g2", "g3"):
        gw, turn = _next_gateway(home, name, monkeypatch, bind)
        gw.start(lambda t=turn: TurnRunner._ask_clarify_question(t, QUESTION, CHOICES, False))
        await _until(_taken("clarify"))
        assert gw.prompts() == ["cq-1"] and gw.requests("clarify") == ["cq-1"]  # listed once, same id
        assert gw.bound("cq-1") is bind
        record = await _restart(gw)
        assert [p["prompt_id"] for p in record["prompts"]] == ["cq-1"]
        assert gw.requests("clarify") == ["cq-1"]  # no second card, no new prompt id

    # The final gateway: the user answers the same card, once.
    gw, turn = _next_gateway(home, "g4", monkeypatch, bind)
    gw.start(lambda: TurnRunner._ask_clarify_question(turn, QUESTION, CHOICES, False))
    await _until(_taken("clarify"))
    assert gw.prompts() == ["cq-1"]
    controls = gw.live.controls
    assert controls.respond(SID, gw.row["generation"], "cq-1", {"answer": "green"}, kind="clarify")["status"] == "resolved"
    gw.thread.join(5.0)
    assert gw.result == [("green", True)]
    assert controls.respond(SID, gw.row["generation"], "cq-1", {"answer": "blue"}, kind="clarify")["status"] == "already_resolved"
    assert gw.prompts() == [] and gw.requests("clarify") == ["cq-1"]


@pytest.fixture
def gateway_approvals(monkeypatch):
    from tools import approval as A
    from tools import approval_context, approval_detection
    monkeypatch.setenv("HERMES_GATEWAY_SESSION", "1")
    for name in ("HERMES_INTERACTIVE", "HERMES_CRON_SESSION", "HERMES_EXEC_ASK", "HERMES_YOLO_MODE"):
        monkeypatch.delenv(name, raising=False)
    monkeypatch.setattr(approval_context, "_get_approval_mode", lambda: "manual")
    monkeypatch.setattr(A, "_YOLO_MODE_FROZEN", False)
    danger = lambda command: (True, "reraise-test-danger", f"risk:{command}")
    monkeypatch.setattr(A, "detect_dangerous_command", danger)
    monkeypatch.setattr(approval_detection, "detect_dangerous_command", danger)
    with A._lock:
        A._permanent_approved.discard("reraise-test-danger")
        A._session_approved.pop(ROUTE, None)
    yield A
    with A._lock:
        A._gateway_queues.pop(ROUTE, None)
        A._gateway_notify_cbs.pop(ROUTE, None)
        A._session_approved.pop(ROUTE, None)


def _guard(A):
    """The terminal tool's guard on the agent thread of the turn."""
    from tools import approval_context
    token = approval_context.set_current_session_key(ROUTE)
    try:
        return A.check_all_command_guards("rm -rf build", "local")
    finally:
        approval_context.reset_current_session_key(token)


@pytest.mark.asyncio
@pytest.mark.parametrize("bind", [True, False], ids=["bound", "adopted-only"])
async def test_reraised_approval_is_handed_over_at_once_at_every_restart(home, monkeypatch, gateway_approvals, bind):
    A = gateway_approvals
    gw = _Gateway(home, "g1")
    admit_session_input(home.db, epoch=gw.authority.epoch, principal_id="p", session_id=SID, request_id="r1",
                        payload={"text": "clean up"})
    gw.run(claim_session_input(home.db, epoch=gw.authority.epoch, session_id=SID))

    def first_card(data, gw=gw):  # the turn's own card (TurnRunner._approval_notify_sync)
        gw.authority.register_approval(SID, gw.row["generation"], ROUTE, data, timeout_s=1800)
    with A._lock:
        A._gateway_notify_cbs[ROUTE] = first_card
    gw.start(lambda: _guard(A))
    await _until(lambda: gw.prompts())
    request_id = gw.prompts()[0]
    record = await _restart(gw)
    assert [p["prompt_id"] for p in record["prompts"]] == [request_id]

    for name in ("g2", "g3"):
        gw, _turn = _next_gateway(home, name, monkeypatch, bind)
        with A._lock:
            A._gateway_notify_cbs[ROUTE] = lambda data: pytest.fail("a second card was raised")
        gw.start(lambda: _guard(A))
        await _until(_taken("approval"))
        assert gw.prompts() == [request_id] and gw.requests("approval") == [request_id]
        assert gw.bound(request_id) is bind
        record = await _restart(gw)
        assert [p["prompt_id"] for p in record["prompts"]] == [request_id]
        assert gw.requests("approval") == [request_id]

    gw, _turn = _next_gateway(home, "g4", monkeypatch, bind)
    with A._lock:
        A._gateway_notify_cbs[ROUTE] = lambda data: pytest.fail("a second card was raised")
    gw.start(lambda: _guard(A))
    await _until(_taken("approval"))
    controls = gw.live.controls
    assert controls.respond(SID, gw.row["generation"], request_id, {"choice": "once"})["status"] == "resolved"
    gw.thread.join(5.0)
    assert gw.result and gw.result[0]["approved"] is True
    assert controls.respond(SID, gw.row["generation"], request_id, {"choice": "once"})["status"] == "already_resolved"
    assert gw.prompts() == [] and gw.requests("approval") == [request_id]


async def _relay(gw, carry_record):
    """The next gateway's watch of the carrier (``turn_carry._watch``): it relays the frames the carrier mirrored,
    which name the prompts the carrier still listed when it released the profile, the handed-over one too."""
    remote = turn_carry._Remote(gw.runner, gw.authority, carry_record, gw.home.path)
    gw.authority._turn_carrier = remote
    await turn_carry._relay_frames(remote)
    return remote


@pytest.mark.asyncio
@pytest.mark.parametrize("order", ["relay-after-claim", "relay-before-claim"])
async def test_reraised_approval_stays_answerable_when_the_carrier_relays_it(home, monkeypatch, gateway_approvals,
                                                                             order):
    """The carrier hands the parked turn over at once, then mirrors its open prompts (the handed-over card among
    them) to the next gateway's relay. The next gateway resumes the turn and its call re-raises the card under the
    same id; the relay of the carrier's copy must not take the card over (answers forwarded to a carrier that no
    longer runs the turn) nor drop it (``_clear_remote``): it stays listed where ``approval.pending``,
    ``session.resume`` and ``approval.respond`` look, and the user's answer reaches the waiting call."""
    from tests.fixtures.legacy_seed import turn_carry_record
    A = gateway_approvals
    gw = _Gateway(home, "g1")
    admit_session_input(home.db, epoch=gw.authority.epoch, principal_id="p", session_id=SID, request_id="r1",
                        payload={"text": "clean up"})
    gw.run(claim_session_input(home.db, epoch=gw.authority.epoch, session_id=SID))

    def first_card(data, gw=gw):
        gw.authority.register_approval(SID, gw.row["generation"], ROUTE, data, timeout_s=1800)
    with A._lock:
        A._gateway_notify_cbs[ROUTE] = first_card
    gw.start(lambda: _guard(A))
    await _until(lambda: gw.prompts())
    request_id = gw.prompts()[0]
    await _restart(gw)
    carry_record = turn_carry_record(home.db)
    assert carry_record and carry_record["turns"]  # the parked turn is among the carried ones

    _process_state(monkeypatch)
    nxt = _Gateway(home, "g2")
    monkeypatch.setattr(nxt.authority, "_schedule", lambda ref: None)
    assert turn_boundary.restore_prompts(nxt.runner) == 1
    turn_boundary.show_prompts(nxt.runner)
    remote = await _relay(nxt, carry_record) if order == "relay-before-claim" else None
    row = claim_session_input(home.db, epoch=nxt.authority.epoch, session_id=SID)
    turn_boundary.claimed(nxt.authority, SID, row)
    nxt.run(row)
    turn = SimpleNamespace(_ctx=SimpleNamespace(_status_adapter=object(), session_key=ROUTE),
                           _approval_owner=(nxt.authority, SID, row["generation"]))
    prompt_handoff.on_adopt(ROUTE, partial(TurnRunner._bind_handed_prompt, turn))
    with A._lock:
        A._gateway_notify_cbs[ROUTE] = lambda data: pytest.fail("a second card was raised")
    nxt.start(lambda: _guard(A))
    await _until(_taken("approval"))
    if remote is None:
        remote = await _relay(nxt, carry_record)
    await turn_carry._pick_up(remote)

    controls = nxt.live.controls
    assert request_id not in controls.remote_responders  # answered here, not forwarded to the carrier
    assert nxt.prompts() == [request_id]  # session.resume's prompts
    assert [p["request_id"] for p in A.list_gateway_approvals(ROUTE)] == [request_id]
    from gateway.session_ancillary import approvals
    connection = SimpleNamespace(authority=nxt.authority)
    monkeypatch.setattr("gateway.session_ancillary.authorize", lambda *a, **k: None)
    from gateway.session_contract import SessionRef
    listed = await approvals(connection, SessionRef("default", SID), {"session_id": SID})
    assert [a["request_id"] for a in listed["approvals"]] == [request_id]  # approval.pending
    assert controls.respond(SID, nxt.row["generation"], request_id, {"choice": "once"})["status"] == "resolved"
    nxt.thread.join(5.0)
    assert nxt.result and nxt.result[0]["approved"] is True
    assert nxt.prompts() == []
