"""gateway.restart_turn_handoff_per_turn: a graceful restart releases the profile to the next gateway at once and
each running turn moves over at its own step boundary, while the turns that did not reach theirs yet keep running
on the old gateway (the carrier) under its own claims.

The old owner (``owner``) and the next one share one state.db, as two gateways on one volume do."""
import asyncio
import json
import logging
import time
from types import SimpleNamespace

import pytest

from agent.phase_cpu import snapshot
from gateway import turn_boundary, turn_carry, turn_handoff
from gateway.config import GatewayConfig, Platform
from gateway.session import SessionSource
from gateway.session_authority import LiveSession
from persistence.core.errors import AuthorityRefusal
from tests.fixtures.legacy_seed import (admit_session_input, begin_runtime_epoch, begin_turn_carry,
                                        claim_session_input, create_session, get_session_admission,
                                        recover_session_inputs, settle_session_input, turn_carry_record)


@pytest.fixture(autouse=True)
def _clean(monkeypatch, tmp_path):
    monkeypatch.setenv("HERMES_HOME", str(tmp_path))
    monkeypatch.setattr(turn_handoff, "_handing_off", False)
    monkeypatch.setattr(turn_boundary, "_resuming", set())
    monkeypatch.setattr(turn_boundary, "_handed_off", set())
    monkeypatch.setattr(turn_carry, "_released", False)
    monkeypatch.setattr(turn_carry, "_api_target", None)
    monkeypatch.setattr(turn_carry, "_stop_cron", _noop)
    monkeypatch.setattr(turn_carry, "_hand_off_background", _noop)
    monkeypatch.setattr(turn_carry, "_disconnect_messaging", _noop)


async def _noop(*_args, **_kwargs):
    return None


def _config(**overrides):
    values = dict(restart_turn_handoff=True, restart_turn_handoff_boundary=True,
                  restart_turn_handoff_wait_seconds=540.0, restart_turn_handoff_per_turn=True,
                  restart_turn_carry_ceiling_seconds=30.0)
    values.update(overrides)
    return GatewayConfig(**values)


def _claimed_turn(owner, session_id):
    """A turn the old owner claimed and runs in this process (its agent at work)."""
    create_session(owner.persistence, session_id, "local")
    admit_session_input(owner.persistence, epoch=owner.epoch, principal_id="p", session_id=session_id,
                        request_id="r-" + session_id, payload={"text": "work on " + session_id})
    row = claim_session_input(owner.persistence, epoch=owner.epoch, session_id=session_id)
    live = LiveSession(SessionSource(platform=Platform.LOCAL, chat_id=session_id), "route-" + session_id)
    live.event_stream.execution = {"authority_epoch": owner.epoch, "execution_generation": row["generation"],
                                   "admission_id": row["admission_id"]}
    owner.sessions[session_id] = live
    agent = SimpleNamespace()
    owner.adopted[session_id] = (row["generation"], agent)
    owner.executing[session_id] = row["generation"]
    return row, live, agent


def _old_runner(owner, **config):
    runner = owner.runner
    runner.config = _config(**config)
    runner._restart_requested = True
    runner.session_authorities = None
    runner.session_runtime_descriptor = {"state": "ready"}
    runner._mark_api_runs_shutdown_requested = lambda: 0
    runner._active_api_run_count = lambda: 0
    return runner


def _reserve_profile(tmp_path):
    from gateway.runtime_ownership import process_ownership
    process_ownership.reserve([tmp_path])
    return process_ownership


class _NextAuthority:
    """The next gateway's authority, as far as the relay and the pick-up use it."""

    def __init__(self, db, profile_id="default"):
        self.persistence, self.profile_id = db, profile_id
        self.epoch = begin_runtime_epoch(db, instance_id="second")
        self.sessions, self.scheduled = {}, []

    def _schedule(self, ref):
        self.scheduled.append((ref.session_id, time.monotonic()))

    async def publish_pending(self, _ref):
        return None


async def _until(predicate, timeout=5.0):
    loop = asyncio.get_running_loop()
    end = loop.time() + timeout
    while not predicate():
        assert loop.time() < end, "timed out"
        await asyncio.sleep(0.01)


async def _hand_off_at_boundary(owner, row, live):
    """The turn's agent stopped at its boundary; the old owner's drain requeues it (turn_boundary.finish_handed_off)."""
    await turn_boundary._commit(owner, live, get_session_admission(owner.persistence, admission_id=row["admission_id"]),
                                {"prompts": []})


@pytest.mark.asyncio
async def test_early_boundary_turn_resumes_on_the_next_gateway_while_another_still_runs_on_the_old(owner, tmp_path, caplog):
    caplog.set_level(logging.INFO, logger="gateway.phase_cpu_report")
    before = snapshot()
    ownership = _reserve_profile(tmp_path)
    fast, fast_live, fast_agent = _claimed_turn(owner, "fast")
    slow, slow_live, slow_agent = _claimed_turn(owner, "slow")
    runner = _old_runner(owner)
    carry = asyncio.ensure_future(turn_carry.carry_restart(runner))

    # The profile is released while both turns still run: the next gateway can take over at once.
    await _until(turn_carry.released)
    assert not ownership.owns(tmp_path)
    assert fast_agent._handoff_boundary and slow_agent._handoff_boundary
    assert turn_carry.live_carry_epoch(owner.persistence) == owner.epoch

    nxt = _NextAuthority(owner.persistence)
    recover_session_inputs(owner.persistence, epoch=nxt.epoch, keep_epoch=turn_carry.live_carry_epoch(owner.persistence))
    for sid, live in (("fast", fast_live), ("slow", slow_live)):
        nxt.sessions[sid] = LiveSession(live.source, live.route)
    remote = turn_carry._Remote(SimpleNamespace(), nxt, turn_carry_record(owner.persistence), tmp_path)
    nxt._turn_carrier = remote
    watch = asyncio.ensure_future(turn_carry._watch(remote))

    # The fast turn reaches its boundary: the next gateway picks it up within a poll, the slow one keeps running.
    at_boundary = time.monotonic()
    await _hand_off_at_boundary(owner, fast, fast_live)
    await _until(lambda: any(sid == "fast" for sid, _ in nxt.scheduled))
    picked = next(t for sid, t in nxt.scheduled if sid == "fast") - at_boundary
    assert picked < 1.0
    assert not any(sid == "slow" for sid, _ in nxt.scheduled)
    resumed = claim_session_input(owner.persistence, epoch=nxt.epoch, session_id="fast")
    assert resumed["admission_id"] == fast["admission_id"] and resumed["resume"] == {"prompts": []}
    assert get_session_admission(owner.persistence, admission_id=slow["admission_id"])["status"] == "started"
    assert not carry.done()

    # The slow turn's model call was its last step: it completes and settles on the old gateway. Its viewers, now on
    # the next gateway, get its frames up to the reply, published right after the settlement.
    seen = []
    nxt.sessions["slow"].event_stream.observers.add(lambda frame: seen.append(frame["params"]["type"]))
    with slow_live.event_stream.lock:
        slow_live.event_stream.publish("slow", {"text": "almost"}, event_type="message.delta")
    await _until(lambda: "message.delta" in seen)
    assert nxt.sessions["slow"].event_stream.execution["admission_id"] == slow["admission_id"]
    settle_session_input(owner.persistence, epoch=owner.epoch, admission_id=slow["admission_id"],
                         generation=slow["generation"], outcome="completed")
    await asyncio.sleep(0.2)
    with slow_live.event_stream.lock:
        slow_live.event_stream.publish("slow", {"text": "almost done"}, event_type="message.complete")
    await _until(lambda: "message.complete" in seen)
    assert nxt.sessions["slow"].event_stream.execution == {}  # it shows as idle there
    await asyncio.wait_for(carry, 5.0)
    assert carry.result() is True
    import os
    os.close(runner._turn_carry.lock_fd)  # the carrier process exits
    await asyncio.wait_for(watch, 5.0)
    assert turn_carry_record(owner.persistence) is None
    after = snapshot()
    labels = ("gateway.restart_carry.frame_write", "gateway.restart_carry.read",
              "gateway.restart_carry.relay", "gateway.restart_carry.worker")
    for label in labels:
        assert after[label]["count"] > before.get(label, {}).get("count", 0)
        assert after[label]["cpu_ns"] > before.get(label, {}).get("cpu_ns", 0)
    messages = [record.getMessage() for record in caplog.records if record.name == "gateway.phase_cpu_report"]
    assert any(line.startswith("phase cpu (restart carry") and "gateway.restart_carry (" in line for line in messages)


@pytest.mark.asyncio
async def test_the_next_gateway_does_not_touch_a_session_the_carrier_runs(owner, tmp_path):
    import fcntl
    import os
    row, _live, _agent = _claimed_turn(owner, "busy")
    begin_turn_carry(owner.persistence, epoch=owner.epoch, record={"turns": {}})
    fd = os.open(turn_carry.lock_path(tmp_path), os.O_RDWR | os.O_CREAT, 0o600)
    fcntl.flock(fd, fcntl.LOCK_EX)
    try:
        carrying = turn_carry.live_carry_epoch(owner.persistence)
        assert carrying == owner.epoch
        new_epoch = begin_runtime_epoch(owner.persistence, instance_id="second")
        assert recover_session_inputs(owner.persistence, epoch=new_epoch, keep_epoch=carrying) == 0
        assert get_session_admission(owner.persistence, admission_id=row["admission_id"])["status"] == "started"
        # New input for that conversation queues behind the carried turn; nothing is claimed.
        admit_session_input(owner.persistence, epoch=new_epoch, principal_id="p", session_id="busy", request_id="r2",
                            payload={"text": "next"})
        assert claim_session_input(owner.persistence, epoch=new_epoch, session_id="busy") is None
        # The carrier settles its own claim under its old epoch; any other stale writer is still refused.
        settle_session_input(owner.persistence, epoch=owner.epoch, admission_id=row["admission_id"],
                             generation=row["generation"], outcome="completed")
        with pytest.raises(AuthorityRefusal):
            admit_session_input(owner.persistence, epoch=owner.epoch, principal_id="p", session_id="busy",
                                request_id="r3", payload={"text": "late"})
        assert claim_session_input(owner.persistence, epoch=new_epoch, session_id="busy")["request_id"] == "r2"
    finally:
        os.close(fd)
    # Once the carrier is gone its record no longer protects anything.
    assert turn_carry.live_carry_epoch(owner.persistence) is None


@pytest.mark.asyncio
async def test_prompts_and_stop_of_a_carried_turn_are_answerable_on_the_next_gateway(owner, tmp_path):
    ownership = _reserve_profile(tmp_path)
    row, live, agent = _claimed_turn(owner, "ask")
    answers = []
    agent.interrupts = 0

    def hard_interrupt(*_a, **_k):
        agent.interrupts += 1
    agent.hard_interrupt = hard_interrupt
    runner = _old_runner(owner)
    carry = asyncio.ensure_future(turn_carry.carry_restart(runner))
    await _until(turn_carry.released)
    assert not ownership.owns(tmp_path)

    nxt = _NextAuthority(owner.persistence)
    nxt.sessions["ask"] = LiveSession(live.source, live.route)
    remote = turn_carry._Remote(SimpleNamespace(), nxt, turn_carry_record(owner.persistence), tmp_path)
    nxt._turn_carrier = remote

    # On the carrier, a subagent of the turn asks a question (its turn's own prompts are handed over at once).
    with live.event_stream.lock:
        live.controls.remote_responders["q1"] = lambda kind, pid, value: answers.append((kind, pid, value))
        live.controls.background.add("q1")
        live.controls.pending["q1"] = (None, {"kind": "clarify", "prompt_id": "q1",
                                              "execution_generation": row["generation"], "question": "which?",
                                              "choices": ["a", "b"], "multi_select": False})
        live.event_stream.publish("ask", live.controls.pending["q1"][1], event_type="clarify.request")
        live.event_stream.publish("ask", {"text": "thinking"}, event_type="message.delta")

    # The next gateway relays both frames: the viewer sees the running turn and the open question there.
    nxt_live = nxt.sessions["ask"]
    async with asyncio.timeout(5):
        while "q1" not in nxt_live.controls.pending:
            await turn_carry._relay_frames(remote)
            await asyncio.sleep(0.01)
    snapshot = nxt_live.controls.snapshot("ask", row["generation"])
    assert [p["prompt_id"] for p in snapshot] == ["q1"]
    assert any(e for e in nxt_live.event_stream.turn_for(row["generation"]))
    assert nxt_live.event_stream.execution["authority_epoch"] == nxt.epoch

    assert nxt_live.controls.respond("ask", row["generation"], "q1", {"answer": "b"}, kind="clarify")["status"] == "resolved"
    await _until(lambda: answers == [("clarify", "q1", "b")])

    # A Stop on the next gateway reaches the carried turn.
    from gateway.session_contract import SessionRef
    assert turn_carry.forward_interrupt(nxt, SessionRef("default", "ask"), row["generation"]) is True
    await _until(lambda: agent.interrupts == 1)
    assert agent._handoff_boundary is False  # a stopped turn ends there; it is not handed over

    settle_session_input(owner.persistence, epoch=owner.epoch, admission_id=row["admission_id"],
                         generation=row["generation"], outcome="interrupted")
    await asyncio.wait_for(carry, 5.0)
    import os
    os.close(runner._turn_carry.lock_fd)


@pytest.mark.asyncio
async def test_an_api_request_sent_to_the_old_gateway_during_the_restart_is_served_by_the_next(owner, tmp_path,
                                                                                               monkeypatch):
    """The old pod's API port keeps accepting and relays to the next gateway's API server (another network
    namespace), which serves the request once it listens: no 503 and no refused connection meanwhile."""
    from aiohttp import ClientSession, web
    _reserve_profile(tmp_path)
    def answer(who):
        async def health(_request):
            return web.json_response({"who": who})
        return health
    old_app = web.Application()
    old_app.router.add_get("/health", answer("old"))
    old_runner = web.AppRunner(old_app)
    await old_runner.setup()
    site = web.TCPSite(old_runner, "127.0.0.1", 0)
    await site.start()
    old_port = site._server.sockets[0].getsockname()[1]
    new_app = web.Application()
    new_app.router.add_get("/health", answer("next"))
    new_runner = web.AppRunner(new_app)
    await new_runner.setup()
    new_site = web.TCPSite(new_runner, "127.0.0.1", 0)
    await new_site.start()
    new_port = new_site._server.sockets[0].getsockname()[1]
    await new_site.stop()  # the next gateway binds its API port only once it owns the profile

    adapter = SimpleNamespace(_site=site, _port=new_port)
    runner = _old_runner(owner)
    runner.adapters = {Platform.API_SERVER: adapter}
    import gateway.listener_relay as relay
    monkeypatch.setattr(relay, "successor_target", lambda _marker: ("127.0.0.1", 1))
    row, _live, _agent = _claimed_turn(owner, "api")
    carry = asyncio.ensure_future(turn_carry.carry_restart(runner))
    await _until(turn_carry.released)
    assert adapter._site is None

    async def ask():
        async with ClientSession() as http:
            async with http.get(f"http://127.0.0.1:{old_port}/health") as response:
                return response.status, await response.json()
    pending = asyncio.ensure_future(ask())
    await asyncio.sleep(0.3)  # the next gateway is still starting: the request waits, it is not refused
    assert not pending.done()
    new_site = web.TCPSite(new_runner, "127.0.0.1", new_port)
    await new_site.start()
    assert await asyncio.wait_for(pending, 5.0) == (200, {"who": "next"})

    settle_session_input(owner.persistence, epoch=owner.epoch, admission_id=row["admission_id"],
                         generation=row["generation"], outcome="completed")
    await asyncio.wait_for(carry, 10.0)
    import os
    os.close(runner._turn_carry.lock_fd)
    await old_runner.cleanup()
    await new_runner.cleanup()


@pytest.mark.asyncio
async def test_an_api_request_on_a_kept_alive_connection_to_the_carrier_runs_on_the_next_gateway(monkeypatch):
    """A client that keeps its connection to the old gateway's API server open sends its next request there: the
    carrier forwards it to the next gateway (waiting for it to listen) instead of answering 503 draining."""
    from aiohttp import ClientSession, web

    async def old_handler(_request):
        return web.json_response({"error": "Gateway is draining existing work; retry shortly."}, status=503)

    async def new_handler(request):
        return web.json_response({"who": "next", "body": await request.json()})
    old_app = web.Application(middlewares=[turn_carry.api_forward_middleware()])
    old_app.router.add_post("/v1/chat/completions", old_handler)
    old_runner = web.AppRunner(old_app)
    await old_runner.setup()
    old_site = web.TCPSite(old_runner, "127.0.0.1", 0)
    await old_site.start()
    old_port = old_site._server.sockets[0].getsockname()[1]
    new_app = web.Application()
    new_app.router.add_post("/v1/chat/completions", new_handler)
    new_runner = web.AppRunner(new_app)
    await new_runner.setup()
    probe = web.TCPSite(new_runner, "127.0.0.1", 0)
    await probe.start()
    new_port = probe._server.sockets[0].getsockname()[1]
    await probe.stop()
    try:
        async with ClientSession() as http:
            url = f"http://127.0.0.1:{old_port}/v1/chat/completions"
            async with http.post(url, json={"n": 1}) as response:
                assert response.status == 503  # before the restart released the profile: this gateway answers
            monkeypatch.setattr(turn_carry, "_released", True)
            monkeypatch.setattr(turn_carry, "_api_target", ("127.0.0.1", new_port))
            pending = asyncio.ensure_future(http.post(url, json={"n": 2}))  # the same kept-alive connection
            await asyncio.sleep(0.3)
            assert not pending.done()  # waits for the next gateway's API server instead of failing
            site = web.TCPSite(new_runner, "127.0.0.1", new_port)
            await site.start()
            response = await asyncio.wait_for(pending, 5.0)
            assert response.status == 200 and await response.json() == {"who": "next", "body": {"n": 2}}
            response.release()
    finally:
        await old_runner.cleanup()
        await new_runner.cleanup()


@pytest.mark.asyncio
async def test_a_model_call_past_the_wait_cap_finishes_and_is_handed_over(owner, tmp_path):
    """restart_turn_handoff_wait_seconds no longer stops a turn: its step finishes and the turn is handed over."""
    _reserve_profile(tmp_path)
    row, live, agent = _claimed_turn(owner, "long")
    runner = _old_runner(owner, restart_turn_handoff_wait_seconds=0.1)
    carry = asyncio.ensure_future(turn_carry.carry_restart(runner))
    await _until(turn_carry.released)
    await asyncio.sleep(0.6)  # the model call streams on, well past the cap
    assert agent._handoff_boundary is True and not carry.done()
    await _hand_off_at_boundary(owner, row, live)
    await asyncio.wait_for(carry, 5.0)
    assert agent._handoff_boundary is True
    assert get_session_admission(owner.persistence, admission_id=row["admission_id"])["status"] == "queued"
    import os
    os.close(runner._turn_carry.lock_fd)


@pytest.mark.asyncio
async def test_only_the_ceiling_stops_a_carried_turn(owner, tmp_path):
    _reserve_profile(tmp_path)
    _row, _live, agent = _claimed_turn(owner, "stuck")
    runner = _old_runner(owner, restart_turn_carry_ceiling_seconds=0.3)
    assert await asyncio.wait_for(turn_carry.carry_restart(runner), 5.0) is True
    assert agent._handoff_boundary is False  # stopped the restart_turn_handoff way by the stop that follows
    import os
    os.close(runner._turn_carry.lock_fd)


def test_config_off_keeps_the_single_handover(owner, tmp_path):
    cfg = GatewayConfig.from_dict({"restart_turn_handoff": True, "restart_turn_handoff_boundary": True})
    assert cfg.restart_turn_handoff_per_turn is False and cfg.restart_turn_carry_ceiling_seconds == 1080.0
    on = GatewayConfig.from_dict({"restart_turn_handoff": True, "restart_turn_handoff_boundary": True,
                                  "restart_turn_handoff_per_turn": True,
                                  "restart_turn_carry_ceiling_seconds": 900})
    assert on.restart_turn_handoff_per_turn is True and on.restart_turn_carry_ceiling_seconds == 900.0
    assert json.loads(json.dumps(on.to_dict()))["restart_turn_handoff_per_turn"] is True
    runner = SimpleNamespace(config=cfg)
    assert turn_carry.configured(runner) is False and turn_carry.start_watch(runner) is False
    # Without a carrier the next owner fences the previous owner's started claims as before.
    row, _live, _agent = _claimed_turn(owner, "lost")
    new_epoch = begin_runtime_epoch(owner.persistence, instance_id="second")
    assert turn_carry.live_carry_epoch(owner.persistence) is None
    assert recover_session_inputs(owner.persistence, epoch=new_epoch) == 1
    assert get_session_admission(owner.persistence, admission_id=row["admission_id"])["status"] == "unknown"
    with pytest.raises(AuthorityRefusal):
        settle_session_input(owner.persistence, epoch=owner.epoch, admission_id=row["admission_id"],
                             generation=row["generation"], outcome="completed")


def test_the_keys_load_from_config_yaml(tmp_path):
    from gateway.config import load_gateway_config
    (tmp_path / "config.yaml").write_text(
        "gateway:\n  restart_turn_handoff: true\n  restart_turn_handoff_boundary: true\n"
        "  restart_turn_handoff_per_turn: true\n  restart_turn_carry_ceiling_seconds: 600\n", encoding="utf-8")
    cfg = load_gateway_config()
    assert cfg.restart_turn_handoff_per_turn is True and cfg.restart_turn_carry_ceiling_seconds == 600.0
    assert turn_carry.configured(SimpleNamespace(config=cfg)) is True
