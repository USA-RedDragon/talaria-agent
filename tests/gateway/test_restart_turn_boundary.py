"""gateway.restart_turn_handoff_boundary, gateway side: a restart hands a running turn to the next gateway at
a step boundary. The admission goes back to its FIFO place with a resume record (no settlement, reply, notice
or failed-turn row); the next owner's claim resumes it without synthetic text; a parked clarify or approval
keeps its prompt id, stays answerable on both owners, is applied once and is not reviewed twice."""
import asyncio
import threading
import time
from types import SimpleNamespace

import pytest

from gateway import turn_boundary, turn_handoff
from gateway.config import GatewayConfig
from gateway.session_events import SessionEvents
from gateway.session_pending_controls import PendingControls
from tests.fixtures.legacy_seed import (
    admit_session_input, begin_runtime_epoch, claim_session_input, create_session, get_session_admission,
    hand_off_session_input, owner_store, recover_session_inputs, resume_record, resume_records,
)
from tools import clarify_gateway, prompt_handoff


@pytest.fixture(autouse=True)
def _clean(monkeypatch):
    monkeypatch.setattr(turn_handoff, "_handing_off", False)
    monkeypatch.setattr(turn_boundary, "_resuming", set())
    monkeypatch.setattr(turn_boundary, "_handed_off", set())
    prompt_handoff.clear()
    yield
    prompt_handoff.clear()
    clarify_gateway.clear_session("route-1")


def _store(tmp_path):
    db = owner_store(tmp_path)
    create_session(db, "s1", "telegram", model="m")
    return db


def _started(db, epoch):
    row = admit_session_input(db, epoch=epoch, principal_id="p", session_id="s1", request_id="r1",
                              payload={"text": "do the thing"})
    claimed = claim_session_input(db, epoch=epoch, session_id="s1")
    assert claimed["admission_id"] == row["admission_id"] and "resume" not in claimed
    return claimed


def _authority(db, epoch, generation, admission_id, agent):
    events = SessionEvents()
    events.execution = {"authority_epoch": epoch, "execution_generation": generation, "admission_id": admission_id}
    live = SimpleNamespace(event_stream=events, controls=PendingControls(events), route="route-1")
    return SimpleNamespace(persistence=db, epoch=epoch, sessions={"s1": live}, adopted={"s1": (generation, agent)},
                           executing={"s1": generation}, pending_results={}, pending_deliveries={},
                           steer_transfers={})


def _runner(authority, wait=0.0):
    cfg = GatewayConfig(restart_turn_handoff=True, restart_turn_handoff_boundary=True,
                        restart_turn_handoff_wait_seconds=wait)
    return SimpleNamespace(config=cfg, _restart_requested=True, session_authority=authority, session_authorities=None)


def test_off_by_default_and_needs_restart_turn_handoff():
    assert GatewayConfig().restart_turn_handoff_boundary is False
    cfg = GatewayConfig.from_dict({"gateway": {"restart_turn_handoff": True, "restart_turn_handoff_boundary": True}})
    assert cfg.restart_turn_handoff_boundary is True
    assert turn_boundary.enabled(SimpleNamespace(config=cfg, _restart_requested=True)) is True
    alone = GatewayConfig.from_dict({"gateway": {"restart_turn_handoff_boundary": True}})
    assert turn_boundary.enabled(SimpleNamespace(config=alone, _restart_requested=True)) is False
    assert turn_boundary.enabled(SimpleNamespace(config=GatewayConfig(restart_turn_handoff=True),
                                                 _restart_requested=True)) is False


def test_handed_off_admission_is_requeued_and_resumed_by_exactly_one_claim(tmp_path):
    db = _store(tmp_path)
    old = begin_runtime_epoch(db, instance_id="old")
    claimed = _started(db, old)
    hand_off_session_input(db, epoch=old, admission_id=claimed["admission_id"], generation=claimed["generation"],
                           record={"prompts": []})
    row = get_session_admission(db, admission_id=claimed["admission_id"])
    assert row["status"] == "queued" and row["outcome"] is None
    assert resume_records(db) == {claimed["admission_id"]: {"prompts": []}}

    new = begin_runtime_epoch(db, instance_id="new")
    assert recover_session_inputs(db, epoch=new) == 0  # never fenced unknown: it is queued, not started
    resumed = claim_session_input(db, epoch=new, session_id="s1")
    assert resumed["admission_id"] == claimed["admission_id"] and resumed["resume"] == {"prompts": []}
    assert resume_record(db, admission_id=claimed["admission_id"]) is None and resume_records(db) == {}


def test_a_stale_owner_cannot_hand_off(tmp_path):
    from persistence.core.errors import AuthorityRefusal as AuthorityRefusal
    db = _store(tmp_path)
    old = begin_runtime_epoch(db, instance_id="old")
    claimed = _started(db, old)
    begin_runtime_epoch(db, instance_id="new")
    with pytest.raises(AuthorityRefusal):
        hand_off_session_input(db, epoch=old, admission_id=claimed["admission_id"],
                               generation=claimed["generation"], record={})


@pytest.mark.asyncio
async def test_turn_at_a_boundary_is_requeued_with_nothing_settled_or_published(tmp_path):
    db = _store(tmp_path)
    epoch = begin_runtime_epoch(db, instance_id="old")
    claimed = _started(db, epoch)
    agent = SimpleNamespace()
    authority = _authority(db, epoch, claimed["generation"], claimed["admission_id"], agent)
    live = authority.sessions["s1"]
    published = []
    live.event_stream.publish = lambda *a, **k: published.append((a, k))

    async def turn_reaches_its_boundary():
        while not getattr(agent, "_handoff_boundary", False):
            await asyncio.sleep(0.01)
        authority.pending_results[claimed["admission_id"]] = {"result": {"handed_off": True, "final_response": ""}}
        assert turn_boundary.handed_off_result(authority, claimed["admission_id"])
        await turn_boundary.finish_handed_off(authority, SimpleNamespace(session_id="s1"), live, claimed)

    task = asyncio.create_task(turn_reaches_its_boundary())
    started = time.monotonic()
    assert await turn_boundary.hand_off_at_boundaries(_runner(authority), 30.0) == 1
    await task
    assert time.monotonic() - started < 5.0  # did not wait for the cap
    row = get_session_admission(db, admission_id=claimed["admission_id"])
    assert row["status"] == "queued"
    assert published == []  # no message.complete, notice or failure
    assert authority.pending_results == {} and "s1" not in authority.adopted
    # The 0048 export skips it: no continuation turn with synthetic text on the next gateway.
    authority.sessions["s1"].event_stream.execution = {"execution_generation": 9, "admission_id": claimed["admission_id"]}
    assert turn_handoff.export_turns(_runner(authority), tmp_path) == 0
    # It is not shown as a new pending input while it waits for its resume.
    assert turn_boundary.is_resuming(claimed["admission_id"])


@pytest.mark.asyncio
async def test_turn_that_misses_the_cap_falls_back_to_the_stop(tmp_path):
    db = _store(tmp_path)
    epoch = begin_runtime_epoch(db, instance_id="old")
    claimed = _started(db, epoch)
    agent = SimpleNamespace()
    authority = _authority(db, epoch, claimed["generation"], claimed["admission_id"], agent)
    started = time.monotonic()
    assert await turn_boundary.hand_off_at_boundaries(_runner(authority), 0.3) == 0
    assert 0.25 <= time.monotonic() - started < 3.0
    assert agent._handoff_boundary is False  # a boundary reached now does not end it a second way
    assert get_session_admission(db, admission_id=claimed["admission_id"])["status"] == "started"
    # The 0048 path continues it.
    assert turn_handoff.export_turns(_runner(authority), tmp_path) == 1


def _parked_clarify(authority, generation):
    live = authority.sessions["s1"]
    entry = clarify_gateway.register("cq-1", "route-1", "Pick a color", ["blue", "green"])
    live.controls.register_clarify("s1", generation, entry, timeout_s=1800)
    return entry


class _Parked:
    """An agent parked on its prompt: its wait ends when the handoff withdraws it."""
    def __init__(self):
        self.interrupted = threading.Event()

    def interrupt(self, **kwargs):
        self.interrupted.set()


@pytest.mark.asyncio
async def test_parked_clarify_keeps_its_id_and_is_answered_once_on_the_next_owner(tmp_path):
    db = _store(tmp_path)
    old = begin_runtime_epoch(db, instance_id="old")
    claimed = _started(db, old)
    agent = _Parked()
    authority = _authority(db, old, claimed["generation"], claimed["admission_id"], agent)
    _parked_clarify(authority, claimed["generation"])
    started = time.monotonic()
    assert await turn_boundary.hand_off_at_boundaries(_runner(authority), 30.0) == 1
    assert time.monotonic() - started < 5.0  # a parked turn is at a boundary: no wait
    assert agent.interrupted.is_set() and agent._handoff_withdrawn is True
    # Still listed and answerable on the old owner until it exits (no prompt.lost while both run).
    live = authority.sessions["s1"]
    assert [p["prompt_id"] for p in live.controls.snapshot("s1", None)] == ["cq-1"]
    record = resume_record(db, admission_id=claimed["admission_id"])
    assert record["prompts"][0]["prompt_id"] == "cq-1" and record["prompts"][0]["question"] == "Pick a color"
    clarify_gateway.clear_session("route-1")  # the old process is gone

    # The next owner: the prompt waits under its old id before any claim and is listed for viewers.
    new = begin_runtime_epoch(db, instance_id="new")
    new_auth = _authority(db, new, None, None, None)
    new_auth.sessions["s1"].event_stream.execution = {}
    runner = _runner(new_auth)
    assert turn_boundary.restore_prompts(runner) == 1
    turn_boundary.show_prompts(runner)
    controls = new_auth.sessions["s1"].controls
    assert [p["prompt_id"] for p in controls.snapshot("s1", None)] == ["cq-1"]
    # The user answers the same card on the new owner (no running turn yet: no generation to match).
    assert controls.respond("s1", 123, "cq-1", {"answer": "green"}, kind="clarify")["status"] == "resolved"
    assert controls.respond("s1", 123, "cq-1", {"answer": "blue"}, kind="clarify")["status"] == "already_resolved"
    # The resumed clarify call adopts it: same id, the answer read at once, no new card.
    handed = prompt_handoff.take_clarify("route-1", "Pick a color", ["blue", "green"])
    assert handed is not None and handed.clarify_id == "cq-1"
    from gateway.run_turn_runner_clarify_delivery import wait_handed_over
    assert wait_handed_over(handed.clarify_id, clarify_gateway) == ("green", True)
    assert prompt_handoff.take_clarify("route-1", "Pick a color", ["blue", "green"]) is None


@pytest.mark.asyncio
async def test_answer_given_to_the_old_owner_after_the_handoff_applies_once_on_the_next(tmp_path):
    db = _store(tmp_path)
    old = begin_runtime_epoch(db, instance_id="old")
    claimed = _started(db, old)
    authority = _authority(db, old, claimed["generation"], claimed["admission_id"], _Parked())
    _parked_clarify(authority, claimed["generation"])
    await turn_boundary.hand_off_at_boundaries(_runner(authority), 30.0)
    controls = authority.sessions["s1"].controls
    assert controls.respond("s1", claimed["generation"], "cq-1", {"answer": "blue"}, kind="clarify")["status"] == "resolved"
    assert controls.snapshot("s1", None) == ()
    clarify_gateway.clear_session("route-1")

    new_auth = _authority(db, begin_runtime_epoch(db, instance_id="new"), None, None, None)
    runner = _runner(new_auth)
    turn_boundary.restore_prompts(runner)
    turn_boundary.show_prompts(runner)
    assert new_auth.sessions["s1"].controls.snapshot("s1", None) == ()  # answered: no card again
    handed = prompt_handoff.take_clarify("route-1", "Pick a color", ["blue", "green"])
    from gateway.run_turn_runner_clarify_delivery import wait_handed_over
    assert handed.clarify_id == "cq-1" and wait_handed_over("cq-1", clarify_gateway) == ("blue", True)


@pytest.fixture
def smart_gateway(monkeypatch):
    from tools import approval as A
    from tools import approval_context, approval_detection, approval_smart
    monkeypatch.setenv("HERMES_GATEWAY_SESSION", "1")
    for name in ("HERMES_INTERACTIVE", "HERMES_CRON_SESSION", "HERMES_EXEC_ASK"):
        monkeypatch.delenv(name, raising=False)
    monkeypatch.setattr(approval_context, "_get_approval_mode", lambda: "smart")
    monkeypatch.setattr(A, "_YOLO_MODE_FROZEN", False)
    reviews = []
    monkeypatch.setattr(approval_smart, "_smart_approve", lambda c, d: reviews.append(c) or "escalate")
    danger = lambda command: (True, "handoff-test-danger", f"risk:{command}")  # noqa: E731
    monkeypatch.setattr(A, "detect_dangerous_command", danger)
    monkeypatch.setattr(approval_detection, "detect_dangerous_command", danger)
    key = "route-1"
    token = approval_context.set_current_session_key(key)
    with A._lock:
        A._permanent_approved.discard("handoff-test-danger")
        A._session_approved.pop(key, None)
        A._gateway_queues.pop(key, None)
    try:
        yield A, key, reviews
    finally:
        approval_context.reset_current_session_key(token)
        with A._lock:
            A._gateway_queues.pop(key, None)
            A._gateway_notify_cbs.pop(key, None)
            A._session_approved.pop(key, None)


def test_parked_approval_keeps_its_id_and_is_not_reviewed_twice(smart_gateway):
    A, key, reviews = smart_gateway
    cards = []

    def old_owner(data):
        # The old gateway shows the card; the handoff takes the queued entry as its record and withdraws the wait.
        cards.append(dict(data))
        with A._lock:
            entry = A._gateway_queues[key][-1]
        record = {"kind": "approval", "prompt_id": data["request_id"], "session_key": key,
                  "data": dict(entry.data), "authority": dict(entry.authority)}
        cards.append(record)
        entry.result = "deny"
        entry.event.set()

    with A._lock:
        A._gateway_notify_cbs[key] = old_owner
    A.check_all_command_guards("rm -rf build", "local")
    assert len(reviews) == 1
    record = cards[1]

    # The next owner: the same card waits under its old id, and the user answers it there.
    with A._lock:
        A._gateway_queues.pop(key, None)
        A._gateway_notify_cbs[key] = lambda data: pytest.fail("a second card was raised")
    assert turn_boundary._register_waiter(record) == 1
    events = SessionEvents()
    controls = PendingControls(events)
    controls.register("s1", key, 5, record["data"], background=True)
    assert controls.respond("s1", 99, record["prompt_id"], {"choice": "once"})["status"] == "resolved"
    assert controls.respond("s1", 99, record["prompt_id"], {"choice": "once"})["status"] == "already_resolved"
    result = A.check_all_command_guards("rm -rf build", "local")
    assert result["approved"] is True
    assert len(reviews) == 1  # no second smart review
    assert prompt_handoff.take_approval(key, record["data"]) is None  # adopted once

def test_resume_claim_starts_without_text_or_notice_and_lists_its_prompts():
    from gateway.session_authority import SessionAuthority
    events = SessionEvents()
    frames = []
    original = events.publish
    events.publish = lambda sid, payload, event_type="message.complete", **k: (
        frames.append((event_type, payload)), original(sid, payload, event_type=event_type, **k))[1]
    live = SimpleNamespace(event_stream=events, controls=PendingControls(events), route="route-1")
    store = SimpleNamespace(sessions=SimpleNamespace(get=lambda sid: SimpleNamespace(runtime_generation=4)))
    authority = SimpleNamespace(epoch=2, executing={}, sessions={"s1": live}, persistence=store,
                                _publish_pending=lambda ref: None)
    turn_boundary._resuming.add("a1")
    record = {"prompts": [{"kind": "clarify", "prompt_id": "cq-9", "session_key": "route-1",
                           "question": "Which one?", "choices": ["x", "y"], "multi_select": False}]}
    row = {"admission_id": "a1", "generation": 4, "payload": {"text": "do the thing"}, "resume": record}
    SessionAuthority._stamp_claim(authority, SimpleNamespace(session_id="s1"), live, row)
    starts = [p for kind, p in frames if kind == "message.start"]
    assert starts == [{"resumed": True}]  # the same admission goes on: no text, no notice
    assert not any("restart" in str(p).lower() for _, p in frames)
    assert [p["prompt_id"] for p in live.controls.snapshot("s1", 4)] == ["cq-9"]
    assert not turn_boundary.is_resuming("a1")
    # A fresh claim is unchanged.
    frames.clear()
    SessionAuthority._stamp_claim(authority, SimpleNamespace(session_id="s1"), live,
                                  {"admission_id": "a2", "generation": 5, "payload": {"text": "next"}})
    assert [p for kind, p in frames if kind == "message.start"] == [{"authorship": {"by": "user", "typed_text": "next"}}]


def test_waiting_resume_is_not_listed_as_a_new_pending_input():
    from gateway.session_queued_controls import pending_rows
    rows = [{"admission_id": "a1", "status": "queued", "seq": 1}, {"admission_id": "a2", "status": "queued", "seq": 2}]
    authority = SimpleNamespace(_pending_rows=lambda ref: rows, steer_transfers={})
    turn_boundary._resuming.add("a1")
    assert [r["admission_id"] for r in pending_rows(authority, SimpleNamespace(session_id="s1"))] == ["a2"]
