"""gateway.restart_turn_handoff_per_turn with delegation.restart_handoff: the old gateway (the carrier) releases the
profile at once and runs its background subagents on to their step boundaries before it hands them over. Meanwhile
their parent chats run on the next gateway, whose subagent registry had no record of them: ``delegate_task(
action='list')`` answered "No live subagents", the hub's roster and ``agent_send`` (the plugins' running-subagent
snapshot) found none, and a parent spawned the same lanes again while the carried ones still worked.

The carrier publishes its roster on the carry's relay; the next gateway lists those children as carried, with their
status, and forwards a steer or stop of one to the carrier.

The two gateways share one process here, so each half registers its own side of the child in turn."""
import asyncio
import json
import os
from types import SimpleNamespace

import pytest

from gateway import turn_carry
from tools import delegate_tool_registry as registry
from tools.delegate_tool_registry import _register_subagent, _unregister_subagent


@pytest.fixture(autouse=True)
def _adopt_without_settle(monkeypatch):
    """These tests are about what is adopted and in what order; the settle window has its own test
    (test_carry_adoption_settle.py)."""
    from gateway import turn_carry
    monkeypatch.setattr(turn_carry, "ADOPT_SETTLE_S", 0.0)



EPOCH = 7
PARENT_SID = "parent-chat"


class _Child:
    """A carrier's live child: it records what reaches it."""

    def __init__(self, session_id="child-session"):
        self.session_id = session_id
        self._live_transcript_path = "/data/live/child.log"
        self.steered, self.stops = [], []

    def steer(self, text, *, authorship=None):
        self.steered.append(text)
        return True

    def hard_interrupt(self, message=None):
        self.stops.append(message)
        return True


def _child_record(agent, **extra):
    return {"subagent_id": "sa-0-carried", "parent_id": None, "depth": 0, "goal": "port the native exec lane",
            "model": "test-model", "started_at": 1000.0, "status": "running", "tool_count": 12,
            "last_tool": "terminal", "accepting_steer": True, "agent": agent, "delegation_id": "deleg_1",
            "owner_agent_session_id": PARENT_SID, "owner_session_id": "ui-of-the-carrier", **extra}


@pytest.fixture(autouse=True)
def _clean_registry():
    with registry._active_subagents_lock:
        saved = dict(registry._active_subagents)
        registry._active_subagents.clear()
    yield
    from tools import delegate_tool_carried
    delegate_tool_carried.clear(str(EPOCH))
    with registry._active_subagents_lock:
        registry._active_subagents.clear()
        registry._active_subagents.update(saved)


def _carrier(tmp_path):
    (tmp_path / turn_carry.RELAY_DIR).mkdir(exist_ok=True)
    for path in (turn_carry.events_path(tmp_path, EPOCH), turn_carry.control_path(tmp_path, EPOCH)):
        path.touch()
    carry = turn_carry._Carry(SimpleNamespace(), SimpleNamespace(epoch=EPOCH), [], tmp_path)
    carry.events = open(turn_carry.events_path(tmp_path, EPOCH), "a", encoding="utf-8")
    return carry


def _next_gateway(tmp_path):
    store = SimpleNamespace(db_path=str(tmp_path / "state.db"))
    authority = SimpleNamespace(persistence=store, profile_id="default", epoch=EPOCH + 1, sessions={})
    return turn_carry._Remote(SimpleNamespace(), authority, {"epoch": EPOCH, "turns": {}}, tmp_path), store


def _frames(tmp_path, kind):
    lines = turn_carry.events_path(tmp_path, EPOCH).read_text().splitlines()
    return [json.loads(line) for line in lines if json.loads(line).get("type") == kind]


def _publish(carry):
    carry.roster_checked = 0.0
    turn_carry._publish_subagents(carry)


def test_the_carrier_publishes_the_subagents_it_still_runs(tmp_path):
    carry = _carrier(tmp_path)
    child = _Child()
    _register_subagent(_child_record(child, waiting_on=None))
    _publish(carry)
    _publish(carry)  # unchanged: not written again
    (frame,) = _frames(tmp_path, turn_carry.SUBAGENTS)
    (row,) = frame["subagents"]
    assert row["subagent_id"] == "sa-0-carried" and row["status"] == "running" and row["tool_count"] == 12
    assert row["owner_agent_session_id"] == PARENT_SID and row["session_id"] == "child-session"
    assert row["live_transcript"] == "/data/live/child.log"
    assert "agent" not in row and "owner_session_id" not in row

    # It stopped at its step boundary: the next frame no longer lists it.
    _unregister_subagent("sa-0-carried", agent=child)
    _publish(carry)
    assert [f["subagents"] for f in _frames(tmp_path, turn_carry.SUBAGENTS)][-1] == []


def _relay_roster(tmp_path, rows):
    remote, store = _next_gateway(tmp_path)
    with open(turn_carry.events_path(tmp_path, EPOCH), "a", encoding="utf-8") as fh:
        fh.write(json.dumps({"type": turn_carry.SUBAGENTS, "session_id": "", "subagents": rows}) + "\n")
    asyncio.run(turn_carry._relay_frames(remote))
    return remote, store


def _carried_rows(tmp_path):
    """What the carrier published for its one child, read as its frame."""
    carry = _carrier(tmp_path)
    child = _Child()
    _register_subagent(_child_record(child, status="waiting", waiting_on=[{"process": "proc_1"}]))
    _publish(carry)
    _unregister_subagent("sa-0-carried", agent=child)  # that child lives in the other process
    return carry, child, _frames(tmp_path, turn_carry.SUBAGENTS)[-1]["subagents"]


def test_the_next_gateway_lists_a_carried_subagent_for_its_parent(tmp_path):
    from agent.subagent_lifecycle import SubagentLifecycleService
    from gateway.session_ancillary import subagent_records
    from tools.delegate_tool_registry import _list_payload
    from tui_gateway.methods_subagents import _live_work_owners

    _carry, _child, rows = _carried_rows(tmp_path)
    _remote, store = _relay_roster(tmp_path, rows)
    parent = SimpleNamespace(session_id=PARENT_SID, persistence=None)

    # delegate_task(action='list') of the parent chat, running on the next gateway.
    payload = _list_payload(parent)
    (entry,) = payload["subagents"]
    assert entry["subagent_id"] == "sa-0-carried" and entry["status"] == "waiting" and entry["carried"] is True
    assert entry["waiting_on"] == [{"process": "proc_1"}] and entry["accepting_steer"] is True
    assert _list_payload(SimpleNamespace(session_id="another-chat", persistence=None))["subagents"] == []

    # The hub's subagent.list for the chat, its sidebar roster and the plugins' snapshot (agent_send).
    (hub,) = subagent_records(None, PARENT_SID, session_db=store)
    assert hub["subagent_id"] == "sa-0-carried" and hub["status"] == "waiting"
    assert ("subagents", (PARENT_SID, "")) in _live_work_owners()
    (active,) = SubagentLifecycleService.list_active()
    assert active.subagent_id == "sa-0-carried" and active.session_id == "child-session"
    assert active.parent_session_id == PARENT_SID and active.status == "waiting" and active.steerable

    # It reached its boundary on the carrier: gone from the next frame, gone here.
    _relay_roster(tmp_path, [])
    assert _list_payload(parent)["subagents"] == []
    assert SubagentLifecycleService.list_active() == ()


def test_a_resumed_subagent_is_never_replaced_or_removed_by_the_carriers_roster(tmp_path):
    _carry, _child, rows = _carried_rows(tmp_path)
    resumed = _Child()
    _register_subagent(_child_record(resumed))  # this gateway already resumed it
    _relay_roster(tmp_path, rows)
    assert registry._active_subagents["sa-0-carried"]["agent"] is resumed
    _relay_roster(tmp_path, [])
    assert registry._active_subagents["sa-0-carried"]["agent"] is resumed


def test_steer_and_stop_from_the_next_gateway_reach_the_carried_subagent(tmp_path):
    from agent.subagent_lifecycle import SubagentLifecycleService
    from tools.delegate_tool_registry import _handle_control_action, interrupt_subagent

    carry, child, rows = _carried_rows(tmp_path)
    _relay_roster(tmp_path, rows)
    parent = SimpleNamespace(session_id=PARENT_SID, persistence=None)

    # agent_send (the plugins' steer_active), delegate_task steer and stop: each goes to the carrier.
    assert SubagentLifecycleService.steer_active("sa-0-carried", "the device is back on USB") is True
    steer = json.loads(_handle_control_action("steer", "sa-0-carried", "run the benchmark now", parent))
    assert steer["status"] == "queued"
    stop = json.loads(_handle_control_action("stop", "sa-0-carried", None, parent))
    assert stop["status"] == "interrupt_requested"
    assert interrupt_subagent("sa-0-carried") is True

    # The carrier still runs that child: it applies what was forwarded.
    _relay_roster(tmp_path, [])  # the next gateway's mirror goes; the carrier's own record comes back
    _register_subagent(_child_record(child))
    ops = [json.loads(line) for line in turn_carry.control_path(tmp_path, EPOCH).read_text().splitlines()]
    for op in ops:
        turn_carry._apply(carry, op)
    assert child.steered[0] == "the device is back on USB"
    assert child.steered[1].startswith("run the benchmark now")
    assert len(child.stops) == 2


def test_a_forwarded_steer_never_reaches_a_child_that_stopped_taking_steering(tmp_path):
    carry, child, _rows = _carried_rows(tmp_path)
    _register_subagent(_child_record(child, accepting_steer=False))
    turn_carry._apply(carry, {"op": "subagent_steer", "subagent_id": "sa-0-carried", "text": "late"})
    turn_carry._apply(carry, {"op": "subagent_steer", "subagent_id": "sa-missing", "text": "nobody"})
    assert child.steered == []


def test_the_carried_roster_is_dropped_once_the_carrier_exited(tmp_path):
    from tools import delegate_tool_carried
    from tools.delegate_tool_registry import _list_payload

    _carry, _child, rows = _carried_rows(tmp_path)
    remote, _store = _relay_roster(tmp_path, rows)
    assert _list_payload(SimpleNamespace(session_id=PARENT_SID, persistence=None))["count"] == 1
    delegate_tool_carried.clear(str(remote.epoch))
    assert _list_payload(SimpleNamespace(session_id=PARENT_SID, persistence=None))["count"] == 0


@pytest.mark.asyncio
async def test_a_unit_the_carrier_handed_over_resumes_on_the_next_gateway_while_others_are_carried(tmp_path,
                                                                                                  monkeypatch):
    """A lane waiting on its process reaches its boundary at once; the slowest lane of the carry used to hold its
    resume (and its process's wake) until every lane was handed over."""
    import asyncio
    import fcntl
    from tools import async_delegation as ad

    carry = _carrier(tmp_path)
    monkeypatch.setattr(ad, "handed_off_units", lambda: {"deleg_fast"})
    relays = []

    async def relay(_carry):
        relays.append(_carry)
    monkeypatch.setattr(turn_carry, "_relay_processes", relay)
    await turn_carry._announce_handed_units(carry)
    await turn_carry._announce_handed_units(carry)
    # Its processes went to the next gateway first; the frame names the unit once.
    assert [f["delegation_ids"] for f in _frames(tmp_path, turn_carry.UNITS_HANDED)] == [["deleg_fast"]]
    assert relays == [carry]

    remote, _store = _next_gateway(tmp_path)
    order = []

    async def reattach(_runner):
        order.append("reattach")
    monkeypatch.setattr(turn_carry, "_reattach_processes", reattach)
    monkeypatch.setattr(turn_carry, "_adopt_delegations", lambda only=None: order.append(sorted(only or ["*"])))
    fd = os.open(turn_carry.lock_path(tmp_path), os.O_RDWR | os.O_CREAT, 0o600)
    fcntl.flock(fd, fcntl.LOCK_EX)  # the carrier still runs the other units
    try:
        watch = asyncio.ensure_future(turn_carry._watch(remote))
        for _ in range(200):
            if order:
                break
            await asyncio.sleep(0.01)
        await asyncio.sleep(0.2)
        assert order == ["reattach", ["deleg_fast"]]
        watch.cancel()
    finally:
        os.close(fd)


@pytest.mark.asyncio
async def test_watch_keeps_loop_responsive_during_ledger_contention(tmp_path, monkeypatch):
    import asyncio
    import contextlib
    import threading

    from tools import async_delegation as ad

    remote, _ = _next_gateway(tmp_path)
    remote.units = {"deleg_fast"}
    claimed = []

    def claim(**kwargs):
        claimed.extend(kwargs["delegation_ids"])
        return []

    async def noop(*args):
        pass

    store = SimpleNamespace(coordination=SimpleNamespace(claim_handed_off_delegations=claim))
    monkeypatch.setattr(ad, "_ledger_exists", lambda: True)
    monkeypatch.setattr(ad, "_ledger", lambda: contextlib.nullcontext(store))
    monkeypatch.setattr(ad, "require_ledger_owner", lambda: None)
    monkeypatch.setattr(turn_carry, "_reattach_processes", noop)
    monkeypatch.setattr(turn_carry, "_pick_up", noop)
    monkeypatch.setattr(turn_carry, "_finish", noop)
    monkeypatch.setattr(turn_carry, "carrier_alive", lambda home: False)
    # The orphan sweep holds this lock while waiting for SQLite's writer.
    lock = threading.Lock()
    monkeypatch.setattr(ad, "_DB_LOCK", lock)
    lock.acquire()
    timer = threading.Timer(0.5, lock.release)
    loop = asyncio.get_running_loop()
    heartbeat = loop.create_future()
    started = loop.time()
    timer.start()
    loop.call_later(0.02, lambda: heartbeat.set_result(loop.time() - started))
    try:
        await turn_carry._watch(remote)
        assert claimed == ["deleg_fast"]
        assert await heartbeat < 0.25
    finally:
        timer.cancel()


def test_agent_message_waits_for_handed_child_registration(tmp_path):
    from agent.subagent_lifecycle import SubagentLifecycleService as peers
    from tools import delegate_tool_carried as carried

    _carry, _old, rows = _carried_rows(tmp_path)
    store = SimpleNamespace(db_path=str(tmp_path / "state.db"))
    spec = {"parent": {"session_id": PARENT_SID}, "children": {
        "0": {"subagent_id": "sa-0-carried", "session_id": "child-session", "goal": "work"},
        "1": {"subagent_id": "sa-1-done", "session_id": "done-session", "goal": "done"}}}
    unit = SimpleNamespace(delegation_id="deleg_1", parent_session_id=PARENT_SID, dispatched_at=1000,
                           task={"handoff": spec}, result={"results": [{"task_index": 1}]})
    carried.stage([unit], store)
    _relay_roster(tmp_path, rows)
    assert peers.list_active()[0].status == "waiting"  # retain the carrier's live progress
    _relay_roster(tmp_path, [])  # the carrier reached its boundary
    carried.clear(str(EPOCH))  # the worker may still be rebuilding even now
    (peer,) = peers.list_active()
    assert peer.parent_session_id == PARENT_SID and peer.session_id == "child-session" and peer.steerable
    assert not peers.steer_active("sa-1-done", "too late")
    assert peers.steer_active("sa-0-carried", "first")
    assert peers.steer_active("sa-0-carried", "second")
    assert not turn_carry.control_path(tmp_path, EPOCH).read_text()
    child = _Child()
    child._handoff_unit_id = "deleg_1"
    _register_subagent(_child_record(child))
    assert peers.steer_active("sa-0-carried", "third")
    assert child.steered == ["first", "second", "third"]
    carried.discard_pending("deleg_1")
    assert peers.list_active()[0].session_id == "child-session"


def test_sibling_message_during_handoff_reaches_the_restored_wait():
    from agent.interrupt_control import InterruptControlMixin
    from agent.subagent_lifecycle import SubagentLifecycleService as peers
    from tools import delegate_tool_carried as carried, delegate_tool_wait as wait

    sid = "sa-0-carried"
    old = _Child()
    wait.watch_agent(old, "", "", 86400)
    state = dict(subagent_id=sid, session_id=old.session_id, waits=wait.state_waits(old))
    unit = SimpleNamespace(delegation_id="deleg_1", parent_session_id=PARENT_SID, dispatched_at=1000,
                           task={"handoff": {"children": {"0": state}}}, result=None)
    carried.stage([unit], None)
    text = "[Agent message am_0123456789abcdef from subagent sa-1-sibling]\nready"
    assert peers.deliver_active(sid, old.session_id, text)

    child = InterruptControlMixin()
    child.session_id = old.session_id
    child._handoff_unit_id = unit.delegation_id
    wait.restore(child, state["waits"])
    _register_subagent(_child_record(child))
    # Only the first pass may run: the replayed steer must be ready on entry.
    checks = iter([False, True])
    assert text in wait.await_exit(child, sid, lambda: next(checks))
    assert not wait.waits_of(child)
    assert not child._drain_pending_steer()


def test_carried_helper_keeps_its_own_mailbox_and_owner(tmp_path):
    from agent.subagent_lifecycle import SubagentLifecycleService as peers
    from tools import delegate_tool_carried as carried

    helper = {"subagent_id": "sa-1-helper", "session_id": "helper-session"}
    nested = {"delegation_id": "deleg_nested", "spec": {
        "parent": {"subagent_id": "sa-0-carried", "session_id": "child-session"}, "children": {"0": helper}}}
    child = {"subagent_id": "sa-0-carried", "session_id": "child-session", "units": [nested]}
    unit = SimpleNamespace(delegation_id="deleg_1", parent_session_id=PARENT_SID, dispatched_at=1000,
                           task={"handoff": {"children": {"0": child}}}, result=None)
    carried.stage([unit], SimpleNamespace(db_path=str(tmp_path / "state.db")))
    assert peers.steer_active("sa-1-helper", "reply to your parent")
    assert not carried.retire_if_idle("deleg_nested", "sa-1-helper")
    resumed = _Child("helper-session")
    resumed._handoff_unit_id = "deleg_nested"
    _register_subagent(_child_record(resumed, subagent_id="sa-1-helper", owner_agent_session_id="child-session"))
    assert resumed.steered == ["reply to your parent"]
    assert carried.retire_if_idle("deleg_1", "sa-0-carried")
    assert not peers.steer_active("sa-0-carried", "already finished")


@pytest.mark.parametrize("unit_id,owner", [("other-unit", PARENT_SID), ("deleg_1", "another-parent")])
def test_reused_id_cannot_take_pending_agent_messages(tmp_path, unit_id, owner):
    from agent.subagent_lifecycle import SubagentLifecycleService as peers
    from tools import delegate_tool_carried as carried

    child = {"subagent_id": "sa-0-carried", "session_id": "child-session"}
    unit = SimpleNamespace(delegation_id="deleg_1", parent_session_id=PARENT_SID, dispatched_at=1000,
                           task={"handoff": {"children": {"0": child}}}, result=None)
    carried.stage([unit], SimpleNamespace(db_path=str(tmp_path / "state.db")))
    assert peers.steer_active("sa-0-carried", "private")
    other = _Child()
    other._handoff_unit_id = unit_id
    _register_subagent(_child_record(other, owner_agent_session_id=owner))
    assert not other.steered
