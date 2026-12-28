"""A takeover resumes what the previous gateway carried a few at a time: sixty background units and thirty turns
adopted in one roll used to start their first steps together and held the new gateway near two cores for minutes.

The units go through the real ``adopt_handed_off_delegations`` over one real ledger; the turns go through the real
claim and execute steps of ``SessionAuthority`` over a fake admission store. Every item still runs and completes, a
person's turn goes ahead of automation, and the turns of one chat keep their order.
"""
import asyncio
import json
import math
import sqlite3
import threading
import time
from contextlib import closing
from dataclasses import dataclass, field
from types import MethodType, SimpleNamespace

import pytest

from gateway import resume_admission, turn_boundary
from gateway.config import Platform
from gateway.session_authority import LiveSession, SessionAuthority
from gateway.session_events import SessionEvents
from hermes_constants import get_hermes_home
from tests.tools.test_delegation_restart_handoff import _dead_pid, _dispatch, _entry, _set_row
from tests.waiting import wait_until
from tools import async_delegation as ad

UNITS, TURNS, CHATS = 60, 30, 10
BURN_S = 0.01


@pytest.fixture(autouse=True)
def _fresh(monkeypatch):
    resume_admission.reset()
    monkeypatch.setattr(turn_boundary, "_resuming", set())
    ad._reset_for_tests()
    yield
    ad._reset_for_tests()


class _Meter:
    def __init__(self):
        self.lock = threading.Lock()
        self.now = self.peak = 0
        self.done: list = []

    def enter(self):
        with self.lock:
            self.now += 1
            self.peak = max(self.peak, self.now)

    def leave(self, name):
        with self.lock:
            self.now -= 1
            self.done.append(name)


def _burn(seconds):
    end = time.thread_time() + seconds
    while time.thread_time() < end:
        pass


def _handed_off_units(n):
    release = threading.Event()

    def runner():
        release.wait(10)
        return {"results": [_entry(0, "interrupted")]}

    def handoff_fn(deadline, state):
        state["0"] = {"session_id": "child-0"}
        release.set()

    _dispatch(runner, handoff_fn, n=1, delegation_id="deleg_seed")
    assert ad.hand_off_for_restart(1.0, 5.0) == 1
    _set_row("deleg_seed", owner_pid=_dead_pid())
    conn = sqlite3.connect(get_hermes_home() / "state.db")
    try:
        cols = [r[1] for r in conn.execute("PRAGMA table_info(async_delegations)")]
        rest = [c for c in cols if c != "delegation_id"]
        for i in range(1, n):
            conn.execute(f"INSERT INTO async_delegations (delegation_id, {', '.join(rest)}) "
                         f"SELECT ?, {', '.join(rest)} FROM async_delegations WHERE delegation_id='deleg_seed'",
                         (f"deleg_{i:03d}",))
        conn.commit()
        assert conn.execute("SELECT COUNT(*) FROM async_delegations WHERE state='handed_off'").fetchone()[0] == n
    finally:
        conn.close()
    ad._reset_for_tests()


def test_sixty_carried_units_resume_a_few_at_a_time_and_all_complete():
    _handed_off_units(UNITS)
    meter = _Meter()

    def make_runner(unit):
        name = unit["delegation_id"]

        def run():
            meter.enter()
            try:
                _burn(BURN_S)
                time.sleep(0.3)
                return {"results": [_entry(0, "completed", f"resumed {name}")]}
            finally:
                meter.leave(name)
        return run, None, None, None

    cpu = time.process_time()
    assert ad.adopt_handed_off_delegations(make_runner) == UNITS
    wait_until(lambda: len(meter.done) == UNITS, timeout=60, what="every resumed unit ran")
    wait_until(lambda: all((ad._records.get(d) or {}).get("status") not in ("running", "finalizing", "queued")
                           for d in meter.done), timeout=30, what="every resumed unit finished")
    spent = time.process_time() - cpu
    assert sorted(meter.done) == sorted(["deleg_seed"] + [f"deleg_{i:03d}" for i in range(1, UNITS)])
    assert meter.peak <= resume_admission.DELEGATIONS_AT_ONCE, meter.peak
    print(f"units={UNITS} peak={meter.peak} cpu_s={spent:.2f} runner_cpu_peak_s={meter.peak * BURN_S:.2f}")
    assert resume_admission.deferring()


_COVERED = 20000


@pytest.mark.asyncio
@pytest.mark.parametrize("snapshot_first", [False, True])
async def test_health_during_cold_leftovers_carry(monkeypatch, snapshot_first):
    import httpx
    from hermes_cli.web_server import app
    from tools import created_paths as cp

    names = ["deleg_seed", *(f"deleg_{i:03d}" for i in range(1, 32))]
    await asyncio.to_thread(_handed_off_units, len(names))
    key = "restart-cold-paths"
    path = cp._file(key)
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", encoding="utf-8") as f:
        f.write('{"entries":[{"path":"/work/root","by":"owner","dir":true,"uid":1000,"source":"command","covered":[')
        for i in range(_COVERED):
            f.write((", " if i else "") + f'{{"path":"item-{i}","by":"owner","source":"command","dir":false,"uid":1000,'
                    '"exists":true,"exact":true,"time":123.4,"size":15,"tool":"terminal"}')
        f.write(']}],"log":"cold","handed_off":' + json.dumps(names) + '}')
    monkeypatch.setattr(cp, "chat_key", lambda agent: key)
    monkeypatch.setattr(cp, "_LOADED", {})
    reads = []
    loads = json.loads

    def track(data, *args, **kwargs):
        if len(data) >= size and data[:10] in ('{"entries"', b'{"entries"'):
            reads.append(bool(kwargs.get("object_hook")))
        return loads(data, *args, **kwargs)

    size = path.stat().st_size
    monkeypatch.setattr(json, "loads", track)
    done = []

    def make_runner(unit):
        name = unit["delegation_id"]

        def run():
            if snapshot_first:
                cp._snapshot(key)
            cp.mark_running(SimpleNamespace(_subagent_id=name))
            done.append(name)
            return {"results": [_entry(0, "completed", name)]}

        return run, None, None, None

    def carry():
        assert ad.adopt_handed_off_delegations(make_runner) == len(names)
        wait_until(lambda: all((ad._records.get(d) or {}).get("status") == "completed" for d in names),
                   timeout=120, what="all resumed units completed")

    async with httpx.AsyncClient(transport=httpx.ASGITransport(app=app), base_url="http://test") as client:
        assert (await client.get("/api/health")).json()["ok"]
        task = asyncio.create_task(asyncio.to_thread(carry))
        delays = []
        due = time.monotonic()
        while not task.done():
            due += 0.02
            await asyncio.sleep(max(0, due - time.monotonic()))
            assert (await client.get("/api/health")).json()["ok"]
            delays.append(time.monotonic() - due)
        await task
    assert sorted(done) == sorted(names)
    with closing(sqlite3.connect(get_hermes_home() / "state.db")) as db:
        rows = db.execute("SELECT delegation_id, result_json FROM async_delegations WHERE state='completed'")
        assert {name: json.loads(result)["results"] for name, result in rows} == {
            name: [_entry(0, "completed", name)] for name in names
        }
    data = cp._snapshot(key)
    assert data["handed_off"] == []
    assert len(data["entries"][0]["covered"]) == _COVERED
    p99 = sorted(delays)[math.ceil(0.99 * len(delays)) - 1]
    print(f"units={len(names)} bytes={size} probes={len(delays)} p99={p99:.4f}s max={max(delays):.4f}s")
    assert max(delays) < 1
    assert reads == [True], "expect one shared base scan with Python switch points"


def test_a_stopped_unit_waiting_for_its_slot_ends_without_running():
    gate = resume_admission.ResumeGate(1)
    held = gate.acquire()
    ran, interrupted = [], []
    run, interrupt, _ = resume_admission.gated_unit(lambda: ran.append(1), lambda: interrupted.append(1), None)
    worker = threading.Thread(target=run)
    original, resume_admission.delegations = resume_admission.delegations, gate
    try:
        worker.start()
        wait_until(lambda: gate.busy() and len(gate._waiting) == 1, what="the unit waits for a slot")
        interrupt()
        worker.join(5)
    finally:
        resume_admission.delegations = original
    assert not worker.is_alive() and interrupted == [1] and ran == [1]
    held.release()
    assert gate.admitted == 1


def test_a_slot_held_past_its_hold_frees_for_the_next():
    clock = [0.0]
    gate = resume_admission.ResumeGate(1, hold_s=5.0, clock=lambda: clock[0])
    first = gate.acquire()
    clock[0] = 6.0
    second = gate.acquire()
    assert first.released and not second.released and gate.admitted == 2


@dataclass
class _Admission:
    admission_id: str
    session_id: str
    seq: int
    status: str = "queued"
    generation: int = 0
    principal_id: str = "user:p"
    payload: dict = field(default_factory=dict)
    resume: object = None


class _Store:
    def __init__(self, rows):
        self.rows = rows
        self.admissions = self

    def list(self, session_id):
        return [r for r in self.rows if r.session_id == session_id and r.status in ("queued", "started")]


def _authority(store, meter, order):
    authority = SimpleNamespace(
        sessions={}, executing={}, persistence=store, epoch=2, runner=SimpleNamespace(_draining=False),
        retiring=False, pending_stops={}, pending_stop_causes={}, pending_steers={}, adopted={},
        _classic_turn_holds=lambda route: False, _require_admission_open=lambda: None, _pause=lambda *a: None)

    async def claim_and_stamp(ref, live, first, _store, *, local_proof=None):
        if first is None:
            return None
        row = next(r for r in store.rows if r.admission_id == first["admission_id"])
        row.status, row.generation = "started", 1
        turn_boundary.claimed(authority, ref.session_id, {"admission_id": row.admission_id})
        return {"admission_id": row.admission_id, "generation": 1, "resume": row.resume}

    authority._claim_and_stamp = claim_and_stamp
    for name in ("_claim_next", "_claim_with_retry", "_execute_claimed", "_drain_stopping"):
        setattr(authority, name, MethodType(getattr(SessionAuthority, name), authority))

    async def execute(_authority, ref, row):
        meter.enter()
        try:
            await asyncio.to_thread(_burn, BURN_S)
            await asyncio.sleep(0.02)
        finally:
            order.append(row["admission_id"])
            meter.leave(row["admission_id"])
            next(r for r in store.rows if r.admission_id == row["admission_id"]).status = "done"
        return "ok"
    return authority, execute


async def _mini_drain(authority, ref):
    live = authority.sessions[ref.session_id]
    while True:
        claimed = await authority._claim_with_retry(ref, live)
        if claimed is None or claimed[0] is None:
            return
        row, _first = claimed
        if row is False:
            continue
        await authority._execute_claimed(ref, live, row)


@pytest.mark.asyncio
async def test_thirty_carried_turns_resume_a_few_at_a_time_people_first_in_chat_order(monkeypatch):
    rows = []
    for i in range(TURNS):
        chat = f"s{i % CHATS}"
        rows.append(_Admission(f"a{i:02d}", chat, i, resume={"prompts": []},
                               principal_id="automation:x" if i < CHATS else "user:p"))
        turn_boundary._resuming.add(f"a{i:02d}")
    store, meter, order = _Store(rows), _Meter(), []
    authority, execute = _authority(store, meter, order)
    monkeypatch.setattr("gateway.session_finite.execute_finite_admission", execute)

    async def settled(_ref):
        return None
    monkeypatch.setattr("gateway.session_open.settled", settled)
    for chat in {r.session_id for r in rows}:
        authority.sessions[chat] = LiveSession(source=SimpleNamespace(platform=Platform.TELEGRAM), route=chat,
                                               event_stream=SessionEvents())
    resume_admission.mark_takeover()
    cpu = time.process_time()
    await asyncio.wait_for(asyncio.gather(*(_mini_drain(authority, SimpleNamespace(session_id=c))
                                            for c in authority.sessions)), 60)
    spent = time.process_time() - cpu
    assert sorted(order) == sorted(r.admission_id for r in rows)
    assert all(r.status == "done" for r in rows)
    assert meter.peak <= resume_admission.TURNS_AT_ONCE, meter.peak
    for chat in authority.sessions:
        mine = [a for a in order if a in {r.admission_id for r in rows if r.session_id == chat}]
        assert mine == sorted(mine)
    print(f"turns={TURNS} peak={meter.peak} cpu_s={spent:.2f}")
    assert not resume_admission.turns.busy()
    assert all(live.resume_slot is None for live in authority.sessions.values())


@pytest.mark.asyncio
async def test_a_waiting_person_turn_goes_ahead_of_waiting_automation():
    gate = resume_admission.ResumeGate(1)
    held = await gate.acquire_async()
    got = []

    async def take(name, priority):
        slot = await gate.acquire_async(priority)
        got.append(name)
        slot.release()
    waiting = [asyncio.create_task(take("cron", resume_admission.AUTOMATION))]
    await asyncio.sleep(0.01)
    waiting.append(asyncio.create_task(take("person", resume_admission.PERSON)))
    await asyncio.sleep(0.01)
    held.release()
    await asyncio.wait_for(asyncio.gather(*waiting), 5)
    assert got == ["person", "cron"]
