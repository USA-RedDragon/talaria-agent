"""Opening a long chat never stalls the gateway loop.

A hub client that resumes a chat with tens of thousands of rows used to read the whole live transcript
synchronously on the owner loop whenever the chat had been written since the lineage read began (any chat with a
running turn), and several clients opening it at once each did their own full read. Every other request on the
loop (a slash command on another chat) waited behind it.

Real store, authority and ``AuthorityConnection.resume``; the runner is a stand-in with no cached agent.
"""
import asyncio
import threading
import time
from types import SimpleNamespace

import pytest

from persistence.conversation.messages import NewMessage
from tests.fixtures.storage_read import transcript_rows
from tests.fixtures.storage_seed import _as_typed

pytestmark = pytest.mark.usefixtures("authority_cwd_in_tmp")  # symbolic profile ids are relative homes

ROWS = 30_000
LOOP_LAG_BOUND = 1.0  # seconds: before the fix a loop tick ran >3 s late on this size; after, ~0.15 (x3 under load)


async def _local_session(tmp_path, monkeypatch):
    from gateway import run, session_local
    from gateway.config import GatewayConfig
    from gateway.session import SessionStore
    from gateway.session_authority import initialize_session_authority
    from gateway.session_contract import SessionActor
    monkeypatch.setattr(run, "_load_gateway_config", dict)
    monkeypatch.setattr(session_local, "local_session_info", lambda *a: {})
    store = SessionStore(tmp_path / "sessions", GatewayConfig())
    runner = SimpleNamespace(session_store=store, _session_db=store.persistence, adapters={}, _draining=False,
                             _cached_agent_for=lambda *a, **k: None, _evict_cached_agent=lambda *a, **k: None)
    runner._adapter_for_source = lambda source: runner.adapters.get(source.platform)
    authority = await initialize_session_authority(runner, profile_id="fixture", instance_id="first")
    caps = frozenset({"session:create", "session:read", "session:control"})
    actor = SessionActor("owner", "fixture", caps, "sock0")
    ref = session_local.create_local_session(authority, actor, dict(
        request_id="resume", source="gui", cwd=str(tmp_path), model="frozen", toolsets=[]))
    physical = authority.persistence.bindings.receipt(ref.session_id).entry["session_id"]
    return authority, caps, ref, physical


@pytest.mark.asyncio
async def test_concurrent_restore_shares_validation_but_rechecks_after_a_commit(tmp_path, monkeypatch):
    from gateway import session_local_recovery as recovery
    authority, _, ref, physical = await _local_session(tmp_path, monkeypatch)
    calls = []
    prepare = recovery.prepare_local_session
    entered, release = threading.Event(), threading.Event()

    def held(*args, **kwargs):
        result = prepare(*args, **kwargs)
        calls.append(1)
        entered.set()
        assert release.wait(10)
        return result

    monkeypatch.setattr(recovery, 'prepare_local_session', held)
    tasks = [asyncio.create_task(recovery.arestore_local_session(authority, ref.session_id)) for _ in range(18)]
    try:
        assert await asyncio.to_thread(entered.wait, 5)
        tasks[0].cancel()
        await asyncio.to_thread(authority.persistence.sessions.update_system_prompt, physical, 'new')
    finally:
        release.set()
    results = await asyncio.gather(*tasks, return_exceptions=True)
    assert isinstance(results[0], asyncio.CancelledError)
    assert results[1:] == [ref] * 17
    assert len(calls) == 2


@pytest.mark.asyncio
async def test_resume_only_flushes_for_the_usage_snapshot(tmp_path, monkeypatch):
    from tests.fixtures.storage_holder import raw_holder
    from tests.gateway.test_session_list_deep_limit import _native

    store, client = await _native(tmp_path, monkeypatch, 1)
    try:
        flushes = []
        holder = raw_holder(store.persistence)
        monkeypatch.setattr(holder, 'flush_for_read', lambda session_id=None: flushes.append(session_id))
        reply = await client.dispatch({'id': 1, 'method': 'session.resume', 'params': {'session_id': 'chat0000'}})
        assert reply['result']['session_id'] == 'chat0000'
        assert flushes == ['chat0000']
    finally:
        await client.close()
        store.close_all_db_handles()


@pytest.mark.asyncio
@pytest.mark.parametrize('operation', ['restore', 'pending'])
async def test_generation_contention_does_not_spin(tmp_path, monkeypatch, operation):
    from gateway import session_local_recovery as recovery
    from tests.fixtures.storage_holder import raw_holder

    authority, _, ref, _ = await _local_session(tmp_path, monkeypatch)
    holder = raw_holder(authority.persistence)
    entered, release = threading.Event(), threading.Event()
    probes = []
    generation = holder.read_generation

    def unavailable():
        probes.append(1)
        entered.set()
        return generation() if release.is_set() else object()

    async def read():
        if operation == 'restore':
            return await recovery.arestore_local_session(authority, ref.session_id)
        async with authority._prepared_pending(ref, authority.sessions[ref.session_id]) as (current, _):
            assert current
            return authority._handle(ref).ref

    monkeypatch.setattr(holder, 'read_generation', unavailable)
    task = asyncio.create_task(read())
    try:
        assert await asyncio.to_thread(entered.wait, 5)
        started, cpu = time.monotonic(), time.process_time()
        await asyncio.sleep(.4)
        busy = (time.process_time() - cpu) / (time.monotonic() - started)
        print(operation, 'generation probes', len(probes), 'CPU', busy)
        assert not task.done()
    finally:
        release.set()
    assert await asyncio.wait_for(task, 2) == ref
    assert len(probes) <= 26
    assert busy <= .2


@pytest.mark.asyncio
async def test_pending_projection_does_not_wait_for_token_totals(tmp_path, monkeypatch):
    from tests.fixtures.storage_holder import raw_holder
    authority, _, ref, _ = await _local_session(tmp_path, monkeypatch)
    holder = raw_holder(authority.persistence)
    flushes = []
    monkeypatch.setattr(holder, 'flush_for_read', lambda session_id=None: flushes.append(session_id))
    async with authority._prepared_pending(ref, authority.sessions[ref.session_id]) as (current, _):
        assert current
        assert authority._handle(ref).execution_state == 'idle'
    assert not flushes


@pytest.mark.asyncio
@pytest.mark.parametrize('changed', [False, True])
async def test_concurrent_viewers_share_pending_reads_not_subscriptions(tmp_path, monkeypatch, changed):
    from gateway.session_contract import SessionActor
    from gateway import session_local_recovery as recovery

    authority, caps, ref, _ = await _local_session(tmp_path, monkeypatch)
    viewers = [SessionActor('owner', 'fixture', caps, f'sock{i}') for i in range(4)]
    admissions = authority.persistence.admissions
    listing = admissions.list
    calls = []
    entered, release = threading.Event(), threading.Event()
    ready = asyncio.Barrier(len(viewers))
    target = recovery.atranscript_target

    revision = [0]

    async def together(*args):
        result = await target(*args)
        if await ready.wait() == len(viewers) - 1:
            monkeypatch.setattr(authority.persistence.sessions, 'read_generation', lambda: revision[0])
        return result

    def held(**kw):
        result = listing(**kw)
        calls.append(kw['session_id'])
        entered.set()
        assert release.wait(10)
        return result

    monkeypatch.setattr(recovery, 'atranscript_target', together)
    monkeypatch.setattr(admissions, 'list', held)
    tasks = [asyncio.create_task(authority.attach(actor, ref, history=False)) for actor in viewers]
    try:
        assert await asyncio.to_thread(entered.wait, 5)
        revision[0] += int(changed)
        tasks[0].cancel()
    finally:
        release.set()
    results = await asyncio.gather(*tasks, return_exceptions=True)
    assert isinstance(results[0], asyncio.CancelledError)
    assert len({snapshot.subscription_id for snapshot in results[1:]}) == 3
    assert calls == [ref.session_id] * (2 if changed else 1)


@pytest.mark.asyncio
async def test_cancel_last_restore_waiter_does_not_publish(tmp_path, monkeypatch):
    from gateway import session_local_recovery as recovery

    authority, _, ref, _ = await _local_session(tmp_path, monkeypatch)
    entered, release = threading.Event(), threading.Event()
    prepare = recovery.prepare_local_session
    published = []

    def held(*args, **kwargs):
        result = prepare(*args, **kwargs)
        entered.set()
        assert release.wait(10)
        return result

    monkeypatch.setattr(recovery, 'prepare_local_session', held)
    monkeypatch.setattr(recovery, 'publish_local_session', lambda *a, **kw: published.append(True))
    task = asyncio.create_task(recovery.arestore_local_session(authority, ref.session_id))
    try:
        assert await asyncio.to_thread(entered.wait, 5)
        task.cancel()
        with pytest.raises(asyncio.CancelledError):
            await task
    finally:
        release.set()
    async with authority._local_restore_gate:
        assert not published


@pytest.mark.asyncio
async def test_restore_validates_before_the_next_session_can_invalidate_it(tmp_path, monkeypatch):
    from gateway import session_local_recovery as recovery
    from gateway.session_contract import SessionActor
    from gateway.session_local import create_local_session

    authority, caps, first, _ = await _local_session(tmp_path, monkeypatch)
    actor = SessionActor('owner', 'fixture', caps, 'sock0')
    second = create_local_session(authority, actor, dict(request_id='second', source='gui', cwd=str(tmp_path),
                                                         model='frozen', toolsets=[]))
    prepare = recovery.prepare_local_session
    calls = []

    def writing(*args, **kwargs):
        sid = args[1]
        calls.append(sid)
        if sid == second.session_id and calls.count(sid) == 1:
            authority.persistence.sessions.update_system_prompt(sid, 'changed')
        return prepare(*args, **kwargs)

    monkeypatch.setattr(recovery, 'prepare_local_session', writing)
    refs = [first, second]
    assert await asyncio.gather(*(recovery.arestore_local_session(authority, ref.session_id) for ref in refs)) == refs
    assert calls == [first.session_id, second.session_id, second.session_id]


@pytest.mark.asyncio
async def test_parallel_restore_does_not_retry_its_own_generation_checks(tmp_path, monkeypatch):
    from gateway import session_local_recovery as recovery
    from gateway.session_contract import SessionActor
    from gateway.session_local import create_local_session
    from tests.fixtures.storage_holder import raw_holder

    authority, caps, _, _ = await _local_session(tmp_path, monkeypatch)
    actor = SessionActor('owner', 'fixture', caps, 'sock0')
    refs = [create_local_session(authority, actor, dict(request_id=f'open-{i}', source='gui', cwd=str(tmp_path),
                                                        model='frozen', toolsets=[])) for i in range(18)]
    holder = raw_holder(authority.persistence)
    read_generation = holder.read_generation
    checks = []
    lock = threading.Lock()

    def generation():
        checks.append(1)
        if not lock.acquire(blocking=False):
            return object()
        try:
            threading.Event().wait(.002)
            return read_generation()
        finally:
            lock.release()

    monkeypatch.setattr(holder, 'read_generation', generation)
    reads = [recovery.arestore_local_session(authority, ref.session_id) for ref in refs]
    assert await asyncio.wait_for(asyncio.gather(*reads), 8) == refs
    assert len(checks) <= 4 * len(refs)


def _grow(db, physical, rows):
    batch = []
    for i in range(rows):
        role = "user" if i % 2 == 0 else "assistant"
        batch.append(NewMessage.from_live(_as_typed({"role": role, "content": f"{role} {i} " + "x" * 300})))
    db.messages.append_batch(physical, batch)


async def _resume(authority, caps, ref, client):
    from gateway.session_contract import SessionActor
    from gateway.session_controls import AuthorityConnection
    conn = AuthorityConnection(authority, object(), {"user_id": "owner"})
    conn.actor = SessionActor("owner", "fixture", caps, f"sock{client}")
    authority.events[conn.actor.transport_id] = object()
    return await conn.resume(ref, {"session_id": ref.session_id})


class _Ticker:
    """The longest a tick of the loop ran late while it was running."""

    def __init__(self):
        self.worst = 0.0
        self._stop = False

    async def run(self):
        last = time.perf_counter()
        while not self._stop:
            await asyncio.sleep(0.005)
            now = time.perf_counter()
            self.worst = max(self.worst, now - last - 0.005)
            last = now

    def stop(self):
        self._stop = True


def _watch_reads(monkeypatch, store, loop_thread):
    """Record every transcript read of *store* as ``(on the loop thread, whole live transcript)``; a read of the
    rows appended since a snapshot (``after_id``) is the bounded tail, not a whole read."""
    cls = type(store.messages)
    original = cls.read_conversation
    seen = []

    def read(self, session_id, request=None, *a, **k):
        seen.append((threading.get_ident() == loop_thread and (request is None or request.after_id is None),
                     request is None or not (request.include_lineage or request.after_id)))
        return original(self, session_id, request, *a, **k) if request is not None else original(self, session_id)

    monkeypatch.setattr(cls, "read_conversation", read)
    return seen


def _write_between_prepare_and_lock(monkeypatch, write):
    """A chat with a running turn: a row lands after the lineage read and before the viewer joins."""
    from gateway import session_local_recovery as recovery
    original = recovery.prepare_history
    fired = []

    async def prepare(authority, ref):
        prepared = await original(authority, ref)
        if not fired:
            fired.append(True)
            write()
        return prepared

    monkeypatch.setattr(recovery, "prepare_history", prepare)


def _contents(snapshot):
    return [(r["row_id"], r["content"], bool(r.get("archived"))) for r in snapshot["messages"]]


@pytest.mark.asyncio
async def test_resume_of_a_chat_written_meanwhile_reads_nothing_on_the_loop(tmp_path, monkeypatch):
    authority, caps, ref, physical = await _local_session(tmp_path, monkeypatch)
    db = authority.persistence
    _grow(db, physical, ROWS)
    seen = _watch_reads(monkeypatch, db, threading.get_ident())
    _write_between_prepare_and_lock(monkeypatch, lambda: _grow(db, physical, 2))
    ticker = _Ticker()
    ticking = asyncio.create_task(ticker.run())
    snapshots = await asyncio.gather(*(_resume(authority, caps, ref, n) for n in range(3)))
    ticker.stop()
    await ticking
    assert ticker.worst < LOOP_LAG_BOUND, ticker.worst  # a command on another chat waits at most this long
    assert [on_loop for on_loop, _whole in seen if on_loop] == []
    # The reply is what a resume after the write answers: the rows read before it and the ones after.
    expected = _contents(await _resume(authority, caps, ref, 9))
    assert len(expected) == ROWS + 2
    assert [_contents(s) for s in snapshots] == [expected] * 3


@pytest.mark.asyncio
async def test_resume_of_a_chat_rewound_meanwhile_answers_the_rewound_chat_off_the_loop(tmp_path, monkeypatch):
    authority, caps, ref, physical = await _local_session(tmp_path, monkeypatch)
    db = authority.persistence
    _grow(db, physical, 2_000)

    def rewind():
        for row in transcript_rows(db, physical)[-4:]:
            db.messages.deactivate_message(physical, row["id"])

    seen = _watch_reads(monkeypatch, db, threading.get_ident())
    _write_between_prepare_and_lock(monkeypatch, rewind)
    snapshot = await _resume(authority, caps, ref, 0)
    assert [on_loop for on_loop, _whole in seen if on_loop] == []
    assert len(snapshot["messages"]) == 1_996
    assert _contents(snapshot) == _contents(await _resume(authority, caps, ref, 1))


@pytest.mark.asyncio
async def test_three_clients_opening_the_same_long_chat_share_one_read(tmp_path, monkeypatch):
    authority, caps, ref, physical = await _local_session(tmp_path, monkeypatch)
    db = authority.persistence
    _grow(db, physical, ROWS)
    seen = _watch_reads(monkeypatch, db, threading.get_ident())
    ticker = _Ticker()
    ticking = asyncio.create_task(ticker.run())
    snapshots = await asyncio.gather(*(_resume(authority, caps, ref, n) for n in range(3)))
    ticker.stop()
    await ticking
    assert ticker.worst < LOOP_LAG_BOUND, ticker.worst
    assert [whole for _on_loop, whole in seen].count(True) == 1
    assert len(snapshots[0]["messages"]) == ROWS
    assert [_contents(s) for s in snapshots] == [_contents(snapshots[0])] * 3
