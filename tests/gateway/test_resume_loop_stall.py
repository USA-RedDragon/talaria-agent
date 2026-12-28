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
async def test_refresh_handoff_does_not_strand_the_viewer_queue(tmp_path, monkeypatch):
    from contextlib import contextmanager
    from contextvars import ContextVar
    from gateway import session_local_recovery as recovery
    from gateway.session_resume_budget import resume_slot
    from persistence.authority.admissions import PublicationCheck
    from tests.fixtures.storage_seed import seed_session

    authority, _, ref, _ = await _local_session(tmp_path, monkeypatch)
    db = authority.persistence
    seed_session(db, 'elsewhere', 'cli')
    loop = asyncio.get_running_loop()
    started, release = asyncio.Event(), threading.Event()
    prepare, check = recovery.prepare_local_session, db.admissions.resume_check
    submit = loop.run_in_executor
    refreshing = ContextVar('refreshing', default=False)
    reads, races, admitted = [], [], []

    def churn():
        races.append(1)
        db.sessions.update_system_prompt('elsewhere', str(len(races)))

    def initial(*args, **kwargs):
        item = prepare(*args, **kwargs)
        if not races:
            churn()  # enter the scoped retry
        return item

    @contextmanager
    def contended(**kwargs):
        with check(**kwargs) as proof:
            assert proof is not None
            churn()  # force a late WAL refresh

            def unchanged():
                fresh = proof.unchanged()
                refreshing.set(not fresh)
                return fresh

            def refresh():
                reads.append(1)
                loop.call_soon_threadsafe(started.set)
                assert release.wait(5)
                return proof.refresh()

            yield PublicationCheck(unchanged, refresh)

    def dispatch(*args):
        future = submit(*args)
        if refreshing.get() and len(races) < 12:
            # A commit queued behind the shielded executor result. The reader
            # can publish in the first available turn; another Task hop loses it.
            future.add_done_callback(lambda _: loop.call_soon(loop.call_soon, churn))
        return future

    async def viewer(name):
        async with resume_slot():
            admitted.append(name)
            if name == 'reader':
                return await recovery.arestore_local_session(authority, ref.session_id, viewer=True)

    monkeypatch.setattr(recovery, 'prepare_local_session', initial)
    monkeypatch.setattr(db.admissions, 'resume_check', contended)
    monkeypatch.setattr(loop, 'run_in_executor', dispatch)
    async with resume_slot(), resume_slot(), asyncio.TaskGroup() as group:
        reader = group.create_task(viewer('reader'))
        try:
            await asyncio.wait_for(started.wait(), 5)
            group.create_task(viewer('queued'))
            await asyncio.sleep(0)
            async with resume_slot(for_input=True) as priority:
                assert priority and admitted == ['reader']
        finally:
            release.set()
    assert reader.result() == ref and admitted == ['reader', 'queued']
    assert len(reads) == 1, (len(reads), len(races))


@pytest.mark.asyncio
@pytest.mark.parametrize('operation', ['restore', 'attach'])
@pytest.mark.parametrize('external', [False, True])
async def test_viewer_progress_with_a_commit_at_every_handoff(tmp_path, monkeypatch, operation, external):
    from contextlib import contextmanager
    from dataclasses import replace
    from gateway import session_local_recovery as recovery
    from gateway.session_contract import SessionActor
    from tests.fixtures.storage_holder import raw_holder
    from tests.fixtures.storage_seed import seed_session

    authority, caps, ref, _ = await _local_session(tmp_path, monkeypatch)
    actor = SessionActor('owner', 'fixture', caps, 'viewer')
    db = authority.persistence
    seed_session(db, 'elsewhere', 'cli')
    texts = ['x' * 70000, 'second']
    for text in texts:
        db.admissions.admit(epoch=authority.epoch, principal_id=actor.subject, session_id=ref.session_id,
                            request_id=text[:4], payload={'text': text})
    target, name = ((recovery, 'prepare_local_session') if operation == 'restore' else (db.admissions, 'list'))
    original, check = getattr(target, name), db.admissions.resume_check
    commits, reads = [], []
    owner = threading.get_ident()

    def churn():
        assert threading.get_ident() != owner
        commits.append(1)
        if external:
            from contextlib import closing
            import sqlite3
            with closing(sqlite3.connect(raw_holder(db).db_path)) as conn:
                conn.execute("UPDATE sessions SET title=? WHERE id='elsewhere'", (str(len(commits)),))
                conn.commit()
        else:
            db.sessions.update_system_prompt('elsewhere', str(len(commits)))

    def initial(*args, **kwargs):
        result = original(*args, **kwargs)
        reads.append(1)
        churn()
        return result

    @contextmanager
    def raced(**kwargs):
        with check(**kwargs) as proof:
            assert proof is not None
            churn()

            def refresh():
                ok = proof.refresh()
                assert len(commits) < 15, 'viewer still waiting for unrelated writes to stop'
                churn()
                return ok

            yield replace(proof, refresh=refresh)

    monkeypatch.setattr(target, name, initial)
    monkeypatch.setattr(db.admissions, 'resume_check', raced)
    async with asyncio.timeout(5):
        if operation == 'restore':
            assert await recovery.arestore_local_session(authority, ref.session_id, viewer=True) == ref
        else:
            result = await authority.attach(actor, ref, history=False)
            assert [row.text for row in result.pending] == texts
    assert len(reads) == 1 and 4 <= len(commits) < 15


@pytest.mark.asyncio
@pytest.mark.parametrize('change', ['edit', 'delete', 'owner', 'cancel', 'lock', 'slow'])
async def test_contended_viewer_rechecks_after_reservation(tmp_path, monkeypatch, change):
    from contextlib import contextmanager
    from dataclasses import replace
    from gateway.session_contract import SessionActor
    from persistence.core.errors import AuthorityRefusal
    from tests.fixtures.storage_holder import raw_holder
    from tests.fixtures.storage_seed import seed_messages, seed_session

    authority, caps, ref, target = await _local_session(tmp_path, monkeypatch)
    actor = SessionActor('owner', 'fixture', caps, 'viewer')
    db = authority.persistence
    live = authority.sessions[ref.session_id]
    seed_session(db, 'elsewhere', 'cli')
    seed_messages(db, target, {'role': 'assistant', 'content': 'original'})
    listing, check = db.admissions.list, db.admissions.resume_check
    if change == 'slow':
        repo = type(db.admissions)
        rows = repo._resume_rows
        calls = []

        def paused(*args):
            result = rows(*args)
            calls.append(1)
            if len(calls) == 5:
                # The target-specific read itself can outlast the budget. A
                # different writer must still commit before this read returns.
                from contextlib import closing
                import sqlite3
                with closing(sqlite3.connect(raw_holder(db).db_path, timeout=1)) as other:
                    other.execute("UPDATE sessions SET title='committed' WHERE id='elsewhere'")
                    other.commit()
                raced.append(True)
            return result

        monkeypatch.setattr(repo, '_resume_rows', staticmethod(paused))
    loop = asyncio.get_running_loop()
    entered, release, closed = asyncio.Event(), threading.Event(), threading.Event()
    raced = []

    def churn():
        db.sessions.update_system_prompt('elsewhere', str(time.monotonic_ns()))

    def pending(**kwargs):
        rows = listing(**kwargs)
        if not raced:
            churn()
        return rows

    @contextmanager
    def contended(**kwargs):
        with check(**kwargs) as proof:
            if raced:
                yield proof
                return
            assert proof is not None
            churn()

            def refresh():
                result = proof.refresh()
                churn()
                return result

            def reserve(offer, released):
                raced.append(True)
                if change == 'cancel':
                    loop.call_soon_threadsafe(entered.set)
                    assert release.wait(5)
                if change == 'lock':
                    with live.event_stream.lock:
                        proof.reserve(offer, released)
                    return

                def delay(reader):
                    def late():
                        # Delay the reader's return until the reservation
                        # expires and a different transaction commits.
                        ok = reader()
                        statement = {
                            'edit': "UPDATE messages SET content='edited' WHERE session_id=?",
                            'delete': 'DELETE FROM messages WHERE session_id=?',
                            'owner': "UPDATE sessions SET user_id='other' WHERE id=?",
                        }[change]
                        raw_holder(db)._execute_write(lambda conn: conn.execute(statement, (target,)))
                        return ok
                    offer(late)

                proof.reserve(delay, released)

            yield replace(proof, refresh=refresh, reserve=proof.reserve if change == 'slow' else reserve)
        closed.set()

    monkeypatch.setattr(db.admissions, 'list', pending)
    monkeypatch.setattr(db.admissions, 'resume_check', contended)
    work = asyncio.create_task(authority.attach(actor, ref))
    async with asyncio.timeout(5):
        if change == 'cancel':
            try:
                await entered.wait()
                work.cancel()
                await asyncio.sleep(0)
                assert not closed.is_set() and not work.done()
            finally:
                release.set()
            with pytest.raises(asyncio.CancelledError):
                await work
            assert not live.subscribers
        elif change == 'owner':
            with pytest.raises(AuthorityRefusal, match='storage_unavailable'):
                await work
            assert not live.subscribers
        else:
            snapshot = await work
            expected = {'delete': [], 'edit': ['edited'], 'lock': ['original'], 'slow': ['original']}
            assert [row['content'] for row in snapshot.history] == expected[change]
        assert await asyncio.to_thread(closed.wait, 2)
        await asyncio.to_thread(churn)  # rollback released the writer
        assert len(raced) == 1


@pytest.mark.asyncio
async def test_cold_resume_survives_unrelated_commits_during_every_read(tmp_path, monkeypatch):
    from gateway import session_local_recovery as recovery
    from tests.gateway.test_session_list_deep_limit import _native

    store, client = await _native(tmp_path, monkeypatch, 2)
    db = store.persistence
    restores, views = [], []
    prepare, listing = recovery.prepare_local_session, db.admissions.list

    def churn(attempts):
        attempts.append(1)
        if len(attempts) <= 8:
            db.sessions.update_system_prompt('chat0001', f'write-{len(restores)}-{len(views)}')

    def restoring(*args, **kwargs):
        item = prepare(*args, **kwargs)
        churn(restores)
        return item

    def pending(**kwargs):
        rows = listing(**kwargs)
        if kwargs['session_id'] == 'chat0000':
            churn(views)
        return rows

    monkeypatch.setattr(recovery, 'prepare_local_session', restoring)
    monkeypatch.setattr(db.admissions, 'list', pending)
    try:
        result = await client.dispatch({'id': 1, 'method': 'session.resume', 'params': {'session_id': 'chat0000'}})
        assert [m['content'] for m in result['result']['messages']] == ['chat0000 question', 'chat0000 answer']
        assert 1 <= len(restores) <= 3 and 1 <= len(views) <= 2, (len(restores), len(views))
    finally:
        await client.close()
        store.close_all_db_handles()


@pytest.mark.asyncio
@pytest.mark.parametrize('change', ['append', 'metadata', 'pending', 'ownership', 'stored_owner', 'retire'])
async def test_viewer_rechecks_late_changes_after_unrelated_churn(tmp_path, monkeypatch, change):
    from contextlib import contextmanager
    from gateway.session_contract import SessionActor
    from persistence.core.errors import AuthorityRefusal
    from tests.fixtures.storage_holder import raw_holder
    from tests.fixtures.storage_seed import seed_messages, seed_session

    authority, caps, ref, target = await _local_session(tmp_path, monkeypatch)
    actor = SessionActor('owner', 'fixture', caps, 'viewer')
    db = authority.persistence
    live = authority.sessions[ref.session_id]
    seed_session(db, 'elsewhere', 'cli')
    seed_messages(db, target, {'role': 'assistant', 'content': 'original'})
    listing, check = db.admissions.list, db.admissions.resume_check
    owner = threading.get_ident()
    reads, raced = [], []

    def pending(**kwargs):
        rows = listing(**kwargs)
        reads.append(1)
        if len(reads) <= 2:
            db.sessions.update_system_prompt('elsewhere', str(len(reads)))
        return rows

    @contextmanager
    def race(**kwargs):
        assert threading.get_ident() != owner
        with check(**kwargs) as proof:
            if not raced:
                assert proof is not None and proof.unchanged()
                raced.append(len(reads))
                if change == 'append':
                    seed_messages(db, target, {'role': 'assistant', 'content': 'late'})
                elif change == 'metadata':
                    raw_holder(db)._execute_write(lambda conn: conn.execute(
                        "UPDATE messages SET finish_reason='stop' WHERE session_id=?", (target,)))
                elif change == 'pending':
                    db.admissions.admit(epoch=authority.epoch, principal_id=actor.subject, session_id=ref.session_id,
                                        request_id='late', payload={'text': 'late'})
                elif change == 'ownership':
                    live.source.user_id = 'another'
                elif change == 'stored_owner':
                    raw_holder(db)._execute_write(lambda conn: conn.execute(
                        "UPDATE sessions SET user_id='another' WHERE id=?", (target,)))
                else:
                    authority.retired = True
            yield proof

    monkeypatch.setattr(db.admissions, 'list', pending)
    monkeypatch.setattr(db.admissions, 'resume_check', race)
    refusals = {'ownership': 'permission_denied', 'retire': 'runtime_retired', 'stored_owner': 'storage_unavailable'}
    if change in refusals:
        with pytest.raises(AuthorityRefusal) as exc:
            await authority.attach(actor, ref)
        assert exc.value.reason == refusals[change]
        assert not live.subscribers
    else:
        snapshot = await authority.attach(actor, ref)
        if change == 'append':
            assert [row['content'] for row in snapshot.history] == ['original', 'late']
        elif change == 'metadata':
            assert snapshot.history[0].get('finish_reason') == 'stop'
        else:
            assert [row.text for row in snapshot.pending] == ['late']
        assert len(reads) > raced[0]  # a relevant change still forces a new projection
    assert raced == [1]  # the unrelated write alone no longer did


@pytest.mark.asyncio
@pytest.mark.parametrize('change', ['epoch', 'receipt', 'trash', 'compression', 'pending', 'trigger'])
async def test_local_resume_proof_rejects_commits_outside_the_handle(tmp_path, monkeypatch, change):
    from tests.fixtures.storage_holder import raw_holder
    from tests.fixtures.storage_seed import seed_session
    from tests.gateway.test_local_resume_compression_child import _compress

    authority, _, ref, target = await _local_session(tmp_path, monkeypatch)
    db = authority.persistence
    sid = ref.session_id
    holder = raw_holder(db)
    seed_session(db, 'elsewhere', 'cli')
    if change == 'compression':
        live = authority.sessions[sid]
        authority.runner.session_store._record_gateway_session_peer(target, live.route, live.source)
    if change == 'pending':
        pending, _ = db.admissions.admit(epoch=authority.epoch, session_id=sid, principal_id='owner',
                                         request_id='input', payload={'text': 'pending'})

    def probe():
        with db.messages.read_snapshot() as consistent:
            token = db.admissions.resume_token(session_id=sid)
            assert consistent() and token is not None
        with db.admissions.resume_check(session_id=sid, token=token) as proof:
            assert proof is not None and proof.unchanged()
            db.sessions.update_system_prompt('elsewhere', 'another commit')
            assert not proof.unchanged() and proof.refresh() and proof.unchanged()
            if change == 'epoch':
                db.runtime.begin_epoch(instance_id='new-owner')
            elif change == 'receipt':
                holder._execute_write(lambda conn: conn.execute(
                    "UPDATE state_meta SET value=json_set(value,'$.principal_id','another') WHERE key=?",
                    ('gateway.local_policy.v1:' + sid,)))
            elif change == 'trash':
                holder._execute_write(lambda conn: conn.execute(
                    "INSERT INTO state_meta(key,value) VALUES(?, '1')", ('gateway.trash.v1.' + sid,)))
            elif change == 'compression':
                _compress(db, target, 'new-tip', 'local')
            elif change == 'pending':
                db.admissions.cancel(epoch=authority.epoch, admission_id=pending.admission_id)
            else:
                holder._execute_write(lambda conn: conn.execute('DROP TRIGGER messages_resume_revision_update'))
            assert not proof.unchanged() and not proof.refresh()
        if change in ('compression', 'trigger', 'trash'):
            with db.messages.read_snapshot():
                assert db.admissions.resume_token(session_id=sid) is None

    await asyncio.to_thread(probe)


@pytest.mark.asyncio
async def test_compressed_resume_progress_under_unrelated_writes(tmp_path, monkeypatch):
    from tests.fixtures.storage_seed import seed_session
    from tests.gateway.test_local_resume_compression_child import _compressed, _resume

    compressed = await _compressed(tmp_path, monkeypatch)
    authority = compressed.warm
    db = authority.persistence
    seed_session(db, 'elsewhere', 'cli')
    assert (await _resume(authority, 'owner', 'child-2'))['result']['session_id'] == compressed.owner
    token = db.admissions.resume_token
    reads = []

    def contended(**kwargs):
        result = token(**kwargs)
        reads.append(result is not None)
        if len(reads) <= 16:
            db.sessions.update_system_prompt('elsewhere', str(len(reads)))
        return result

    monkeypatch.setattr(db.admissions, 'resume_token', contended)
    started = time.monotonic()
    async with asyncio.timeout(5):
        reply = await _resume(authority, 'owner', 'child-2')
    print('compressed resume', len(reads), 'reads', sum(reads), 'proofs', time.monotonic() - started, 'seconds')
    assert reply['result']['session_id'] == compressed.owner
    assert [m['content'] for m in reply['result']['messages']] == ['retained', 'history']
    assert 1 <= len(reads) <= 3 and all(reads)


@pytest.mark.asyncio
@pytest.mark.parametrize('change', ['ancestor', 'tip', 'owner', 'winner', 'trigger'])
async def test_compressed_resume_rejects_stale_lineage(tmp_path, monkeypatch, change):
    from tests.fixtures.storage_holder import raw_holder
    from tests.fixtures.storage_seed import seed_messages, seed_session
    from tests.gateway.test_local_resume_compression_child import _compressed

    compressed = await _compressed(tmp_path, monkeypatch)
    db = compressed.warm.persistence
    sid = compressed.owner
    holder = raw_holder(db)

    def probe():
        with db.messages.read_snapshot() as consistent:
            token = db.admissions.resume_token(session_id=sid, include_lineage=True)
            assert consistent() and token is not None
        with db.admissions.resume_check(session_id=sid, token=token) as proof:
            assert proof is not None and proof.unchanged()
            if change == 'ancestor':
                holder._execute_write(lambda conn: conn.execute(
                    "UPDATE messages SET finish_reason='stop' WHERE session_id='child-1'"))
            elif change == 'tip':
                seed_messages(db, 'child-2', {'role': 'assistant', 'content': 'new'})
            elif change == 'owner':
                holder._execute_write(lambda conn: conn.execute(
                    "UPDATE sessions SET user_id='another' WHERE id='child-2'"))
            elif change == 'winner':
                seed_session(db, 'competitor', 'local', parent_session_id='child-1', end_reason='compression')
            else:
                holder._execute_write(lambda conn: conn.execute('DROP TRIGGER messages_listing_revision_replace_insert'))
            assert not proof.unchanged() and not proof.refresh()

    await asyncio.to_thread(probe)


@pytest.mark.asyncio
async def test_plain_append_keeps_prepared_history_incremental(tmp_path, monkeypatch):
    from gateway.session_local_recovery import prepare_history, local_history
    from tests.fixtures.storage_seed import seed_messages

    authority, _, ref, target = await _local_session(tmp_path, monkeypatch)
    seed_messages(authority.persistence, target, {'role': 'user', 'content': 'first'})
    prepared = await prepare_history(authority, ref)
    seed_messages(authority.persistence, target, {'role': 'assistant', 'content': 'next'})
    rows = await asyncio.to_thread(local_history, authority, ref, prepared)
    assert [row['content'] for row in rows] == ['first', 'next']


@pytest.mark.asyncio
@pytest.mark.parametrize('operation', ['restore', 'attach'])
async def test_viewer_cancel_joins_refresh_and_releases_lease(tmp_path, monkeypatch, operation):
    from contextlib import contextmanager
    from gateway import session_local_recovery as recovery
    from gateway.session_contract import SessionActor
    from tests.fixtures.storage_seed import seed_session
    from tests.gateway.fixtures.loop_health import heartbeat_during

    authority, caps, ref, _ = await _local_session(tmp_path, monkeypatch)
    db = authority.persistence
    live = authority.sessions[ref.session_id]
    seed_session(db, 'elsewhere', 'cli')
    actor = SessionActor('owner', 'fixture', caps, 'viewer')
    loop, owner = asyncio.get_running_loop(), threading.get_ident()
    entered = asyncio.Event()
    release, closed = threading.Event(), threading.Event()
    check, rows = db.admissions.resume_check, db.admissions._resume_rows
    leases, closers = [], []
    target, name = ((recovery, 'prepare_local_session') if operation == 'restore' else (db.admissions, 'list'))
    original = getattr(target, name)
    writes = []

    def churn(*args, **kwargs):
        result = original(*args, **kwargs)
        writes.append(True)
        db.sessions.update_system_prompt('elsewhere', str(len(writes)))
        return result

    @contextmanager
    def late(**kwargs):
        with check(**kwargs) as proof:
            assert proof is not None
            leases.append(proof)
            db.sessions.update_system_prompt('elsewhere', 'after the worker read')
            yield proof
        closers.append(threading.get_ident())
        closed.set()

    def held(*args):
        result = rows(*args)
        if leases:
            assert threading.get_ident() != owner
            loop.call_soon_threadsafe(entered.set)
            assert release.wait(10)
        return result

    monkeypatch.setattr(target, name, churn)
    monkeypatch.setattr(db.admissions, 'resume_check', late)
    monkeypatch.setattr(db.admissions, '_resume_rows', held)
    work = asyncio.create_task(recovery.arestore_local_session(authority, ref.session_id, viewer=True)
                               if operation == 'restore' else authority.attach(actor, ref))
    try:
        await asyncio.wait_for(entered.wait(), 5)
        assert len(writes) == 1
        assert not authority._local_restore_gate.locked()
        await heartbeat_during(work)
        work.cancel()
        await asyncio.sleep(0)
        assert not closed.is_set()
    finally:
        release.set()
    with pytest.raises(asyncio.CancelledError):
        await asyncio.wait_for(work, 5)
    assert await asyncio.to_thread(closed.wait, 5)
    assert owner not in closers and len(closers) == 1
    assert not live.subscribers and not leases[0].unchanged()


@pytest.mark.asyncio
@pytest.mark.parametrize('texts', [('p' * 70000,), ('first', 'second')], ids=['large', 'multiple'])
async def test_resume_with_pending_inputs_under_unrelated_churn(tmp_path, monkeypatch, texts):
    from gateway.session_contract import SessionActor
    from tests.fixtures.storage_seed import seed_session

    authority, caps, ref, _ = await _local_session(tmp_path, monkeypatch)
    db = authority.persistence
    actor = SessionActor('owner', 'fixture', caps, 'viewer')
    seed_session(db, 'elsewhere', 'cli')
    for index, text in enumerate(texts):
        db.admissions.admit(epoch=authority.epoch, principal_id=actor.subject, session_id=ref.session_id,
                            request_id=f'pending-{index}', payload={'text': text})
    listing, views = db.admissions.list, []

    def pending(**kwargs):
        rows = listing(**kwargs)
        views.append(1)
        if len(views) <= 4:
            db.sessions.update_system_prompt('elsewhere', str(len(views)))
        return rows

    monkeypatch.setattr(db.admissions, 'list', pending)
    snapshot = await authority.attach(actor, ref, history=False)
    assert tuple(row.text for row in snapshot.pending) == texts
    assert len(views) <= 2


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
    from gateway import session_local_recovery as recovery, session_runtime_workers as workers

    authority, caps, ref, _ = await _local_session(tmp_path, monkeypatch)
    viewers = [SessionActor('owner', 'fixture', caps, f'sock{i}') for i in range(4)]
    admissions = authority.persistence.admissions
    listing = admissions.list
    calls = []
    entered, release = threading.Event(), threading.Event()
    ready = asyncio.Barrier(len(viewers))
    target = recovery.atranscript_target
    retry = workers.generation_retry
    retrying = asyncio.Barrier(len(viewers) - 1)

    async def together(*args):
        result = await target(*args)
        await ready.wait()
        return result

    async def overlap_retries(delay):
        result = await retry(delay)
        if delay and release.is_set():
            # Each viewer owns its own lease. Synchronize the surviving viewers
            # after validation: only overlapping reads are meant to be shared.
            await asyncio.wait_for(retrying.wait(), 5)
        return result

    def held(**kw):
        result = listing(**kw)
        calls.append(kw['session_id'])
        entered.set()
        assert release.wait(10)
        return result

    monkeypatch.setattr(recovery, 'atranscript_target', together)
    monkeypatch.setattr(workers, 'generation_retry', overlap_retries)
    monkeypatch.setattr(admissions, 'list', held)
    tasks = [asyncio.create_task(authority.attach(actor, ref, history=False)) for actor in viewers]
    try:
        assert await asyncio.to_thread(entered.wait, 5)
        if changed:
            # An unrelated generation bump is no longer a reason to discard
            # the shared read. Change the actual FIFO the viewers must see.
            await asyncio.to_thread(admissions.admit, epoch=authority.epoch, principal_id='owner',
                                    session_id=ref.session_id, request_id='late', payload={'text': 'late'})
        tasks[0].cancel()
    finally:
        release.set()
    results = await asyncio.gather(*tasks, return_exceptions=True)
    assert isinstance(results[0], asyncio.CancelledError)
    assert len({snapshot.subscription_id for snapshot in results[1:]}) == 3
    for snapshot in results[1:]:
        assert [r.text for r in snapshot.pending] == (['late'] if changed else [])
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
