import asyncio
import threading
from contextlib import AsyncExitStack

import pytest

from tests.fixtures.storage_holder import admission_store_operation, raw_holder
from tests.gateway.fixtures.loop_health import heartbeat_during, held_lock
from tests.gateway.test_session_subagent_finished_roster import _two_chats


@pytest.mark.asyncio
@pytest.mark.parametrize('action', ['attach', 'carried_pending'])
async def test_session_stream_wait_keeps_loop_responsive(tmp_path, monkeypatch, action):
    async with _two_chats(tmp_path, monkeypatch) as (connection, authority, ref, _, _, _):
        stream = authority.sessions[ref.session_id].event_stream
        await authority.attach(connection.actor, ref, history=False)
        epoch, sequence = stream.watermark()
        if action == 'attach':
            operation = authority.attach(connection.actor, ref, history=False)
        else:
            operation = authority.publish_pending(ref)
        async with held_lock(stream.lock) as release:
            work = asyncio.create_task(operation)
            try:
                await heartbeat_during(work)
            finally:
                release.set()
                result = await work
        if action == 'attach':
            assert result.replay_epoch == epoch
        else:
            assert stream.sequence == sequence + 1


@pytest.mark.asyncio
async def test_claim_stamp_wait_keeps_loop_responsive(tmp_path):
    from types import SimpleNamespace

    from gateway.session_authority import LiveSession, SessionAuthority
    from gateway.session_contract import SessionRef
    from tests.fixtures.storage_seed import seed_session
    from tests.gateway.fixtures.storage_handles import storage_handle

    with storage_handle(tmp_path) as store:
        seed_session(store, 's', 'cron')
        authority = SessionAuthority(SimpleNamespace(_draining=False, adapters={}), profile_id='p', instance_id='t',
                                     persistence=store, epoch=store.runtime.begin_epoch(instance_id='t'))
        live = authority.sessions['s'] = LiveSession(SimpleNamespace(platform=None, user_id='u'), 'route')
        ref = SessionRef('p', 's')
        admitted, _ = store.admissions.admit(epoch=authority.epoch, principal_id='u', session_id='s',
                                             request_id='r1', payload={'text': 'test'})
        async with held_lock(live.event_stream.lock) as release:
            work = asyncio.create_task(authority._claim_next(ref, live))
            try:
                await heartbeat_during(work)
            finally:
                release.set()
                claimed, _ = await work
        assert claimed['admission_id'] == admitted.admission_id
        assert authority.executing['s'] == claimed['generation']
        frames = live.event_stream.since(live.event_stream.epoch, 0)['events']
        assert [frame['type'] for frame in frames] == ['message.start', 'session.info']


@pytest.mark.asyncio
@pytest.mark.parametrize('cold', [False, True], ids=['sqlite-read', 'cold-route-lock'])
async def test_session_info_wait_keeps_loop_responsive(tmp_path, monkeypatch, cold):
    async with _two_chats(tmp_path, monkeypatch) as (connection, authority, ref, _, _, _), AsyncExitStack() as leases:
        request = {'id': 1, 'method': 'session.info', 'params': {'session_id': ref.session_id}}
        assert 'result' in await connection.dispatch(request)
        entered = threading.Event()
        if cold:
            authority.sessions.pop(ref.session_id)
            lock = authority.runner.session_store._lock
        else:
            holder = raw_holder(authority.persistence)
            # Lease every available reader: a checkout miss alone can still pick up a recycled WAL reader.
            while leases.enter_context(holder._read_ctx(pooled_only=True)) is not None:
                pass
            wait_for_reader_or_writer = holder._wait_for_reader_or_lock_writer

            def trace_wait():
                entered.set()
                return wait_for_reader_or_writer()

            monkeypatch.setattr(holder, '_wait_for_reader_or_lock_writer', trace_wait)
            lock = holder._lock
        async with held_lock(lock) as release:
            work = asyncio.create_task(connection.dispatch(request))
            try:
                await heartbeat_during(work)
                if not cold:
                    assert entered.is_set(), 'session.info did not reach the SQLite lock wait'
            finally:
                release.set()
                result = await work
        assert result['result']['source'] == 'tui'
        assert result['result']['started_at'] is not None


def _hold_pending_read(monkeypatch, predicate):
    read = admission_store_operation('list_session_admissions')
    entered, release = threading.Event(), threading.Event()

    def pause(*args, **kwargs):
        rows = read(*args, **kwargs)
        if not entered.is_set() and predicate(rows):
            entered.set()
            assert release.wait(5)
        return rows

    monkeypatch.setattr('persistence.sqlite.authority._admission_store.list_session_admissions', pause)
    return entered, release


@pytest.mark.asyncio
@pytest.mark.parametrize('operation', ['attach', 'pending'])
async def test_late_admission_is_not_hidden_by_prepared_snapshot(tmp_path, monkeypatch, operation):
    async with _two_chats(tmp_path, monkeypatch) as (connection, authority, ref, _, _, _):
        live = authority.sessions[ref.session_id]
        entered, release = _hold_pending_read(monkeypatch, lambda rows: not rows)
        epoch, sequence = live.event_stream.watermark()
        work = asyncio.create_task(authority.attach(connection.actor, ref, history=False) if operation == 'attach'
                                   else authority.publish_pending(ref))
        try:
            assert await asyncio.to_thread(entered.wait, 3)
            row, _ = await asyncio.to_thread(authority.persistence.admissions.admit, epoch=authority.epoch,
                                             principal_id=connection.actor.subject, session_id=ref.session_id,
                                             request_id='late', payload={'text': 'late to the snapshot'})
        finally:
            release.set()
            snapshot = await work
        if operation == 'attach':
            pending = [item.admission_id for item in snapshot.pending]
        else:
            event, = live.event_stream.since(epoch, sequence)['events']
            pending = [item['admission_id'] for item in event['payload']['pending']]
        assert pending == [row.admission_id]


@pytest.mark.asyncio
@pytest.mark.parametrize('ending', ['stamp', 'cancel', 'retire', 'retire-resumed'])
async def test_committed_claim_is_hidden_until_start_or_returned(tmp_path, monkeypatch, ending):
    from gateway.config import Platform
    from persistence.core.errors import AuthorityRefusal

    async with _two_chats(tmp_path, monkeypatch) as (connection, authority, ref, _, _, _):
        live = authority.sessions[ref.session_id]
        monkeypatch.setattr(live.source, 'platform', Platform.TELEGRAM)
        store = authority.persistence
        row, _ = store.admissions.admit(epoch=authority.epoch, principal_id=connection.actor.subject,
                                        session_id=ref.session_id, request_id='head', payload={'text': 'queued'})
        checkpoint = {'prompts': [], 'checkpoint': 'test-value'}
        if ending == 'retire-resumed':
            started = store.admissions.claim(epoch=authority.epoch, session_id=ref.session_id)
            store.admissions.hand_off(epoch=authority.epoch, admission_id=row.admission_id,
                                      generation=started.generation, record=checkpoint)
        entered, release = _hold_pending_read(monkeypatch, lambda rows: any(item['status'] == 'started' for item in rows))
        work = asyncio.create_task(authority._claim_next(ref, live))
        try:
            assert await asyncio.to_thread(entered.wait, 3)
            if ending == 'stamp':
                from gateway.session_live_listing import live_entries
                entry = next(row for row in await live_entries(authority, connection.actor)
                             if row.session_id == ref.session_id)
                assert entry.handle.execution_state == 'idle'
                snapshot = await authority.attach(connection.actor, ref, history=False)
                assert snapshot.handle.execution_state == 'idle'
                assert [(r.admission_id, r.status) for r in snapshot.pending] == [(row.admission_id, 'queued')]
                assert not live.event_stream.execution
            elif ending == 'cancel':
                work.cancel()
                await asyncio.sleep(0)
                assert not work.done()
            else:
                authority.retiring = True
        finally:
            release.set()
            if ending == 'cancel':
                with pytest.raises(asyncio.CancelledError):
                    await work
            elif ending.startswith('retire'):
                with pytest.raises(AuthorityRefusal, match='runtime_draining'):
                    await work
            else:
                await work
        state = store.admissions.get(admission_id=row.admission_id).status
        assert state == ('started' if ending == 'stamp' else 'queued')
        if ending == 'retire-resumed':
            assert store.admissions.resume_record(admission_id=row.admission_id) == checkpoint
        frames = live.event_stream.since(live.event_stream.epoch, 0)['events']
        assert [e['type'] for e in frames] == (['message.start', 'session.info'] if ending == 'stamp' else [])


@pytest.mark.asyncio
async def test_classic_turn_taking_route_during_stamp_defers_claim(tmp_path, monkeypatch):
    from gateway.config import Platform

    async with _two_chats(tmp_path, monkeypatch) as (connection, authority, ref, _, _, _):
        live = authority.sessions[ref.session_id]
        monkeypatch.setattr(live.source, 'platform', Platform.TELEGRAM)
        store = authority.persistence
        row, _ = store.admissions.admit(epoch=authority.epoch, principal_id=connection.actor.subject,
                                        session_id=ref.session_id, request_id='head', payload={'text': 'queued'})
        entered, release = _hold_pending_read(monkeypatch, lambda rows: any(item['status'] == 'started' for item in rows))
        work = asyncio.create_task(authority._claim_next(ref, live))
        try:
            assert await asyncio.to_thread(entered.wait, 3)
            monkeypatch.setattr(authority.runner, '_is_session_running', lambda route: route == live.route)
        finally:
            release.set()
            result, _ = await work
        assert result in (False, 'classic_busy')
        assert store.admissions.get(admission_id=row.admission_id).status == 'queued'
        assert not live.event_stream.execution
        assert ref.session_id not in authority.executing


@pytest.mark.asyncio
async def test_listing_read_during_returned_claim_never_reports_a_start(tmp_path, monkeypatch):
    from gateway import session_live_listing
    from gateway.config import Platform

    async with _two_chats(tmp_path, monkeypatch) as (connection, authority, ref, _, _, _):
        live = authority.sessions[ref.session_id]
        monkeypatch.setattr(live.source, 'platform', Platform.TELEGRAM)
        store = authority.persistence
        row, _ = store.admissions.admit(epoch=authority.epoch, principal_id=connection.actor.subject,
                                        session_id=ref.session_id, request_id='head', payload={'text': 'queued'})
        entered, release = _hold_pending_read(monkeypatch, lambda rows: any(item['status'] == 'started' for item in rows))
        read, publish = threading.Event(), threading.Event()
        facts = session_live_listing._store_facts

        def pause(*args):
            result = facts(*args)
            read.set()
            assert publish.wait(5)
            return result

        monkeypatch.setattr(session_live_listing, '_store_facts', pause)
        work = asyncio.create_task(authority._claim_next(ref, live))
        try:
            assert await asyncio.to_thread(entered.wait, 3)
            listing = asyncio.create_task(session_live_listing.live_entries(authority, connection.actor))
            assert await asyncio.to_thread(read.wait, 3)
            work.cancel()
            release.set()
            with pytest.raises(asyncio.CancelledError):
                await work
        finally:
            release.set()
            publish.set()
        entry = next(item for item in await listing if item.session_id == ref.session_id)
        assert entry.handle.execution_state == 'idle'
        assert entry.handle.execution_generation == store.sessions.get(ref.session_id).runtime_generation
        assert [(r['admission_id'], r['status']) for r in entry.pending] == [(row.admission_id, 'queued')]


@pytest.mark.asyncio
async def test_head_refusal_does_not_repeat_a_concurrent_cancellation(tmp_path, monkeypatch):
    from tests.gateway.test_session_authority_cancel_settlement import ACTOR, REF, _authority, _submit

    db, authority = _authority(tmp_path, monkeypatch)
    with db:
        monkeypatch.setattr(authority, '_schedule', lambda ref: None)
        receipt = await _submit(authority, 'queued')
        stream = authority.sessions[REF.session_id].event_stream
        epoch, sequence = stream.watermark()
        get = admission_store_operation('get_session_admission')
        entered, release = threading.Event(), threading.Event()

        def pause(*args, **kwargs):
            row = get(*args, **kwargs)
            if not entered.is_set():
                entered.set()
                assert release.wait(5)
            return row

        monkeypatch.setattr('persistence.sqlite.authority._admission_store.get_session_admission', pause)
        work = asyncio.create_task(authority._refuse_head(REF, receipt.admission_id, 'admission_conflict'))
        try:
            assert await asyncio.to_thread(entered.wait, 3)
            await authority.cancel_queued(ACTOR, REF, receipt.admission_id)
        finally:
            release.set()
            await work
        frames = stream.since(epoch, sequence)['events']
        assert [e['payload']['admission_id'] for e in frames if e['type'] == 'message.complete'] == [receipt.admission_id]


@pytest.mark.asyncio
@pytest.mark.parametrize('returned', [False, True])
async def test_prompt_cancel_racing_unpublished_claim(tmp_path, monkeypatch, returned):
    from gateway.config import Platform

    async with _two_chats(tmp_path, monkeypatch) as (connection, authority, ref, _, _, _):
        live = authority.sessions[ref.session_id]
        monkeypatch.setattr(live.source, 'platform', Platform.TELEGRAM)
        monkeypatch.setattr(authority, '_schedule', lambda ref: None)
        store = authority.persistence
        row, _ = store.admissions.admit(epoch=authority.epoch, principal_id=connection.actor.subject,
                                        session_id=ref.session_id, request_id='head', payload={'text': 'queued'})
        entered, release = _hold_pending_read(monkeypatch, lambda rows: any(item['status'] == 'started' for item in rows))
        attempted = asyncio.Event()
        commit = authority._commit_cancel

        async def cancel(*args):
            try:
                return await commit(*args)
            finally:
                attempted.set()

        monkeypatch.setattr(authority, '_commit_cancel', cancel)
        work = asyncio.create_task(authority._claim_next(ref, live))
        try:
            assert await asyncio.to_thread(entered.wait, 3)
            request = asyncio.create_task(connection.cancel(ref, {'admission_id': row.admission_id}))
            await asyncio.wait_for(attempted.wait(), 3)
            if returned:
                work.cancel()
        finally:
            release.set()
            if returned:
                with pytest.raises(asyncio.CancelledError):
                    await work
            else:
                await work
        result = await asyncio.wait_for(request, 3)
        if returned:
            assert result['outcome'] == 'cancelled'
        else:
            assert authority.pending_stops[ref.session_id] == result['execution_generation']


@pytest.mark.asyncio
@pytest.mark.parametrize('blocked', ['stream', 'ledger'])
async def test_cancel_initial_receipt_keeps_loop_responsive(tmp_path, monkeypatch, blocked):
    from tests.fixtures.storage_holder import raw_holder
    from tests.gateway.test_session_authority_cancel_settlement import ACTOR, REF, _authority, _submit

    db, authority = _authority(tmp_path, monkeypatch)
    with db:
        monkeypatch.setattr(authority, '_schedule', lambda ref: None)
        receipt = await _submit(authority, 'queued')
        lock = authority.sessions[REF.session_id].event_stream.lock
        if blocked == 'ledger':
            holder = raw_holder(db)
            monkeypatch.setattr(holder, '_checkout_read_conn', lambda: None)
            lock = holder._lock
        async with held_lock(lock) as release:
            work = asyncio.create_task(authority.cancel_queued(ACTOR, REF, receipt.admission_id))
            try:
                await heartbeat_during(work)
            finally:
                release.set()
                result = await work
        assert result.outcome == 'cancelled'


@pytest.mark.asyncio
@pytest.mark.parametrize('operation', ['projection', 'stop'])
async def test_api_run_during_unpublished_claim(api, owner, monkeypatch, operation):
    from gateway.platforms.api_server_authority_runs import run_projection, stop_run
    from gateway.session_api_turn import admit_api_turn

    owner.runner._cached_agent_for = lambda route: None
    _, ref, row = admit_api_turn(api, session_id='api', request_id='run_test', user_message='hello',
                                 conversation_history=[])
    live = owner.sessions[ref.session_id]
    entered, release = _hold_pending_read(monkeypatch, lambda rows: any(item['status'] == 'started' for item in rows))
    work = asyncio.create_task(owner._claim_next(ref, live))
    try:
        assert await asyncio.to_thread(entered.wait, 3)
        if operation == 'projection':
            projected = run_projection(api, row['request_id'])
            assert projected['status'] == 'queued'
            assert projected['execution_generation'] is None
        else:
            stop = asyncio.create_task(stop_run(api, row['request_id']))
            await asyncio.wait({stop}, timeout=0.1)
    finally:
        release.set()
        claimed, _ = await work
    if operation == 'stop':
        assert (await asyncio.wait_for(stop, 3))['status'] == 'stopping'
        assert owner.pending_stops[ref.session_id] == claimed['generation']


@pytest.mark.asyncio
@pytest.mark.parametrize('returned', [False, True])
async def test_messaging_stop_during_unpublished_claim(tmp_path, monkeypatch, returned):
    from persistence_assembly import close_stores_under
    from tests.gateway.test_native_admission_arrival_order import X, _held_owner

    authority, _, capture, admit, route = await _held_owner(tmp_path, monkeypatch)
    capture.set()
    try:
        receipt = await admit(X, 'x0-text')
        live = authority.sessions[receipt.ref.session_id]
        entered, release = _hold_pending_read(monkeypatch, lambda rows: any(item['status'] == 'started' for item in rows))
        work = asyncio.create_task(authority._claim_next(receipt.ref, live))
        try:
            assert await asyncio.to_thread(entered.wait, 3)
            stop = asyncio.create_task(authority.runner._hm_stop_owner_turn(route(X)))
            await asyncio.wait({stop}, timeout=0.1)
            if returned:
                work.cancel()
        finally:
            release.set()
            if returned:
                with pytest.raises(asyncio.CancelledError):
                    await work
            else:
                claimed, _ = await work
        await asyncio.wait_for(stop, 3)
        if returned:
            assert authority.persistence.admissions.get(admission_id=receipt.admission_id).outcome == 'cancelled'
        else:
            assert authority.pending_stops[receipt.ref.session_id] == claimed['generation']
    finally:
        close_stores_under(authority.persistence.scope.profile_dir)


def test_hosted_status_during_unpublished_claim(hosted_owner, monkeypatch):
    from gateway.session_authority import admission_row
    from gateway.session_hosted_rpc import HostedRoomAuthorityRPC
    from persistence.gateway.hosted_rooms import HostedTaskIdentity

    authority, loop, principal, _ = hosted_owner
    rpc = HostedRoomAuthorityRPC(authority, loop, room_id='room', member_id='member', profile='default',
                                 principal=principal, authorize=lambda *args: True)
    coords = dict(profile='default', source='bot_room')
    sid = rpc.create(**coords, title='Group: room')['session_id']
    rpc.submit(**coords, session_id=sid, prompt='input', task=HostedTaskIdentity('room', 'task', 'thread', 'turn'),
               execution_generation=1, on_terminal=lambda receipt: None)
    live = authority.sessions[sid]
    row, = authority.persistence.admissions.list(session_id=sid)
    entered, release = _hold_pending_read(monkeypatch, lambda rows: any(item['status'] == 'started' for item in rows))
    work = asyncio.run_coroutine_threadsafe(
        authority._claim_and_stamp(rpc.ref, live, admission_row(row), authority.persistence), loop)
    try:
        assert entered.wait(3)
        assert rpc.info(**coords, session_id=sid)['status'] == 'queued'
    finally:
        release.set()
        work.result(5)


@pytest.mark.asyncio
async def test_cron_status_during_unpublished_claim(owner, monkeypatch):
    from types import SimpleNamespace

    from gateway import session_cron
    from gateway.session_authority import LiveSession
    from gateway.session_contract import SessionRef
    from tests.fixtures.storage_seed import seed_session

    seed_session(owner.persistence, 's', 'cron')
    ref = SessionRef(owner.profile_id, 's')
    live = owner.sessions['s'] = LiveSession(SimpleNamespace(platform=None, user_id='cron-owner'), 'route')
    row, _ = owner.persistence.admissions.admit(epoch=owner.epoch, principal_id=session_cron.CRON_PRINCIPAL_ID,
                                                session_id='s', request_id='cron:job:fire', payload={'text': ''})
    entered, release = _hold_pending_read(monkeypatch, lambda rows: any(item['status'] == 'started' for item in rows))
    work = asyncio.create_task(owner._claim_next(ref, live))
    try:
        assert await asyncio.to_thread(entered.wait, 3)
        status = await session_cron.operation(owner, 'status', {'session_id': 's', 'admission_id': row.admission_id})
        assert status['status'] == 'queued'
    finally:
        release.set()
        await work


@pytest.mark.asyncio
async def test_cancel_publication_wait_keeps_loop_responsive(tmp_path, monkeypatch):
    from gateway.session_contract import Submission
    from tests.fixtures.storage_holder import raw_holder
    from tests.gateway.test_session_authority_cancel_settlement import ACTOR, REF, _authority

    db, authority = _authority(tmp_path, monkeypatch)
    with db:
        monkeypatch.setattr(authority, '_schedule', lambda ref: None)
        receipt = await authority.submit(ACTOR, Submission('queued', REF, {'text': 'queued'}, 'queue'))
        live = authority.sessions[REF.session_id]
        epoch, sequence = live.event_stream.watermark()
        cancel = admission_store_operation('cancel_session_input')
        committed, proceed = threading.Event(), threading.Event()

        def pause_after_commit(*args, **kwargs):
            row = cancel(*args, **kwargs)
            committed.set()
            assert proceed.wait(5)
            return row

        monkeypatch.setattr('persistence.sqlite.authority._admission_store.cancel_session_input', pause_after_commit)
        work = asyncio.create_task(authority.cancel_queued(ACTOR, REF, receipt.admission_id))
        try:
            assert await asyncio.to_thread(committed.wait, 3)
            holder = raw_holder(db)
            monkeypatch.setattr(holder, '_checkout_read_conn', lambda: None)
            async with held_lock(holder._lock) as release:
                proceed.set()
                try:
                    await heartbeat_during(work)
                finally:
                    release.set()
        finally:
            proceed.set()
            result = await work
        assert result.status == 'terminal'
        frames = live.event_stream.since(epoch, sequence)['events']
        assert [frame['type'] for frame in frames] == ['session.info', 'message.complete']


@pytest.mark.asyncio
@pytest.mark.parametrize('lock_kind', ['sqlite-exclusive', 'backend'])
async def test_snapshot_generation_does_not_wait_on_storage_lock(tmp_path, monkeypatch, lock_kind):
    import sqlite3
    from contextlib import contextmanager
    from tests.fixtures.storage_holder import raw_holder
    from tests.gateway.fixtures.storage_handles import storage_handle

    monkeypatch.setenv('HERMES_HOME', str(tmp_path))
    (tmp_path / 'config.yaml').write_text('database:\n  journal_mode: delete\n')
    path = tmp_path / 'state.db'
    with storage_handle(tmp_path) as store:
        holder = raw_holder(store)
        with holder._read_ctx() as conn:
            assert conn.execute('PRAGMA journal_mode').fetchone()[0] == 'delete'
            busy_timeout = conn.execute('PRAGMA busy_timeout').fetchone()[0]
        before = store.sessions.read_generation()
        tokens = []
        finish = asyncio.Event()

        @contextmanager
        def external_writer():
            with sqlite3.connect(path) as conn:
                conn.execute('BEGIN EXCLUSIVE')
                yield
                conn.rollback()

        async def check_generation():
            tokens.append(store.sessions.read_generation())
            await finish.wait()

        lock = external_writer() if lock_kind == 'sqlite-exclusive' else store._bound_store()._backend._lock
        async with held_lock(lock) as release:
            work = asyncio.create_task(check_generation())
            try:
                await heartbeat_during(work)
                assert tokens and tokens[0] != before
            finally:
                release.set()
                finish.set()
                await work
        with holder._read_ctx() as conn:
            assert conn.execute('PRAGMA busy_timeout').fetchone()[0] == busy_timeout


@pytest.mark.asyncio
async def test_info_classic_projection_wait_keeps_loop_responsive(tmp_path, monkeypatch):
    from gateway.session_authorities import async_owner_scope
    from gateway.session_local_inventory import snapshot_info
    from tests.fixtures.storage_holder import raw_holder

    async with _two_chats(tmp_path, monkeypatch) as (_connection, authority, ref, _, _, _):
        holder = raw_holder(authority.persistence)
        monkeypatch.setattr(holder, '_checkout_read_conn', lambda: None)
        async with async_owner_scope(authority), held_lock(holder._lock) as release:
            work = asyncio.create_task(snapshot_info(authority, ref, reuse=False))
            try:
                await heartbeat_during(work)
            finally:
                release.set()
                info = await work
        assert info['source'] == 'tui'
        assert info['started_at'] is not None
