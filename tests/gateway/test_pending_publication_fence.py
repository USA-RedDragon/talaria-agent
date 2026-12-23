"""Unrelated commits cannot starve submit or claim publication."""
import asyncio
import subprocess
import sys
import threading
from contextlib import contextmanager
from contextvars import ContextVar
from pathlib import Path

import pytest

from tests.gateway.fixtures.loop_health import heartbeat_during
from tests.gateway.test_session_subagent_finished_roster import _two_chats


@pytest.mark.asyncio
@pytest.mark.parametrize('claim', [False, True])
async def test_unrelated_commit_does_not_replay_pending_read(tmp_path, monkeypatch, claim):
    async with _two_chats(tmp_path, monkeypatch) as (connection, authority, ref, other, _, _):
        store = authority.persistence
        live = authority.sessions[ref.session_id]
        head, _ = store.admissions.admit(epoch=authority.epoch, principal_id=connection.actor.subject,
                                         session_id=ref.session_id, request_id='head', payload={'text': 'mine'})
        listing = store.admissions.list
        reads = []

        def concurrent(**kwargs):
            rows = listing(**kwargs)
            if kwargs['session_id'] == ref.session_id and (not claim or any(r.status == 'started' for r in rows)):
                reads.append(1)
                if len(reads) == 1:
                    store.admissions.admit(epoch=authority.epoch, principal_id=connection.actor.subject,
                                           session_id=other.session_id, request_id='other', payload={'text': 'elsewhere'})
            return rows

        monkeypatch.setattr(store.admissions, 'list', concurrent)
        epoch, seq = live.event_stream.watermark()
        if claim:
            claimed, _ = await authority._claim_next(ref, live)
            assert claimed['admission_id'] == head.admission_id
        else:
            await authority.publish_pending(ref)
        events = live.event_stream.since(epoch, seq)['events']
        assert [e['type'] for e in events] == (['message.start'] if claim else []) + ['session.info']
        assert [item['admission_id'] for item in events[-1]['payload']['pending']] == [head.admission_id]
        assert len(reads) == 1


@pytest.mark.asyncio
async def test_claim_rechecks_only_its_token_after_unrelated_late_commits(tmp_path, monkeypatch):
    async with _two_chats(tmp_path, monkeypatch) as (connection, authority, ref, other, _, _):
        repo = authority.persistence.admissions
        live = authority.sessions[ref.session_id]
        head, _ = repo.admit(epoch=authority.epoch, principal_id=connection.actor.subject,
                             session_id=ref.session_id, request_id='head', payload={'text': 'mine'})
        token, check = repo.publication_token, repo.publication_check
        snapshots, checks = [], []
        owner = threading.get_ident()

        def capture(**kwargs):
            snapshots.append(kwargs['session_id'])
            return token(**kwargs)

        @contextmanager
        def race(**kwargs):
            assert threading.get_ident() != owner
            with check(**kwargs) as current:
                checks.append(kwargs['token'])
                if len(checks) == 1:
                    assert current is not None and current.unchanged()
                    for i in range(3):
                        repo.admit(epoch=authority.epoch, principal_id=connection.actor.subject,
                                   session_id=other.session_id, request_id=f'other-{i}',
                                   payload={'text': 'elsewhere'})
                        assert not current.unchanged()
                        assert current.refresh() and current.unchanged()
                yield current

        monkeypatch.setattr(repo, 'publication_token', capture)
        monkeypatch.setattr(repo, 'publication_check', race)
        claimed, _ = await authority._claim_next(ref, live)
        assert claimed['admission_id'] == head.admission_id
        assert len(checks) == 1
        assert snapshots == [ref.session_id]


@pytest.mark.asyncio
async def test_write_after_worker_revalidation_is_seen_before_publication(tmp_path, monkeypatch):
    async with _two_chats(tmp_path, monkeypatch) as (connection, authority, ref, _, _, _):
        store = authority.persistence
        stream = authority.sessions[ref.session_id].event_stream
        check = store.admissions.publication_check
        late = []

        @contextmanager
        def race(**kwargs):
            with check(**kwargs) as current:
                if not late:
                    assert current is not None and current.unchanged()
                    code = '''
import sys
from pathlib import Path
from persistence_assembly import open_persistence, profile_scope
with open_persistence(profile_scope(home=Path(sys.argv[1]))) as store:
    row, _ = store.admissions.admit(epoch=int(sys.argv[2]), principal_id=sys.argv[3],
                                    session_id=sys.argv[4], request_id='late', payload={'text': 'late'})
    print(row.admission_id)
'''
                    proc = subprocess.run([sys.executable, '-c', code, str(store.scope.profile_dir),
                                           str(authority.epoch), connection.actor.subject, ref.session_id],
                                          cwd=Path(__file__).resolve().parents[2], check=True,
                                          stdout=subprocess.PIPE, text=True, timeout=20)
                    late.append(proc.stdout.strip().splitlines()[-1])
                    assert not current.unchanged() and not current.refresh()
                yield current

        monkeypatch.setattr(store.admissions, 'publication_check', race)
        epoch, seq = stream.watermark()
        await authority.publish_pending(ref)
        event, = stream.since(epoch, seq)['events']
        assert late and [r['admission_id'] for r in event['payload']['pending']] == late


@pytest.mark.asyncio
@pytest.mark.parametrize('cancel', [False, True])
async def test_lease_released_on_cancellation_or_publication_error(tmp_path, monkeypatch, cancel):
    async with _two_chats(tmp_path, monkeypatch) as (_, authority, ref, _, _, _):
        repo = authority.persistence.admissions
        check = repo.publication_check
        entered, release, closed = threading.Event(), threading.Event(), threading.Event()
        owner = threading.get_ident()
        closing_threads = []

        @contextmanager
        def pause(**kwargs):
            try:
                with check(**kwargs) as current:
                    assert current is not None
                    entered.set()
                    assert release.wait(5)
                    yield current
            finally:
                closing_threads.append(threading.get_ident())
                closed.set()

        def fail(_ref):
            raise ValueError('publication failed')

        monkeypatch.setattr(repo, 'publication_check', pause)
        monkeypatch.setattr(authority, '_publish_pending', fail)
        work = asyncio.create_task(authority.publish_pending(ref))
        try:
            assert await asyncio.to_thread(entered.wait, 3)
            if cancel:
                work.cancel()
        finally:
            release.set()
        with pytest.raises(asyncio.CancelledError if cancel else ValueError):
            await asyncio.wait_for(work, 5)
        assert await asyncio.to_thread(closed.wait, 3)
        assert owner not in closing_threads


@pytest.mark.asyncio
@pytest.mark.parametrize('action', ['publish', 'change', 'restamp', 'cancel'])
async def test_late_wal_read_does_not_block_publication_loop(tmp_path, monkeypatch, action):
    async with _two_chats(tmp_path, monkeypatch) as (connection, authority, ref, other, _, _):
        repo = authority.persistence.admissions
        live = authority.sessions[ref.session_id]
        stream = live.event_stream
        owner = threading.get_ident()
        entered = asyncio.Event()
        release, closed = threading.Event(), threading.Event()
        loop = asyncio.get_running_loop()
        check, rows = repo.publication_check, repo._publication_rows
        scope = ContextVar('publication-owner', default=None)
        leases, refreshes, owners = [], [], []

        def admit(target, key):
            record, _ = repo.admit(epoch=authority.epoch, principal_id=connection.actor.subject,
                                   session_id=target.session_id, request_id=key, payload={'text': key})
            return record.admission_id

        head = admit(ref, 'head')

        @contextmanager
        def race(**kwargs):
            with check(**kwargs) as current:
                leases.append(current)
                if len(leases) == 1:
                    assert current is not None
                    admit(other, 'late')
                yield current
            if current is leases[0]:
                closed.set()

        def delayed(holder, conn, sid):
            result = rows(holder, conn, sid)
            if not leases or closed.is_set():
                return result
            refreshes.append(conn)
            owners.append(scope.get())
            if len(refreshes) == 1:
                try:
                    assert threading.get_ident() != owner
                    assert stream.lock.acquire(blocking=False)
                    stream.lock.release()
                finally:
                    loop.call_soon_threadsafe(entered.set)
                assert release.wait(5)
            # Force repeated late handoffs after the worker's SELECT. A relevant
            # commit must invalidate it; unrelated commits must reuse this lease.
            if action == 'publish' and len(refreshes) <= 4:
                admit(other, f'churn-{len(refreshes)}')
            return result

        monkeypatch.setattr(repo, 'publication_check', race)
        monkeypatch.setattr(repo, '_publication_rows', delayed)
        epoch, seq = stream.watermark()
        marker = scope.set(ref)
        try:
            work = asyncio.create_task(authority._claim_next(ref, live) if action == 'cancel'
                                       else authority.publish_pending(ref))
        finally:
            scope.reset(marker)
        expected = [head]
        try:
            await asyncio.wait_for(entered.wait(), 3)
            if work.done():
                await work
            if action == 'change':
                expected.append(await asyncio.to_thread(admit, ref, 'after-select'))
            elif action == 'restamp':
                with stream.lock:
                    stream.execution = dict(stream.execution)
            elif action == 'cancel':
                work.cancel()
            await heartbeat_during(work)
            assert not closed.is_set()
        finally:
            release.set()
        if action == 'cancel':
            with pytest.raises(asyncio.CancelledError):
                await asyncio.wait_for(work, 5)
            assert repo.get(admission_id=head).status == 'queued'
            assert not stream.since(epoch, seq)['events']
        else:
            await asyncio.wait_for(work, 5)
            event, = stream.since(epoch, seq)['events']
            assert [r['admission_id'] for r in event['payload']['pending']] == expected
            if action == 'publish':
                assert len(leases) == 1 and len(refreshes) >= 5 and len(set(refreshes)) == 1
            elif action == 'restamp':
                assert len(leases) == 2
        assert await asyncio.to_thread(closed.wait, 3)
        assert not leases[0].unchanged()
        assert owners and all(owner_ref is ref for owner_ref in owners)


@pytest.mark.asyncio
async def test_no_reader_available_uses_full_generation(tmp_path, monkeypatch):
    from tests.fixtures.storage_holder import raw_holder
    async with _two_chats(tmp_path, monkeypatch) as (_, authority, ref, _, _, _):
        holder = raw_holder(authority.persistence)
        monkeypatch.setattr(holder, '_checkout_read_conn', lambda: None)
        stream = authority.sessions[ref.session_id].event_stream
        epoch, seq = stream.watermark()
        await asyncio.wait_for(authority.publish_pending(ref), 5)
        event, = stream.since(epoch, seq)['events']
        assert event['type'] == 'session.info'
