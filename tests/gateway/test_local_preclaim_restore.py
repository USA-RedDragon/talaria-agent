"""Resident claims validate the local target, not unrelated profile writes."""
import asyncio
import json
import threading

import pytest

from gateway import session_local_recovery as recovery
from persistence.core.errors import AuthorityRefusal
from tests.fixtures.storage_holder import policy_key, raw_holder
from tests.gateway.test_session_subagent_finished_roster import _two_chats


def _queue(connection, authority, ref):
    head, _ = authority.persistence.admissions.admit(
        epoch=authority.epoch, principal_id=connection.actor.subject, session_id=ref.session_id,
        request_id='head', payload={'text': 'mine'})
    return head


@pytest.mark.asyncio
@pytest.mark.parametrize('race', ['unrelated', 'busy'])
async def test_resident_claim_does_not_retry_a_profile_write(tmp_path, monkeypatch, race):
    async with _two_chats(tmp_path, monkeypatch) as (connection, authority, ref, _, _, other):
        store = authority.persistence
        head = _queue(connection, authority, ref)
        holder = raw_holder(store)
        assert holder._wal_active
        owner = threading.get_ident()
        prepared, allow, locked, release, passed = (threading.Event() for _ in range(5))
        proof = recovery.local_route_proof
        claim = store.admissions.claim
        attempts = []

        def pause(*args):
            assert threading.get_ident() != owner
            result = proof(*args)
            attempts.append(result)
            prepared.set()
            assert allow.wait(5)
            return result

        def hold_writer():
            with holder._lock:
                locked.set()
                assert release.wait(5)

        def restored(**kwargs):
            passed.set()
            return claim(**kwargs)

        monkeypatch.setattr(recovery, 'local_route_proof', pause)
        monkeypatch.setattr(store.admissions, 'claim', restored)
        task = asyncio.create_task(authority._claim_next(ref, authority.sessions[ref.session_id]))
        writer = None
        try:
            assert await asyncio.to_thread(prepared.wait, 5)
            if race == 'unrelated':
                assert await asyncio.to_thread(store.sessions.set_title, other, 'elsewhere')
            else:
                writer = asyncio.create_task(asyncio.to_thread(hold_writer))
                assert await asyncio.to_thread(locked.wait, 5)
            allow.set()
            progressed = await asyncio.to_thread(passed.wait, 1)
        finally:
            allow.set()
            release.set()
            if writer is not None:
                await writer
            claimed, _ = await asyncio.wait_for(task, 5)
        assert claimed['admission_id'] == head.admission_id
        assert progressed and len(attempts) == 1


@pytest.mark.asyncio
@pytest.mark.parametrize('change', ['policy', 'delete', 'identity', 'lineage'])
async def test_local_proof_must_still_hold_inside_claim(tmp_path, monkeypatch, change):
    async with _two_chats(tmp_path, monkeypatch) as (connection, authority, ref, _, target, other):
        store = authority.persistence
        head = _queue(connection, authority, ref)
        sid = ref.session_id
        live = authority.sessions[sid]
        generation = store.sessions.get(sid).runtime_generation
        claim = store.admissions.claim

        def move(**kwargs):
            assert threading.current_thread() is not threading.main_thread()
            if change == 'policy':
                receipt = json.loads(store.state_meta.get(policy_key(sid)))
                receipt['policy']['model'] = 'other'
                store.state_meta.set(policy_key(sid), json.dumps(receipt))
            elif change == 'delete':
                raw_holder(store)._execute_write(lambda c: c.execute(
                    'DELETE FROM state_meta WHERE key=?', (policy_key(sid),)))
            elif change == 'identity':
                raw_holder(store)._execute_write(lambda c: c.execute(
                    "UPDATE sessions SET user_id='other' WHERE id=?", (target,)))
            else:
                def advance(c):
                    c.execute("UPDATE sessions SET end_reason='compression' WHERE id=?", (target,))
                    c.execute('UPDATE sessions SET parent_session_id=? WHERE id=?', (target, other))
                raw_holder(store)._execute_write(advance)
            return claim(**kwargs)

        monkeypatch.setattr(store.admissions, 'claim', move)
        try:
            row, _ = await authority._claim_next(ref, live)
            assert row is False
        except AuthorityRefusal as exc:
            assert exc.reason == 'storage_unavailable'
        assert store.admissions.get(admission_id=head.admission_id).status == 'queued'
        assert store.sessions.get(sid).runtime_generation == generation
        assert sid not in authority.executing


@pytest.mark.asyncio
@pytest.mark.parametrize('repair', [False, True])
@pytest.mark.parametrize('race', ['redirect', 'compression', 'route', 'source', 'drain'])
async def test_stale_local_claim_never_reopens(tmp_path, monkeypatch, race, repair):
    from tests.gateway.test_local_receipt_untracked_compression import _compact_like_0_22_2

    async with _two_chats(tmp_path, monkeypatch) as (connection, authority, ref, _, target, other):
        store = authority.persistence
        head = _queue(connection, authority, ref)
        sid = ref.session_id
        live = authority.sessions[sid]
        entries = authority.runner.session_store._entries
        if repair:
            entries.pop(live.route)
        if race != 'compression':
            store.sessions.end(target, 'tui_shutdown')
        store.sessions.end(other, 'tui_shutdown')
        generation = store.sessions.get(sid).runtime_generation
        proof = recovery.local_route_proof
        claim = store.admissions.claim
        changed = False

        def after_proof(*args):
            nonlocal changed
            result = proof(*args)
            if not repair and not changed:
                changed = True
                change_storage()
            return result

        def change_storage():
            if race == 'redirect':
                receipt = json.loads(store.state_meta.get(policy_key(sid)))
                receipt['entry']['session_id'] = other
                store.state_meta.set(policy_key(sid), json.dumps(receipt))
            elif race == 'compression':
                _compact_like_0_22_2(store, target, 'classic-child')

        def before_write(**kwargs):
            if repair:
                change_storage()
            if race == 'route':
                entries[live.route].session_id = other
            elif race == 'source':
                live.source.user_id = 'changed'
            elif race == 'drain':
                authority.runner._draining = True
            return claim(**kwargs)

        monkeypatch.setattr(recovery, 'local_route_proof', after_proof)
        monkeypatch.setattr(store.admissions, 'claim', before_write)
        try:
            claimed, _ = await authority._claim_next(ref, live)
            assert claimed is False
        except AuthorityRefusal as exc:
            assert exc.reason in ('storage_unavailable', 'runtime_draining', 'admission_conflict')
        finally:
            authority.runner._draining = False
        assert store.sessions.get(target).end_reason == ('compression' if race == 'compression' else 'tui_shutdown')
        assert store.sessions.get(other).end_reason == 'tui_shutdown'
        assert store.sessions.get(sid).runtime_generation == generation
        assert store.admissions.get(admission_id=head.admission_id).status == 'queued'
        assert sid not in authority.executing
        if race == 'compression':
            monkeypatch.setattr(store.admissions, 'claim', claim)
            claimed, _ = await authority._claim_next(ref, live)
            assert claimed['admission_id'] == head.admission_id
            assert store.bindings.receipt(sid).current_target == 'classic-child'
            assert store.sessions.get(target).end_reason == 'compression'
