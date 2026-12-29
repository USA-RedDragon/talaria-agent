"""Native restart recovery accepts viewer work actually admitted by the authority."""

from __future__ import annotations

from types import SimpleNamespace

import pytest

from gateway.session import SessionSource
from gateway.session_authority import LiveSession, SessionAuthority
from gateway.session_contract import SessionActor, SessionRef, Submission
from gateway.config import Platform
from tests.fixtures.storage_seed import seed_session
from tests.gateway.fixtures.storage_handles import close_storage_handles, storage_handle


def _runner():
    return SimpleNamespace(_draining=False, session_store=SimpleNamespace())


def _source():
    return SessionSource(
        platform=Platform.TELEGRAM,
        chat_id="chat",
        user_id="native-user",
        profile="default",
    )


def _native_row(db, epoch, sid, route):
    admitted, _created = db.admissions.admit(
        epoch=epoch,
        principal_id="messaging:native",
        session_id=sid,
        request_id="native",
        payload={"native_text_v1": {"source": {}, "route": route}},
    )
    started = db.admissions.claim(epoch=epoch, session_id=sid)
    db.admissions.settle(
        epoch=epoch,
        admission_id=admitted.admission_id,
        generation=started.generation,
        outcome="completed",
    )


@pytest.mark.asyncio
async def test_submit_persists_viewer_provenance_and_restart_accepts_it(monkeypatch, tmp_path):
    sid = "native-session"
    route = "telegram:default:chat"
    source = _source()
    db = storage_handle(tmp_path)
    try:
        seed_session(db, sid, "telegram")
        epoch = db.runtime.begin_epoch(instance_id="first")
        _native_row(db, epoch, sid, route)

        authority = SessionAuthority(
            _runner(), profile_id="default", instance_id="first", epoch=epoch,
            persistence=storage_handle(tmp_path))
        authority.sessions[sid] = LiveSession(source, route)
        authority._publish_pending = lambda ref: None
        authority._schedule = lambda ref: None

        actor = SessionActor(
            "authenticated-viewer", "default", frozenset({"session:submit"}), "viewer")
        await authority.submit(
            actor,
            Submission(
                request_id="viewer",
                ref=SessionRef("default", sid),
                payload={"text": "viewer follow-up"},
                intent="queue",
            ),
        )

        rows = db.admissions.list(session_id=sid, pending_only=False)
        viewer = next(row for row in rows if row.request_id == "viewer")
        assert viewer.payload["local_operator_v1"] == {
            "profile_id": "default",
            "session_id": sid,
            "principal_id": "authenticated-viewer",
        }

        async def check_native_route(runner, payload, target, available_source, adapter):
            return source, route

        monkeypatch.setattr(
            "gateway.session_envelope.check_native_route", check_native_route)

        recovered = SessionAuthority(
            _runner(), profile_id="default", instance_id="restart", epoch=epoch,
            persistence=storage_handle(tmp_path))
        scheduled = []
        recovered._schedule = lambda ref: scheduled.append(ref.session_id)

        admissions = type(recovered.persistence.admissions)
        read = admissions.list

        def bounded(self, *, session_id, pending_only=True):
            if not pending_only:
                raise OSError(28, "No space for a full-history sort")
            return read(self, session_id=session_id, pending_only=pending_only)

        monkeypatch.setattr(admissions, "list", bounded)
        result = await recovered.recover_native_sessions([(sid, source, object())])

        assert result == {sid: "ready"}
        assert recovered.sessions[sid].source is source
        assert recovered.sessions[sid].route == route
        assert scheduled == [sid]
    finally:
        db.close()


@pytest.mark.asyncio
async def test_native_recovery_sqlite_read_keeps_loop_responsive(monkeypatch, tmp_path):
    import asyncio

    from tests.gateway.fixtures.loop_health import heartbeat_during, held_lock

    sid, route, source = 'native-session', 'telegram:default:chat', _source()
    with storage_handle(tmp_path) as db:
        seed_session(db, sid, 'telegram')
        epoch = db.runtime.begin_epoch(instance_id='restart')
        _native_row(db, epoch, sid, route)
        authority = SessionAuthority(_runner(), profile_id='default', instance_id='restart',
                                     epoch=epoch, persistence=db)
        scheduled = []
        authority._schedule = lambda ref: scheduled.append(ref.session_id)

        async def check_native_route(_runner, _payload, target, available, _adapter):
            assert target == sid and available is source
            return source, route

        monkeypatch.setattr('gateway.session_envelope.check_native_route', check_native_route)
        holder = db._bound_store().holder()
        monkeypatch.setattr(holder, '_checkout_read_conn', lambda: None)
        async with held_lock(holder._lock) as release:
            work = asyncio.create_task(authority.recover_native_sessions([(sid, source, object())]))
            try:
                await heartbeat_during(work)
            finally:
                release.set()
                result = await work
        assert result == {sid: 'ready'}
        assert scheduled == [sid]


@pytest.mark.asyncio
async def test_native_recovery_rechecks_late_queued_input(monkeypatch, tmp_path):
    import asyncio

    sid, route, source = 'native-session', 'telegram:default:chat', _source()
    with storage_handle(tmp_path) as db:
        seed_session(db, sid, 'telegram')
        epoch = db.runtime.begin_epoch(instance_id='restart')
        _native_row(db, epoch, sid, route)
        authority = SessionAuthority(_runner(), profile_id='default', instance_id='restart',
                                     epoch=epoch, persistence=db)
        scheduled = []
        authority._schedule = scheduled.append
        entered, release = asyncio.Event(), asyncio.Event()

        async def check_native_route(*_):
            entered.set()
            await release.wait()
            return source, route

        monkeypatch.setattr('gateway.session_envelope.check_native_route', check_native_route)
        work = asyncio.create_task(authority.recover_native_sessions([(sid, source, object())]))
        try:
            await asyncio.wait_for(entered.wait(), 3)
            await asyncio.to_thread(db.admissions.admit, epoch=epoch, principal_id='not-the-native-user',
                                    session_id=sid, request_id='late', payload={'text': 'unauthorized'})
        finally:
            release.set()
            result = await work
        assert result == {sid: 'permission_denied'}
        assert not scheduled
        assert sid not in authority.sessions
