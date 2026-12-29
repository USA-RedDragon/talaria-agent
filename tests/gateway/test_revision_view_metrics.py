import asyncio
import json
import sys
import threading
import time

import pytest

from agent.phase_cpu import async_phase, publication, snapshot
from gateway import phase_cpu_report, rpc_latency, session_listing
from gateway.session_controls import AuthorityConnection
from tests.gateway.test_phase_cpu_report import reporting_owner
from tests.gateway.test_revision_views import prepare, request, send, viewer

WORKER = 'gateway.rpc.session.list.worker'
SHADOW = 'gateway.rpc.session.list.shadow'
ON = 'gateway.rpc.session.list.view'


def _report(tmp_path, previous):
    logs = tmp_path / 'logs'
    cut = phase_cpu_report.write_window(logs, previous, 300)
    return cut, json.loads((logs / 'phase-cpu.json').read_text())


def _burn(ns):
    until = time.thread_time_ns() + ns
    while time.thread_time_ns() < until:
        pass


async def _send(conn, ws, rid, **params):
    with rpc_latency.observe('session.list', worker_phase=WORKER):
        return await send(conn, ws, rid, **params)


@pytest.mark.asyncio
@pytest.mark.skipif(sys.platform != 'linux', reason='native kernel thread clocks')
async def test_shadow_worker_partitions_cpu_across_cut_and_connections(tmp_path, monkeypatch, reporting_owner):
    loop = asyncio.get_running_loop()
    rpc_latency.install_executor(loop)
    started, release = asyncio.Event(), threading.Event()
    original = session_listing.stored_picker_sessions
    starts = {}
    baseline_cpu = []

    def blocked(*args, **kwargs):
        if kwargs.get('view') is None:
            starts[threading.get_ident()] = time.thread_time_ns()
            _burn(4_000_000)
        else:
            baseline_cpu.append(time.thread_time_ns() - starts.pop(threading.get_ident()))
            _burn(40_000_000)
            loop.call_soon_threadsafe(started.set)
            assert release.wait(5)
        return original(*args, **kwargs)

    monkeypatch.setattr(session_listing, 'stored_picker_sessions', blocked)
    async with viewer(tmp_path, monkeypatch, 'shadow') as (_, conn, ws):
        start, first = _report(tmp_path, publication())
        task = asyncio.create_task(_send(conn, ws, 1))
        try:
            await asyncio.wait_for(started.wait(), 5)
            middle, open_report = _report(tmp_path, start)
        finally:
            release.set()
            first_reply = await task
        after_first, one = _report(tmp_path, middle)
        peer = AuthorityConnection(conn.authority, ws, conn._identity)
        await conn.close()
        try:
            assert await _send(peer, ws, 1) == first_reply
            await _send(peer, ws, 2, session_ids=['chat0000'])
            await _send(peer, ws, 3, scope='live')
        finally:
            await peer.close()
        after_second, two = _report(tmp_path, after_first)
        _, idle = _report(tmp_path, after_second)

    worker_cpu = open_report['window'][WORKER]['cpu_ns']
    assert open_report['window'][SHADOW]['cpu_ns'] >= 40_000_000
    assert open_report['window'][SHADOW]['count'] == 1
    assert baseline_cpu[0] <= worker_cpu < baseline_cpu[0] + 40_000_000
    assert one['window'][SHADOW]['count'] == 1
    assert two['window'][SHADOW]['count'] == 2
    for data in (open_report, one, two, idle):
        assert sum(row['cpu_ns'] for row in data['window'].values()) <= data['process_cpu_ns']['window']
    assert open_report['revision_views']['window']['comparisons'] == 0
    assert one['revision_views']['window']['comparisons'] == one['revision_views']['window']['matches'] == 1
    assert two['revision_views']['window'] == {
        'comparisons': 1, 'matches': 1, 'mismatches': {}, 'skipped': {'non_stored': 1, 'targeted': 1},
    }
    assert two['revision_views']['lifetime']['comparisons'] - first['revision_views']['lifetime']['comparisons'] == 2
    for field in ('comparisons', 'matches'):
        assert two['revision_views']['lifetime'][field] - one['revision_views']['lifetime'][field] == two['revision_views']['window'][field]
    assert idle['revision_views']['window'] == {'comparisons': 0, 'matches': 0, 'mismatches': {}, 'skipped': {}}
    assert idle['revision_views']['lifetime'] == two['revision_views']['lifetime']


@pytest.mark.asyncio
async def test_shadow_mismatch_warnings_are_per_reason_per_process(tmp_path, monkeypatch, reporting_owner, caplog):
    now = [1000.0]
    async with viewer(tmp_path, monkeypatch, 'shadow') as (_, conn, ws):
        metrics = sys.modules.get('gateway.revision_view_metrics')
        if metrics is not None:
            monkeypatch.setattr(metrics, 'monotonic', lambda: now[0])
            monkeypatch.setattr(metrics, '_last_warning', {})
        begin = publication()
        first = await send(conn, ws, 1)
        peer = AuthorityConnection(conn.authority, ws, conn._identity)
        try:
            assert await send(peer, ws, 1) == first
            for view in (conn.revision_views, peer.revision_views):
                page = next(iter(view.cache._held.values()))
                payload = json.loads(page.clean)
                payload['sessions'][0]['title'] = 'private fixture marker'
                monkeypatch.setattr(page, 'clean', json.dumps(payload, ensure_ascii=False))
            assert await send(conn, ws, 1) == await send(peer, ws, 1) == first
            page = next(iter(peer.revision_views.cache._held.values()))
            payload['sessions'].reverse()
            monkeypatch.setattr(page, 'clean', json.dumps(payload, ensure_ascii=False))
            assert await send(peer, ws, 1) == first
            now[0] += 301
            assert await send(conn, ws, 1) == first
        finally:
            await peer.close()
        cut, data = _report(tmp_path, begin)
        _, idle = _report(tmp_path, cut)

    assert data['revision_views']['window'] == {
        'comparisons': 6, 'matches': 2, 'mismatches': {'field': 3, 'order': 1}, 'skipped': {},
    }
    assert idle['revision_views']['lifetime'] == data['revision_views']['lifetime']
    assert idle['revision_views']['window']['mismatches'] == {}
    warnings = [record for record in caplog.records if record.name == 'gateway.revision_view_metrics']
    assert all(record.levelname == 'WARNING' and record.exc_info is None for record in warnings)
    assert [record.getMessage() for record in warnings] == [
        'revision view mismatch reason=field', 'revision view mismatch reason=order',
        'revision view mismatch reason=field',
    ]


@pytest.mark.asyncio
async def test_shadow_distinguishes_membership_policy_revision_and_uncertainty(tmp_path, monkeypatch, reporting_owner):
    from agent import redact_phone_policy

    async with viewer(tmp_path, monkeypatch, 'shadow') as (store, conn, ws):
        start = publication()
        before = await send(conn, ws, 1)
        page = next(iter(conn.revision_views.cache._held.values()))
        payload = json.loads(page.clean)
        payload['sessions'].pop()
        monkeypatch.setattr(page, 'clean', json.dumps(payload, ensure_ascii=False))
        assert await send(conn, ws, 1) == before

        original = session_listing.stored_picker_sessions
        redaction = redact_phone_policy.display_revision()
        policy = [redaction]
        monkeypatch.setattr(redact_phone_policy, 'display_revision', lambda: policy[0])
        change = ['revision_race']

        def race(*args, **kwargs):
            if kwargs.get('view') is not None:
                reason = change.pop()
                if reason == 'fallback_uncertain':
                    raise OSError('private exception marker')
                store.persistence.sessions.set_title('chat0001', reason)
                if reason == 'policy_redaction':
                    policy[0] = object()
            return original(*args, **kwargs)

        monkeypatch.setattr(session_listing, 'stored_picker_sessions', race)
        assert await send(conn, ws, 1) == before
        change.append('policy_redaction')
        assert 'revision_race' in await send(conn, ws, 1)
        change.append('fallback_uncertain')
        assert 'policy_redaction' in await send(conn, ws, 1)
        _, data = _report(tmp_path, start)
    assert data['revision_views']['window'] == {
        'comparisons': 5, 'matches': 1,
        'mismatches': {'membership': 1, 'revision_race': 1, 'policy_redaction': 1, 'fallback_uncertain': 1},
        'uncertain': {'trial_failed': 1},
        'skipped': {},
    }


@pytest.mark.asyncio
async def test_on_counts_only_selected_views_and_authoritative_fallback(tmp_path, monkeypatch, reporting_owner):
    rpc_latency.install_executor(asyncio.get_running_loop())
    async with viewer(tmp_path, monkeypatch, 'on') as (store, conn, ws):
        start = publication()
        first = await _send(conn, ws, 1)
        assert await _send(conn, ws, 1) == first
        assert await prepare(conn, ws, 1) is not None
        pending = await prepare(conn, ws, 1)
        invalidate = conn.revision_views.invalid_reason
        authoritative = session_listing.stored_picker_sessions
        changes = iter(('first fence change', 'second fence change'))

        def churn(*args):
            _burn(30_000_000)
            store.persistence.sessions.set_title('chat0001', next(changes))
            return invalidate(*args)

        def burn_fallback(*args, **kwargs):
            if kwargs.get('uncached'):
                _burn(20_000_000)
            return authoritative(*args, **kwargs)

        monkeypatch.setattr(conn.revision_views, 'invalid_reason', churn)
        monkeypatch.setattr(session_listing, 'stored_picker_sessions', burn_fallback)
        before_fallback = publication()
        assert await async_phase('gateway.rpc.session.list.reply', ws.write_async(pending))
        assert 'second fence change' in ws.ws.sent[-1]
        _, fallback = _report(tmp_path, before_fallback)
        await _send(conn, ws, 2, session_ids=['chat0000'])
        _, data = _report(tmp_path, start)
    assert data['revision_views']['window'] == {
        'served_hits': 1, 'served_fresh': 1, 'fallbacks': {'revision_race': 1, 'targeted': 1}, 'skipped': {},
    }
    assert fallback['window'][ON]['cpu_ns'] >= 60_000_000
    assert 20_000_000 <= fallback['window'][WORKER]['cpu_ns'] < 60_000_000
    assert sum(row['cpu_ns'] for row in fallback['window'].values()) <= fallback['process_cpu_ns']['window']


@pytest.mark.asyncio
async def test_on_unproven_view_charges_authoritative_cpu_and_counts_only_success(tmp_path, monkeypatch, reporting_owner):
    from sqlite3 import OperationalError

    rpc_latency.install_executor(asyncio.get_running_loop())
    async with viewer(tmp_path, monkeypatch, 'on') as (_, conn, ws):
        first = await _send(conn, ws, 1)
        monkeypatch.setattr(conn.revision_views, 'scope', lambda *_: None)
        project = session_listing._stored_page
        read = session_listing.stored_picker_sessions

        def expensive(*args, **kwargs):
            _burn(40_000_000)
            return project(*args, **kwargs)

        def refuse_targeted(*args, **kwargs):
            if kwargs.get('session_ids') is not None:
                raise OperationalError('fixture fallback failure')
            return read(*args, **kwargs)

        monkeypatch.setattr(session_listing, '_stored_page', expensive)
        monkeypatch.setattr(session_listing, 'stored_picker_sessions', refuse_targeted)
        before = publication()
        assert await _send(conn, ws, 1) == first
        reply = json.loads(await _send(conn, ws, 2, session_ids=['chat0000']))
        assert reply['error']['message'] == 'storage_unavailable'
        _, data = _report(tmp_path, before)
    assert data['window'][WORKER]['cpu_ns'] >= 40_000_000
    assert 0 < data['window'][ON]['cpu_ns'] < 40_000_000
    assert data['revision_views']['window'] == {
        'served_hits': 0, 'served_fresh': 0, 'fallbacks': {'fallback_uncertain': 1}, 'skipped': {},
    }


@pytest.mark.asyncio
async def test_off_keeps_legacy_bytes_and_publishes_no_view_metrics(tmp_path, monkeypatch, reporting_owner):
    async with viewer(tmp_path, monkeypatch, 'off') as (_, conn, ws):
        previous = publication()
        assert conn.revision_views is None
        before = snapshot()
        expected = json.dumps(await conn.dispatch(request(1)), ensure_ascii=False)
        assert await send(conn, ws, 1) == expected
        _, data = _report(tmp_path, previous)
        for name in (SHADOW, ON):
            assert snapshot().get(name) == before.get(name)
            assert name not in data['window']
        assert 'revision_views' not in data


@pytest.mark.asyncio
@pytest.mark.parametrize('mode', ['shadow', 'on'])
async def test_restart_deep_page_proof_survives_eviction(tmp_path, monkeypatch, reporting_owner, mode):
    from gateway import turn_carry
    from gateway.session_authority import initialize_session_authority

    async with viewer(tmp_path, monkeypatch, 'off') as (store, conn, ws):
        runner = conn.authority.runner
        expected = await send(conn, ws, 1, limit=20000)
        turn_carry._carry_listing_verdicts(runner)
        conn.authority.retired = True
        await conn.close()
        successor = await initialize_session_authority(runner, profile_id=str(tmp_path), instance_id='next')
        monkeypatch.setenv('TALARIA_REVISION_VIEWS', mode)
        peer = AuthorityConnection(successor, ws, {**conn._identity, 'instance_id': 'next'})
        try:
            monkeypatch.setattr(peer.revision_views.cache, 'byte_limit', 128)
            start = publication()
            assert await send(peer, ws, 1, limit=20000) == expected
            assert not peer.revision_views.cache._held
            assert peer.revision_views.cache._size == 0
            _, data = _report(tmp_path, start)
            window = data['revision_views']['window']
            if mode == 'shadow':
                assert window == {'matches': 1, 'comparisons': 1, 'mismatches': {}, 'skipped': {}}
            else:
                assert window == {'served_fresh': 1, 'served_hits': 0, 'fallbacks': {}, 'skipped': {}}
                pending = await prepare(peer, ws, 1, limit=20000)
                store.persistence.sessions.set_title('chat0001', 'new title')
                assert await ws.write_async(pending)
                assert 'new title' in ws.ws.sent[-1]
        finally:
            await peer.close()


@pytest.mark.asyncio
@pytest.mark.parametrize('mode', ['shadow', 'on'])
async def test_successor_picker_during_writer_seed(tmp_path, monkeypatch, reporting_owner, mode):
    from gateway import turn_carry
    from gateway.session_authority import initialize_session_authority
    from tests.fixtures.storage_holder import raw_holder

    async with viewer(tmp_path, monkeypatch, 'off') as (store, conn, ws):
        runner = conn.authority.runner
        resumed = await conn.dispatch({'id': 0, 'method': 'session.resume', 'params': {'session_id': 'chat0001'}})
        assert 'result' in resumed
        await send(conn, ws, 1)
        turn_carry._carry_listing_verdicts(runner)
        conn.authority.retired = True
        await conn.close()
        successor = await initialize_session_authority(runner, profile_id=str(tmp_path), instance_id='next')
        identity = {**conn._identity, 'instance_id': 'next'}
        control = AuthorityConnection(successor, ws, identity)
        monkeypatch.setenv('TALARIA_REVISION_VIEWS', mode)
        peer = AuthorityConnection(successor, ws, identity)
        holder = raw_holder(store.persistence)
        busy, release, committed = threading.Event(), threading.Event(), threading.Event()
        stamp = store.persistence.sessions.picker_view_stamp
        generation = holder.read_generation
        refused = []

        def seed(db):
            db.execute("INSERT INTO state_meta(key, value) VALUES ('fixture.seed', '1')")
            busy.set()
            assert release.wait(5)

        def write():
            holder._execute_write(seed)
            committed.set()

        def sample(*args, **kwargs):
            value = generation(*args, **kwargs)
            if busy.is_set() and not release.is_set():
                refused.append(not isinstance(value, tuple))
                release.set()
                assert committed.wait(5)
            return value

        def overlap():
            if not busy.is_set():
                thread.start()
                assert busy.wait(5)
            return stamp()

        thread = threading.Thread(target=write)
        try:
            expected = await send(control, ws, 1)
            monkeypatch.setattr(holder, 'read_generation', sample)
            monkeypatch.setattr(store.persistence.sessions, 'picker_view_stamp', overlap)
            start = publication()
            assert await send(peer, ws, 1) == expected
            assert refused == [True]
            _, data = _report(tmp_path, start)
            window = data['revision_views']['window']
            if mode == 'shadow':
                assert window == {'matches': 1, 'comparisons': 1, 'mismatches': {}, 'skipped': {}}
            else:
                assert window == {'served_fresh': 1, 'served_hits': 0, 'fallbacks': {}, 'skipped': {}}
        finally:
            release.set()
            if thread.ident is not None:
                thread.join(5)
            await peer.close()
            await control.close()


@pytest.mark.asyncio
async def test_shadow_renders_from_stamped_generation_during_new_write(tmp_path, monkeypatch, reporting_owner):
    from tests.fixtures.storage_holder import raw_holder

    async with viewer(tmp_path, monkeypatch, 'shadow') as (store, conn, ws):
        holder = raw_holder(store.persistence)
        expected = await send(conn, ws, 1)
        conn.revision_views.cache.clear()
        original = conn.revision_views.scope
        busy, release = threading.Event(), threading.Event()

        def seed(db):
            db.execute("INSERT INTO state_meta(key, value) VALUES ('fixture.seed', '1')")
            busy.set()
            assert release.wait(5)

        def after_proof(*args):
            scope = original(*args)
            assert scope is not None
            writer.start()
            assert busy.wait(5)
            return scope

        writer = threading.Thread(target=holder._execute_write, args=(seed,))
        monkeypatch.setattr(conn.revision_views, 'scope', after_proof)
        start = publication()
        try:
            assert await asyncio.wait_for(send(conn, ws, 1), 3) == expected
        finally:
            release.set()
            writer.join(5)
        _, data = _report(tmp_path, start)
        assert data['revision_views']['window'] == {'matches': 1, 'comparisons': 1, 'mismatches': {}, 'skipped': {}}


@pytest.mark.asyncio
async def test_unproven_bytes_never_count_as_matches(tmp_path, monkeypatch, reporting_owner):
    async with viewer(tmp_path, monkeypatch, 'shadow') as (_, conn, ws):
        expected = await send(conn, ws, 1)
        start = publication()
        monkeypatch.setattr(conn.revision_views, 'scope', lambda *_: None)
        assert await send(conn, ws, 1) == expected
        original = session_listing.stored_picker_sessions

        def different(*args, **kwargs):
            result = original(*args, **kwargs)
            if kwargs.get('view') is not None:
                result['sessions'].pop()
            return result

        monkeypatch.setattr(session_listing, 'stored_picker_sessions', different)
        assert await send(conn, ws, 1) == expected
        _, data = _report(tmp_path, start)
        assert data['revision_views']['window'] == {
            'matches': 0, 'comparisons': 2, 'mismatches': {'fallback_uncertain': 2}, 'skipped': {},
            'uncertain': {'scope_equal': 1, 'scope_different': 1},
        }


@pytest.mark.asyncio
async def test_commit_after_stamp_is_a_revision_race(tmp_path, monkeypatch, reporting_owner):
    async with viewer(tmp_path, monkeypatch, 'shadow') as (store, conn, ws):
        original = conn.revision_views.scope

        def commit(*args):
            scope = original(*args)
            store.persistence.sessions.set_title('chat0001', 'after stamp')
            return scope

        monkeypatch.setattr(conn.revision_views, 'scope', commit)
        start = publication()
        assert 'after stamp' not in await send(conn, ws, 1)
        _, data = _report(tmp_path, start)
        assert data['revision_views']['window']['mismatches'] == {'revision_race': 1}
