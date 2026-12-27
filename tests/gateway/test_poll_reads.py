import asyncio
import threading

import pytest

from tests.fixtures.legacy_seed import append_message
from tests.gateway import test_authority_listing_loop_turns as listing_fixture
from tests.gateway.test_session_list_deep_limit import _native
from tests.gateway.test_session_list_scale import _statements

listing_owner = listing_fixture.owner


def test_banner_only_probes_toolsets_that_can_appear(monkeypatch):
    from hermes_cli.banner import compute_toolset_availability
    from tools.registry import registry

    probes = []

    def unavailable(toolset, entries):
        probes.append(toolset)
        return False

    monkeypatch.setattr(registry, '_toolset_has_exposable_tools', unavailable)
    full = compute_toolset_availability()
    assert len(probes) > 1
    probes.clear()
    selected = compute_toolset_availability(['terminal'])
    assert selected['unavailable_toolsets'] == [item for item in full['unavailable_toolsets']
                                               if item['name'] == 'terminal']
    assert probes == ['terminal']


async def rpc(client, method, sid='chat0000', **options):
    params = {'session_id': sid, **options} if sid else options
    reply = await client.dispatch({'id': 1, 'method': method, 'params': params})
    assert 'result' in reply, reply
    return reply['result']


@pytest.mark.asyncio
async def test_tail_replays_without_reads_and_follows_append(tmp_path, monkeypatch):
    store, client = await _native(tmp_path, monkeypatch, 2)
    try:
        async def page(sid='chat0000', **options):
            return await rpc(client, 'session.transcript', sid, limit=500, **options)

        for sid in ('chat0000', 'chat0001'):
            await rpc(client, 'session.resume', sid)
        initial = await page()
        cursor = initial['next_cursor']
        with monkeypatch.context() as mp, _statements(mp) as first_queries:
            empty = await page(cursor=cursor)
        assert not first_queries
        assert not empty['rows'] and not empty['reset']
        with monkeypatch.context() as mp, _statements(mp) as queries:
            assert await page(cursor=cursor) == empty
            assert await page() == initial
        assert not queries
        initial['rows'].clear()
        assert len((await page())['rows']) == 2
        assert 'chat0000' not in str((await page('chat0001'))['rows'])
        append_message(store.persistence, 'chat0000', 'assistant', 'new tail')
        delta = await page(cursor=cursor)
        assert not delta['reset'] and len(delta['rows']) == 1
        assert 'new tail' in str(delta['rows'])
        assert len((await page())['rows']) == 3
    finally:
        await client.close()
        store.close_all_db_handles()


@pytest.mark.asyncio
@pytest.mark.parametrize('kind', ['info', 'stored', 'live'])
async def test_poll_uses_generation_and_rechecks_title(tmp_path, monkeypatch, kind):
    store, client = await _native(tmp_path, monkeypatch, 3)
    try:
        await rpc(client, 'session.resume')
        sid = 'chat0001' if kind == 'stored' else 'chat0000'

        async def read():
            if kind == 'info':
                return await rpc(client, 'session.info', sid)
            page = await rpc(client, 'session.list', None, scope=kind, limit=20000, picker=True)
            return next(row for row in page['sessions'] if row['session_id'] == sid)

        first = await read()
        with monkeypatch.context() as mp, _statements(mp) as queries:
            assert await read() == first
        if kind == 'stored':
            assert not any('WITH RECURSIVE chain' in sql for sql in queries)
        else:
            assert not queries
        store.persistence.sessions.set_title(sid, 'renamed')
        assert (await read())['title'] == 'renamed'
        if kind == 'stored':
            await rpc(client, 'session.resume', sid)
            page = await rpc(client, 'session.list', None, scope=kind, limit=20000, picker=True)
            assert all(row['session_id'] != sid for row in page['sessions'])
    finally:
        await client.close()
        store.close_all_db_handles()


def _worker_submissions(monkeypatch):
    loop = asyncio.get_running_loop()
    submit = loop.run_in_executor
    calls = []

    def counted(pool, fn, *args):
        calls.append(fn)
        return submit(pool, fn, *args)

    monkeypatch.setattr(loop, 'run_in_executor', counted)
    return calls


@pytest.mark.asyncio
@pytest.mark.parametrize('listing_owner', [313], indirect=True)
async def test_live_page_reads_only_its_controls_in_the_picker_worker(listing_owner, monkeypatch):
    from gateway.session_pending_controls import PendingControls
    from tests.fixtures.storage_holder import raw_holder

    newest, waiting = listing_owner.sids[:2]
    raw_holder(listing_owner.db)._execute_write(lambda conn: conn.execute(
        'UPDATE sessions SET started_at = 9e9 WHERE id IN (?,?)', (newest, waiting)))
    checked = []
    loop = threading.get_ident()

    def background(controls):
        assert threading.get_ident() != loop
        checked.append(controls)
        return controls is listing_owner.authority.sessions[waiting].controls

    monkeypatch.setattr(PendingControls, 'has_background', background)
    calls = _worker_submissions(monkeypatch)
    for picker in (False, True):
        calls.clear()
        checked.clear()
        rows = await listing_owner.listing('session.list', limit=2, picker=picker)
        assert [(row['id'], row['running']) for row in rows] == [(newest, False), (waiting, True)]
        assert len(calls) == 2  # one fact read for a few hundred mounts, then the page
        assert checked == [listing_owner.authority.sessions[sid].controls for sid in (newest, waiting)]


@pytest.mark.asyncio
@pytest.mark.parametrize('listing_owner', [2], indirect=True)
async def test_cancelled_status_read_never_submits_the_audience_to_a_hook(listing_owner, monkeypatch):
    from gateway import session_listing
    from gateway.session_pending_controls import PendingControls

    loop = asyncio.get_running_loop()
    entered, finished = asyncio.Event(), asyncio.Event()
    release = threading.Event()
    calls = []
    offload = asyncio.to_thread

    def blocked(controls):
        loop.call_soon_threadsafe(entered.set)
        assert release.wait(5)
        return False

    async def track(fn, *args, **kwargs):
        def worker():
            try:
                return fn(*args, **kwargs)
            finally:
                if release.is_set():
                    loop.call_soon_threadsafe(finished.set)
        return await offload(worker)

    monkeypatch.setattr(PendingControls, 'has_background', blocked)
    monkeypatch.setattr(session_listing, 'visible_to', lambda audience, ids: calls.append(ids) or set(ids))
    monkeypatch.setattr(asyncio, 'to_thread', track)
    task = asyncio.create_task(listing_owner.listing('session.list', audience='viewer'))
    try:
        await asyncio.wait_for(entered.wait(), 3)
        task.cancel()
        with pytest.raises(asyncio.CancelledError):
            await task
    finally:
        release.set()
    await asyncio.wait_for(finished.wait(), 3)
    assert not calls


@pytest.mark.asyncio
@pytest.mark.parametrize('listing_owner', [2], indirect=True)
async def test_live_page_refills_a_replaced_slot_after_the_picker_read(listing_owner, monkeypatch):
    from copy import copy
    from gateway import session_picker_fields
    from tests.fixtures.storage_holder import raw_holder

    first, second = listing_owner.sids[:2]
    raw_holder(listing_owner.db)._execute_write(lambda conn: conn.execute(
        'UPDATE sessions SET started_at = 9e9 WHERE id IN (?,?)', (first, second)))
    loop = asyncio.get_running_loop()
    picker = session_picker_fields.live_picker_page
    sessions = listing_owner.authority.sessions
    original = sessions[first]

    def replace(*args, **kwargs):
        page = picker(*args, **kwargs)
        if page[0]['id'] == first:
            loop.call_soon_threadsafe(sessions.__setitem__, first, copy(original))
        return page

    monkeypatch.setattr(session_picker_fields, 'live_picker_page', replace)
    rows = await listing_owner.listing('session.list', limit=1, picker=True)
    assert sessions[first] is not original
    assert [row['id'] for row in rows] == [second]


@pytest.mark.asyncio
async def test_roster_reads_unlocked_page_in_same_worker(tmp_path, monkeypatch):
    from gateway import session_ancillary as ancillary
    from tests.gateway.test_session_subagent_finished_roster import _child, _two_chats

    async with _two_chats(tmp_path, monkeypatch) as (client, authority, ref, _, sid, _):
        _child(authority.persistence, 'first', sid, 'sa-first', 'first goal')
        lock = authority.sessions[ref.session_id].event_stream.lock
        owner = threading.get_ident()
        finished = ancillary._finished_roster

        def page(*args):
            assert threading.get_ident() != owner
            assert not lock._is_owned()
            return finished(*args)

        monkeypatch.setattr(ancillary, '_finished_roster', page)
        calls = _worker_submissions(monkeypatch)
        result = await ancillary.read(client, ref, {'session_id': ref.session_id}, kind='subagents')
        assert [row['subagent_id'] for row in result['finished']] == ['sa-first']
        assert len(calls) == 1


@pytest.mark.asyncio
async def test_finished_roster_borrows_one_reader_per_page(tmp_path, monkeypatch):
    from gateway.session_ancillary import _finished_roster
    from tests.fixtures.storage_holder import raw_holder
    from tests.gateway.test_session_subagent_finished_roster import _child, _two_chats

    async with _two_chats(tmp_path, monkeypatch) as (_, authority, _, _, sid, _):
        store = authority.persistence
        for i in range(5):
            _child(store, f'child-{i}', sid, f'sa-{i}', f'goal {i}')
        holder = raw_holder(store)
        checkout = holder._checkout_read_conn
        checkouts = []

        def borrow():
            checkouts.append(1)
            return checkout()

        monkeypatch.setattr(holder, '_checkout_read_conn', borrow)
        page = await asyncio.to_thread(_finished_roster, authority, sid, [], {'finished_limit': 50})
        assert {row['subagent_id'] for row in page['finished']} == {f'sa-{i}' for i in range(5)}
        assert len(checkouts) == 1


@pytest.mark.asyncio
async def test_roster_keeps_only_its_stored_page_and_follows_finishes(tmp_path, monkeypatch):
    from tests.gateway.test_session_subagent_finished_roster import _child, _two_chats

    async with _two_chats(tmp_path, monkeypatch) as (client, authority, mine, other, mine_sid, other_sid):
        _child(authority.persistence, 'first', mine_sid, 'sa-first', 'first goal')
        _child(authority.persistence, 'foreign', other_sid, 'sa-foreign', 'foreign goal')
        before = await rpc(client, 'subagent.list', mine.session_id)
        assert [row['subagent_id'] for row in before['finished']] == ['sa-first']
        with monkeypatch.context() as mp, _statements(mp) as queries:
            assert await rpc(client, 'subagent.list', mine.session_id) == before
        assert not queries
        _child(authority.persistence, 'second', mine_sid, 'sa-second', 'second goal')
        after = await rpc(client, 'subagent.list', mine.session_id)
        assert {r['subagent_id'] for r in after['finished']} == {'sa-first', 'sa-second'}
        assert (await rpc(client, 'subagent.list', other.session_id))['finished'][0]['goal'] == 'foreign goal'


@pytest.mark.asyncio
async def test_live_info_checks_logical_row_in_snapshot_worker(tmp_path, monkeypatch):
    from tests.gateway.test_session_subagent_finished_roster import _two_chats

    async with _two_chats(tmp_path, monkeypatch) as (client, authority, ref, _, sid, _):
        sessions = authority.persistence.sessions
        params = {'session_id': ref.session_id}
        await client.info(ref, params)
        sessions.set_title(sid, 'current')
        owner = threading.get_ident()
        get = sessions.get
        reads = []

        def observed(key, *args, **kwargs):
            assert threading.get_ident() != owner
            reads.append(key)
            return get(key, *args, **kwargs)

        monkeypatch.setattr(sessions, 'get', observed)
        calls = _worker_submissions(monkeypatch)
        assert (await client.info(ref, params))['title'] == 'current'
        assert ref.session_id in reads
        assert len(calls) == 1


@pytest.mark.asyncio
@pytest.mark.parametrize('method', ['session.info', 'subagent.list'])
async def test_poll_discards_result_when_live_session_replaced(tmp_path, monkeypatch, method):
    from copy import copy

    from gateway import session_ancillary as ancillary
    from persistence.core.errors import AuthorityRefusal
    from tests.gateway.test_session_subagent_finished_roster import _two_chats

    async with _two_chats(tmp_path, monkeypatch) as (client, authority, ref, _, _, _):
        params = {'session_id': ref.session_id}
        live = authority.sessions[ref.session_id]
        offload = asyncio.to_thread

        async def replace_after_read(*args, **kwargs):
            result = await offload(*args, **kwargs)
            authority.sessions[ref.session_id] = copy(live)
            return result

        with monkeypatch.context() as mp:
            mp.setattr(asyncio, 'to_thread', replace_after_read)
            with pytest.raises(AuthorityRefusal, match='not_found'):
                if method == 'session.info':
                    await client.info(ref, params)
                else:
                    await ancillary.read(client, ref, params, kind='subagents')
        assert authority.sessions[ref.session_id] is not live


@pytest.mark.asyncio
async def test_live_info_does_not_wait_for_a_quiet_database(tmp_path, monkeypatch):
    """Tool writes on another chat cannot make a live info poll re-read pending input."""
    store, client = await _native(tmp_path, monkeypatch, 2)
    try:
        await rpc(client, 'session.resume')
        sessions = store.persistence.sessions
        sessions.set_title('chat0000', 'latest')
        original = sessions.get
        writes = []

        def get(sid, *args, **kwargs):
            row = original(sid, *args, **kwargs)
            if sid == 'chat0000' and len(writes) < 6:
                writes.append(sid)
                append_message(store.persistence, 'chat0001', 'assistant', 'unrelated write')
            return row

        monkeypatch.setattr(sessions, 'get', get)
        assert (await rpc(client, 'session.info'))['title'] == 'latest'
        assert 0 < len(writes) < 6
    finally:
        await client.close()
        store.close_all_db_handles()


@pytest.mark.asyncio
async def test_live_info_refuses_delete_between_row_read_and_reply(tmp_path, monkeypatch):
    from gateway.session_ingress_media import native_inputs_root

    store, client = await _native(tmp_path, monkeypatch, 1)
    try:
        await rpc(client, 'session.resume')
        sessions = store.persistence.sessions
        sessions.set_title('chat0000', 'stale')
        original = sessions.get
        removed = []

        def get(sid, *args, **kwargs):
            row = original(sid, *args, **kwargs)
            if sid == 'chat0000' and not removed:
                removed.append(sessions.delete(sid, media_root=str(native_inputs_root())))
            return row

        monkeypatch.setattr(sessions, 'get', get)
        reply = await client.dispatch({'id': 1, 'method': 'session.info', 'params': {'session_id': 'chat0000'}})
        assert removed[0]
        assert reply['error']['data']['reason'] == 'not_found', reply
    finally:
        await client.close()
        store.close_all_db_handles()


@pytest.mark.asyncio
async def test_info_fields_use_one_generation_fence_per_poll(tmp_path, monkeypatch):
    from tests.fixtures.storage_holder import raw_holder
    store, client = await _native(tmp_path, monkeypatch, 1)
    try:
        await rpc(client, 'session.resume')
        await rpc(client, 'session.info')
        holder = raw_holder(store.persistence)
        original = holder.read_generation
        probes = []
        monkeypatch.setattr(holder, 'read_generation', lambda: probes.append(1) or original())
        await rpc(client, 'session.info')
        assert probes == [1]
    finally:
        await client.close()
        store.close_all_db_handles()


@pytest.mark.asyncio
async def test_info_polls_share_profile_builds_after_a_write(tmp_path, monkeypatch):
    from gateway import session_local_inventory as inventory
    store, client = await _native(tmp_path, monkeypatch, 2)
    try:
        ids = ('chat0000', 'chat0001')
        for sid in ids:
            await rpc(client, 'session.resume', sid)
        from hermes_cli import config as cli_config
        probes = []
        monkeypatch.setattr(cli_config, 'recommended_update_command', lambda: probes.append(1) or 'update')
        calls = []
        original = inventory._policy_tools

        def counted(policy, config):
            calls.append(policy.source)
            return original(policy, config)

        monkeypatch.setattr(inventory, '_policy_tools', counted)
        for title in ('first', 'next'):
            calls.clear()
            store.persistence.sessions.set_title(ids[0], title)
            assert (await rpc(client, 'session.info', ids[0]))['title'] == title
            assert (await rpc(client, 'session.info', ids[1]))['title'] != title
            assert calls == ['cli']
            assert probes == [1]
            probes.clear()
    finally:
        await client.close()
        store.close_all_db_handles()


@pytest.mark.asyncio
async def test_resume_info_reuses_persisted_fields_but_tracks_edits(tmp_path, monkeypatch):
    from gateway.session_contract import SessionRef
    from gateway.session_local_inventory import snapshot_info

    store, client = await _native(tmp_path, monkeypatch, 1)
    try:
        ref = SessionRef(client.authority.profile_id, 'chat0000')
        await rpc(client, 'session.resume')
        before = await snapshot_info(client.authority, ref)
        with monkeypatch.context() as mp, _statements(mp) as queries:
            assert (await snapshot_info(client.authority, ref))['title'] == before['title']
        assert not queries
        store.persistence.sessions.set_title(ref.session_id, 'new title')
        assert (await snapshot_info(client.authority, ref))['title'] == 'new title'
    finally:
        await client.close()
        store.close_all_db_handles()
