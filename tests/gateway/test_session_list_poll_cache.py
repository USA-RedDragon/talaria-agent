import asyncio
from contextlib import ExitStack, closing, contextmanager
import json
import random
import sqlite3
import time
from types import SimpleNamespace

import pytest

from gateway import session_listing
from gateway.config import GatewayConfig, Platform
from gateway.session import SessionSource, SessionStore
from gateway.session_authority import LiveSession, initialize_session_authority
from gateway.session_contract import SessionActor
from gateway.session_controls import AuthorityConnection
from gateway.session_local import create_local_session
from tests.fixtures.storage_holder import holder_type, raw_holder
from tests.fixtures.storage_seed import seed_session


@pytest.fixture
def poll_store(tmp_path, monkeypatch):
    from gateway import run

    monkeypatch.setattr(run, '_load_gateway_config', lambda: {'platform_toolsets': {'cli': []}})
    store = SessionStore(tmp_path / 'sessions', GatewayConfig())
    runner = SimpleNamespace(session_store=store, _session_db=store.persistence, adapters={}, _draining=False,
                             _cached_agent_for=lambda route: None, _adapter_for_source=lambda source: None)
    owner = asyncio.run(initialize_session_authority(runner, profile_id=str(tmp_path / 'home'), instance_id='i'))
    actor = SessionActor('owner', owner.profile_id, frozenset({'session:create', 'session:read'}), 'native')
    owner._native_legacy_transports = {actor.transport_id: actor}
    try:
        yield owner, actor
    finally:
        owner.persistence.close()
        if store.persistence is not owner.persistence:
            store.persistence.close()


def _chat(owner, actor, request, *, title=None, **fields):
    ref = create_local_session(owner, actor, {'request_id': request, 'source': 'gui', 'model': 'fixture',
                                              'toolsets': [], **fields})
    owner.sessions.pop(ref.session_id)
    if title is not None:
        owner.persistence.sessions.set_title(ref.session_id, title)
    return ref.session_id


def _poll(owner, actor, **fields):
    params = {'limit': 200, 'picker': True, **fields}
    return session_listing.stored_picker_sessions(owner, actor, **params)


@contextmanager
def _trace(monkeypatch, *, steps=None):
    statements, active = [], set()
    original = holder_type()._read_ctx

    @contextmanager
    def traced(self, *args, **kwargs):
        with original(self, *args, **kwargs) as conn:
            if conn is None or conn in active:
                yield conn
                return
            active.add(conn)
            conn.set_trace_callback(statements.append)
            if steps is not None:
                conn.set_progress_handler(lambda: steps.append(1) or 0, 10)
            try:
                yield conn
            finally:
                if steps is not None:
                    conn.set_progress_handler(None, 0)
                conn.set_trace_callback(None)
                active.remove(conn)

    with monkeypatch.context() as patch:
        patch.setattr(holder_type(), '_read_ctx', traced)
        yield statements


def test_hub_stored_poll_preserves_page_across_excluded_writes(poll_store, monkeypatch):
    owner, actor = poll_store
    chats = [_chat(owner, actor, f'chat-{index}') for index in range(300)]
    for index in range(1500):
        parent = chats[index % len(chats)]
        seed_session(owner.persistence, f'child-{index}', 'subagent', parent_session_id=parent,
                     model_config={'_delegate_from': parent})

    path = raw_holder(owner.persistence).db_path
    duration, period, write_rate = 120, 3, 2.2
    polls = duration // period
    expected = _poll(owner, actor)
    assert len(expected['sessions']) == 200 and expected['next_cursor']
    rng = random.Random(315)
    sql_counts, scan_counts, cpu_times, pages = [], [], [], []
    committed = 0
    with ExitStack() as stack:
        writers = [stack.enter_context(closing(sqlite3.connect(path))) for _ in range(20)]
        for tick in range(1, polls + 1):
            until = int(tick * period * write_rate)
            while committed < until:
                writer = writers[committed % len(writers)]
                child = f'child-{rng.randrange(1500)}'
                with writer:
                    writer.execute('UPDATE sessions SET message_count=message_count+1 WHERE id=?', (child,))
                    writer.execute("INSERT INTO messages(session_id, role, content, timestamp) VALUES (?, 'tool', ?, ?)",
                                   (child, f'fixture-{committed}', committed / write_rate))
                committed += 1
            with _trace(monkeypatch) as statements:
                start = time.thread_time_ns()
                pages.append(_poll(owner, actor))
                cpu_times.append(time.thread_time_ns() - start)
            reads = [sql for sql in statements if sql.lstrip().upper().startswith(('SELECT', 'WITH', 'PRAGMA'))]
            sql_counts.append(len(reads))
            scan_counts.append(sum('WITH RECURSIVE chain' in sql for sql in reads))
    print(f'{polls} polls, {committed} commits, {len(writers)} writers: '
          f'{sum(cpu_times) / polls / 1e6:.3f} ms thread CPU/poll, '
          f'{sum(sql_counts) / polls:.2f} read SQL/poll, {sum(scan_counts)} rank scans')
    assert pages == [expected] * polls
    assert not any(scan_counts), scan_counts
    assert max(sql_counts) <= 3, sql_counts


@pytest.mark.parametrize(('mounted', 'target'), [(0, 'excluded'), (1, 'excluded'), (1, 'mounted'), (2, 'mounted')])
def test_picker_epoch_read_does_not_grow_with_store(poll_store, monkeypatch, mounted, target):
    from persistence.conversation.sessions import SessionQuery

    owner, actor = poll_store
    db = owner.persistence
    parent = _chat(owner, actor, 'parent', title='visible parent')
    seed_session(db, 'noise', 'subagent', parent_session_id=parent, model_config={'_delegate_from': parent})
    omitted = tuple(create_local_session(owner, actor, {'request_id': f'mount-{i}', 'source': 'gui', 'model': 'fixture',
                                                       'toolsets': []}).session_id for i in range(mounted))
    changing = omitted if target == 'mounted' else ('noise',)
    query = SessionQuery(exclude_sources=session_listing._excluded_sources(), picker_columns=True)
    counts = []
    with closing(sqlite3.connect(raw_holder(db).db_path)) as writer:
        for total in (8, 500):
            with writer:
                writer.executemany("INSERT OR IGNORE INTO sessions(id, source, started_at, title) "
                                   "VALUES (?, 'cli', 946684800, ?)", ((f'row-{i}', f'fixture-{i}') for i in range(total)))
                writer.execute("UPDATE sessions SET message_count=message_count+1 WHERE id GLOB 'row-*'")
            expected = _direct(owner, actor, limit=1)
            assert expected['sessions'][0]['id'] == parent and expected['next_cursor']
            assert _poll(owner, actor, limit=1) == expected
            boundary = expected['sessions'][0]['started_at'] if mounted else None
            with db.messages.read_snapshot():
                revision = db.sessions.stored_picker_revision(query, omitted=omitted, boundary=boundary)
            assert revision is not None
            with writer:
                writer.executemany('UPDATE sessions SET message_count=message_count+1 WHERE id=?', ((sid,) for sid in changing))
                writer.executemany("INSERT INTO messages(session_id, role, content, timestamp) "
                                   "VALUES (?, 'tool', 'synthetic', ?)", ((sid, time.time()) for sid in changing))
            steps = []
            with _trace(monkeypatch, steps=steps), db.messages.read_snapshot():
                assert db.sessions.stored_picker_revision(query, omitted=omitted, boundary=boundary) == revision
            assert _poll(owner, actor, limit=1) == expected
            counts.append(len(steps) * 10)
    print(f'mounted={mounted}: picker VM instructions at 8 and 500 rows (10-instruction sampling): {counts}')
    assert counts[1] <= counts[0] + 200, counts
    assert counts[1] < 1000, counts


@pytest.mark.parametrize('missing', ['trigger', 'index', 'counter'])
def test_picker_epoch_survives_schema_downgrade_and_reopen(poll_store, missing):
    from persistence.conversation.sessions import SessionQuery
    from persistence.sqlite.conversation._store.session_list import stored_picker_revision

    owner, actor = poll_store
    db = owner.persistence
    sid = _chat(owner, actor, 'downgraded', title='before')
    assert _poll(owner, actor)['sessions'][0]['title'] == 'before'
    path = raw_holder(db).db_path
    with closing(sqlite3.connect(path)) as writer:
        triggers = [name for (name,) in writer.execute(
            "SELECT name FROM sqlite_master WHERE type='trigger' AND name GLOB 'picker_revision_*'")]
        assert 'picker_revision_sessions_update' in triggers
        with writer:
            if missing == 'counter':
                for name in triggers:
                    writer.execute(f'DROP TRIGGER "{name}"')
                writer.execute('DROP TABLE session_picker_revisions')
            elif missing == 'index':
                writer.execute('DROP INDEX idx_session_picker_revision')
            else:
                writer.execute('DROP TRIGGER picker_revision_sessions_update')
        query = SessionQuery(picker_columns=True)
        with closing(holder_type()(path, read_only=True)) as reader:
            revision = stored_picker_revision(reader, query)
            assert revision is not None
            with writer:
                writer.execute('UPDATE sessions SET title=? WHERE id=?', ('after', sid))
            assert stored_picker_revision(reader, query) != revision
            assert reader._conn.total_changes == 0
        expected = _direct(owner, actor)
        assert _poll(owner, actor) == expected
        assert expected['sessions'][0]['title'] == 'after'
        before = writer.execute('SELECT * FROM sessions').fetchall()
        with closing(holder_type()(path)):
            pass
        assert writer.execute('SELECT * FROM sessions').fetchall() == before
        assert {name for (name,) in writer.execute(
            "SELECT name FROM sqlite_master WHERE type='trigger' AND name GLOB 'picker_revision_*'")} == set(triggers)
        (start,) = writer.execute('SELECT COALESCE(MAX(revision), 0) FROM session_picker_revisions').fetchone()
        with writer:
            writer.execute('UPDATE sessions SET title=? WHERE id=?', ('restored', sid))
        assert writer.execute('SELECT MAX(revision) FROM session_picker_revisions').fetchone() == (start + 1,)
    assert _poll(owner, actor) == _direct(owner, actor)
    assert _poll(owner, actor)['sessions'][0]['title'] == 'restored'


def test_picker_epoch_does_not_hide_an_earlier_visible_change(poll_store):
    owner, actor = poll_store
    cold = _chat(owner, actor, 'visible', title='original')
    mounts = [create_local_session(owner, actor, {'request_id': f'busy-{i}', 'source': 'gui', 'model': 'fixture',
                                                'toolsets': []}).session_id for i in range(2)]
    before = _poll(owner, actor, limit=1)
    assert before['sessions'][0]['title'] == 'original'
    with closing(sqlite3.connect(raw_holder(owner.persistence).db_path)) as writer:
        writer.execute('UPDATE sessions SET title=? WHERE id=?', ('uncommitted', cold))
        writer.executemany('UPDATE sessions SET message_count=message_count+1 WHERE id=?', ((sid,) for sid in mounts))
        assert _poll(owner, actor, limit=1) == before
        writer.rollback()
        assert _poll(owner, actor, limit=1) == before
        with writer:
            writer.execute('UPDATE sessions SET title=? WHERE id=?', ('committed', cold))
            writer.executemany('UPDATE sessions SET message_count=message_count+1 WHERE id=?', ((sid,) for sid in mounts))
    after = _poll(owner, actor, limit=1)
    assert after == _direct(owner, actor, limit=1)
    assert after['sessions'][0]['title'] == 'committed'


def test_stored_picker_epoch_observes_model_only_metadata_rewrites(poll_store):
    from session_rules.turns import MODEL_ONLY_DISPLAY_METADATA_KEY
    from tests.fixtures.storage_seed import seed_messages

    owner, actor = poll_store
    sid = _chat(owner, actor, 'metadata')
    _, latest = seed_messages(owner.persistence, sid, {'role': 'assistant', 'content': 'earlier'},
                              {'role': 'assistant', 'content': 'latest'})
    assert _poll(owner, actor)['sessions'][0]['last_reply'] == 'latest'
    with closing(sqlite3.connect(raw_holder(owner.persistence).db_path)) as writer, writer:
        writer.execute('UPDATE messages SET display_metadata=? WHERE id=?',
                       (json.dumps({MODEL_ONLY_DISPLAY_METADATA_KEY: True}), latest))
    page = _poll(owner, actor)
    assert page == _direct(owner, actor)
    assert page['sessions'][0]['last_reply'] == 'earlier'


def test_stored_poll_does_not_serve_a_revoked_receipt_while_resuming(poll_store):
    from gateway import resume_admission
    from tests.fixtures.storage_holder import policy_key

    owner, actor = poll_store
    sid = _chat(owner, actor, 'revoked')
    assert [row['id'] for row in _poll(owner, actor)['sessions']] == [sid]
    with closing(sqlite3.connect(raw_holder(owner.persistence).db_path)) as writer, writer:
        writer.execute("UPDATE state_meta SET value = json_set(value, '$.principal_id', 'other') WHERE key = ?",
                       (policy_key(sid),))
    slot = resume_admission.delegations.acquire()
    try:
        assert _poll(owner, actor)['sessions'] == []
    finally:
        slot.release()


def test_stored_filter_reuses_page_after_another_workspace_receipt_changes(poll_store, tmp_path, monkeypatch):
    from tests.fixtures.storage_holder import policy_key

    owner, actor = poll_store
    included, excluded = tmp_path / 'included', tmp_path / 'excluded'
    included.mkdir()
    excluded.mkdir()
    match = _chat(owner, actor, 'included', cwd=str(included), title='matching')
    other = _chat(owner, actor, 'excluded', cwd=str(excluded), title='also matching')
    fields = dict(workspace=str(included), query='matching', limit=1)
    expected = _poll(owner, actor, **fields)
    assert [row['id'] for row in expected['sessions']] == [match]
    with closing(sqlite3.connect(raw_holder(owner.persistence).db_path)) as writer, writer:
        writer.execute("UPDATE state_meta SET value=json_set(value, '$.principal_id', 'other') WHERE key=?",
                       (policy_key(other),))
    with _trace(monkeypatch) as statements:
        assert _poll(owner, actor, **fields) == expected
    assert not any('WITH RECURSIVE chain' in sql for sql in statements)


def test_warm_legacy_page_rechecks_the_owning_profile(poll_store, monkeypatch):
    import persistence_assembly

    owner, actor = poll_store
    seed_session(owner.persistence, 'legacy-owned', 'cli', profile_name='fixture-profile')
    monkeypatch.setattr(persistence_assembly, 'store_owner_name', lambda path: 'fixture-profile')
    assert [row['id'] for row in _poll(owner, actor)['sessions']] == ['legacy-owned']
    monkeypatch.setattr(persistence_assembly, 'store_owner_name', lambda path: 'other-profile')
    assert _poll(owner, actor)['sessions'] == []


def test_warm_closed_page_rechecks_the_receipt_route_namespace(poll_store, monkeypatch):
    from hermes_cli import profiles

    owner, actor = poll_store
    sid = _chat(owner, actor, 'routed')
    assert [row['id'] for row in _poll(owner, actor)['sessions']] == [sid]
    monkeypatch.setattr(owner.runner.session_store.config, 'multiplex_profiles', True)
    monkeypatch.setattr(profiles, 'get_active_profile_name', lambda: 'new-fixture-profile')
    assert _poll(owner, actor)['sessions'] == []


def test_failed_receipt_read_is_not_reused_as_a_closed_chat_denial(poll_store, monkeypatch):
    from gateway import session_local_recovery
    from persistence.core.errors import AuthorityRefusal

    owner, actor = poll_store
    sid = _chat(owner, actor, 'receipt-read')

    def refused(*_args):
        raise AuthorityRefusal('storage_unavailable')

    with monkeypatch.context() as patch:
        patch.setattr(session_local_recovery, 'restorable_receipt', refused)
        assert _poll(owner, actor)['sessions'] == []
    assert [row['id'] for row in _poll(owner, actor)['sessions']] == [sid]


def test_cached_picker_facts_notice_message_replacement_onto_an_excluded_row(poll_store):
    from tests.fixtures.storage_seed import seed_messages

    owner, actor = poll_store
    sid = _chat(owner, actor, 'content')
    seed_session(owner.persistence, 'child', 'subagent', parent_session_id=sid, model_config={'_delegate_from': sid})
    (reply,) = seed_messages(owner.persistence, sid, {'role': 'assistant', 'content': 'synthetic reply'})
    assert _poll(owner, actor)['sessions'][0]['last_reply'] == 'synthetic reply'

    with closing(sqlite3.connect(raw_holder(owner.persistence).db_path)) as writer, writer:
        writer.execute('PRAGMA recursive_triggers = OFF')
        writer.execute("INSERT OR REPLACE INTO messages(id, session_id, role, content, timestamp) "
                       "VALUES (?, 'child', 'assistant', 'replaced', ?)", (reply, time.time()))

    assert _poll(owner, actor)['sessions'][0]['last_reply'] is None


def test_hub_live_poll_preserves_projection_across_excluded_writes(poll_store, monkeypatch):
    owner, _actor = poll_store
    for index in range(300):
        sid = f'live-{index}'
        seed_session(owner.persistence, sid, 'telegram')
        owner.sessions[sid] = LiveSession(SessionSource(platform=Platform.TELEGRAM, chat_id=sid), sid)
    for index in range(1500):
        parent = f'live-{index % 300}'
        seed_session(owner.persistence, f'child-{index}', 'subagent', parent_session_id=parent,
                     model_config={'_delegate_from': parent})
    client = AuthorityConnection(owner, object(), {'user_id': 'viewer'})

    async def poll():
        reply = await client.dispatch({'id': 1, 'method': 'session.list', 'params': {
            'scope': 'live', 'include_hidden': True, 'picker': True, 'limit': 200}})
        return reply['result']['sessions']

    async def exercise():
        from gateway import session_live_listing, session_picker_fields

        expected = await poll()
        assert len(expected) == 200
        timings = []
        offload = asyncio.to_thread

        async def timed(fn, *args, **kwargs):
            def measure():
                start = time.thread_time_ns()
                try:
                    return fn(*args, **kwargs)
                finally:
                    timings.append(time.thread_time_ns() - start)
            return await offload(measure)

        monkeypatch.setattr(asyncio, 'to_thread', timed)
        loads = []
        originals = [(session_live_listing, '_store_facts'), (session_picker_fields, 'fill_picker_fields')]
        for module, name in originals:
            original = getattr(module, name)

            def counted(*args, _call=original, _name=name, **kwargs):
                loads.append(_name)
                return _call(*args, **kwargs)

            monkeypatch.setattr(module, name, counted)

        with ExitStack() as stack:
            path = raw_holder(owner.persistence).db_path
            writers = [stack.enter_context(closing(sqlite3.connect(path))) for _ in range(20)]
            pages, counts = [], []
            committed = 0
            for tick in range(1, 41):
                while committed < int(tick * 3 * 2.2):
                    with writers[committed % 20] as writer:
                        writer.execute('UPDATE sessions SET message_count=message_count+1 WHERE id=?',
                                       (f'child-{committed % 1500}',))
                    committed += 1
                with _trace(monkeypatch) as statements:
                    pages.append(await poll())
                counts.append(sum(sql.lstrip().upper().startswith(('SELECT', 'WITH', 'PRAGMA')) for sql in statements))
        print(f'live: {len(pages)} polls, {committed} commits, {len(writers)} writers: '
              f'{sum(timings) / len(pages) / 1e6:.3f} ms worker CPU/poll, '
              f'{sum(counts) / len(pages):.2f} read SQL/poll, {len(loads)} fact/projection loads')
        assert pages == [expected] * len(pages)
        assert not loads, loads

    asyncio.run(exercise())


def _direct(owner, actor, **fields):
    from gateway.session_persistence import owner_rule
    from persistence.sqlite.conversation._store.local import snapshot_lineage_index

    rule = owner_rule()
    workspace, query, hidden = fields.get('workspace'), fields.get('query'), fields.get('include_hidden', False)
    drops = session_listing._dropped_labels(rule)
    binding = (workspace, query, hidden, drops)
    offset = session_listing._decode_cursor(fields['cursor'], binding) if fields.get('cursor') else 0
    with owner.persistence.messages.read_snapshot() as check, snapshot_lineage_index():
        return session_listing._stored_page(owner, actor, _Uncached(owner.persistence), check,
            limit=fields.get('limit', 200), include_hidden=hidden, workspace=workspace,
            picker=fields.get('picker', True), query=query, offset=offset, binding=binding,
            audience=None, session_ids=fields.get('session_ids'), rule=rule, drops=drops)


class _Uncached:
    page_safe = False

    def __init__(self, store):
        self.store = store

    def __getattr__(self, name):
        return getattr(self.store, name)


def test_stored_pages_match_direct_reads_under_randomized_commits(poll_store, tmp_path):
    from tests.fixtures.storage_holder import policy_key
    from tests.fixtures.storage_seed import seed_messages

    owner, first = poll_store
    second = SessionActor('other', owner.profile_id, first.capabilities, 'other-socket')
    owner._native_legacy_transports[second.transport_id] = second
    workspaces = [tmp_path / 'alpha', tmp_path / 'beta']
    for workspace in workspaces:
        workspace.mkdir()
    alpha, beta = map(str, workspaces)
    ids = [_chat(owner, actor, f'case-{index}', cwd=(alpha, beta)[index % 2], title=f'case-{index}')
           for index, actor in enumerate([first, second] * 10)]
    ids.extend(seed_session(owner.persistence, f'legacy-{index}', 'cli', title=f'legacy-case-{index}',
                            cwd=(alpha, beta)[index % 2], user_id=(first, second)[index % 2].subject)
               for index in range(10))
    for sid in ids:
        seed_messages(owner.persistence, sid, {'role': 'assistant', 'content': 'fixture reply'})

    rng = random.Random(9842)
    shapes = [dict(limit=limit, include_hidden=hidden, workspace=workspace, query=query, picker=picker)
              for limit, hidden, workspace, query, picker in [(3, False, None, None, True),
                  (6, False, alpha, None, True), (4, True, None, 'case', False),
                  (2, True, beta, 'case', True), (20, False, None, 'no-match', True)]]
    with closing(sqlite3.connect(raw_holder(owner.persistence).db_path)) as writer:
        for turn in range(45):
            actor, shape, target = rng.choice([first, second]), rng.choice(shapes), rng.choice(ids)
            case = rng.randrange(8)
            with writer:
                if case == 0:
                    writer.execute('UPDATE sessions SET title=? WHERE id=?', (f'case-renamed-{turn}', target))
                elif case == 1:
                    writer.execute('UPDATE sessions SET hidden=1-hidden WHERE id=?', (target,))
                elif case == 2:
                    writer.execute('UPDATE sessions SET pinned=1-pinned, archived=1-archived WHERE id=?', (target,))
                elif case == 3:
                    writer.execute('UPDATE sessions SET cwd=?, git_branch=? WHERE id=?',
                                   (rng.choice([alpha, beta]), f'branch-{turn}', target))
                elif case == 4:
                    writer.execute('UPDATE messages SET content=?, timestamp=? WHERE session_id=?',
                                   (f'fixture-reply-{turn}', 1_900_000_000 + turn, target))
                elif case == 5:
                    writer.execute('UPDATE state_meta SET value=json_set(value, \'$.principal_id\', ?) WHERE key=?',
                                   (actor.subject, policy_key(target)))
                elif case == 6:
                    writer.execute('INSERT INTO sessions(id, source, started_at) VALUES (?, ?, ?)',
                                   (f'fresh-{turn}', 'cli', 1_900_000_000 + turn))
                else:
                    writer.execute('INSERT OR REPLACE INTO state_meta(key, value) VALUES (?, ?)',
                                   (f'gateway.history_control.v1.{target}', json.dumps([actor.profile_id, actor.subject])))

            expected = _direct(owner, actor, **shape)
            actual = _poll(owner, actor, **shape)
            assert actual == expected, (turn, shape, actor.subject)
            if actual['next_cursor']:
                next_page = {**shape, 'cursor': actual['next_cursor']}
                assert _poll(owner, actor, **next_page) == _direct(owner, actor, **next_page)
            if actual['sessions']:
                actual['sessions'][0]['title'] = 'caller edit'
                assert _poll(owner, actor, **shape) == expected
        assert _poll(owner, first, session_ids=ids[:10]) == _direct(owner, first, session_ids=ids[:10])


def test_stored_poll_snapshot_keeps_an_external_commit_out_of_a_partly_cached_page(poll_store, monkeypatch):
    from threading import Event, Thread
    from tests.fixtures.storage_seed import seed_messages

    owner, actor = poll_store
    first = _chat(owner, actor, 'first', title='old first')
    seed_messages(owner.persistence, first, {'role': 'assistant', 'content': 'old reply'})
    second = _chat(owner, actor, 'second', title='old second')
    seed_messages(owner.persistence, second, {'role': 'assistant', 'content': 'second old reply'})
    expected = _direct(owner, actor, limit=1)
    assert expected['sessions'][0]['id'] == second
    assert expected['sessions'][0]['last_reply'] == 'second old reply'
    assert _poll(owner, actor, limit=1, picker=False)['sessions'][0]['id'] == second
    path = raw_holder(owner.persistence).db_path
    with closing(sqlite3.connect(path)) as writer, writer:
        writer.execute("INSERT INTO state_meta(key, value) VALUES ('synthetic.independent', '1')")

    entered, committed = Event(), Event()
    repo = type(owner.persistence.sessions)
    probe = repo.stored_picker_revision

    def gated(self, query):
        revision = probe(self, query)
        if not entered.is_set():
            entered.set()
            assert committed.wait(5)
        return revision

    monkeypatch.setattr(repo, 'stored_picker_revision', gated)

    def write():
        assert entered.wait(5)
        with closing(sqlite3.connect(path)) as writer, writer:
            writer.execute('UPDATE sessions SET title=? WHERE id=?', ('new second', second))
            writer.execute('UPDATE messages SET content=? WHERE session_id=?', ('second new reply', second))
            writer.execute('UPDATE messages SET content=?, timestamp=? WHERE session_id=?',
                           ('new reply', 1_900_000_000, first))
        committed.set()

    worker = Thread(target=write)
    worker.start()
    try:
        assert _poll(owner, actor, limit=1) == expected
    finally:
        worker.join(5)
    assert not worker.is_alive() and committed.is_set()
    after = _poll(owner, actor, limit=1)['sessions'][0]
    assert (after['id'], after['title'], after['last_reply']) == (first, 'old first', 'new reply')


@pytest.mark.parametrize('limit', [200, 20000])
def test_hub_picker_rechecks_mounted_chats_without_rebuilding(poll_store, monkeypatch, limit):
    owner, actor = poll_store
    cold = _chat(owner, actor, 'cold')
    sid = create_local_session(owner, actor, {'request_id': 'open', 'source': 'gui', 'model': 'fixture',
                                              'toolsets': []}).session_id
    live = owner.sessions[sid]
    seed_session(owner.persistence, 'writer', 'subagent', parent_session_id=sid, model_config={'_delegate_from': sid})
    expected = _poll(owner, actor, limit=limit)
    assert [row['id'] for row in expected['sessions']] == [cold]
    with closing(sqlite3.connect(raw_holder(owner.persistence).db_path)) as writer, writer:
        writer.execute("UPDATE sessions SET message_count=message_count+1 WHERE id='writer'")
    from gateway import rpc_latency
    with monkeypatch.context() as mp, rpc_latency.observe('session.list', {'scope': 'stored'}):
        mp.setattr(session_listing, '_stored_page', lambda *a, **kw: pytest.fail('stored page rebuilt'))
        assert _poll(owner, actor, limit=limit) == expected
        assert rpc_latency.current_stages()['page_hit_pct'] == 100
    owner.persistence.sessions.end(sid, 'tui_close')
    assert [row['id'] for row in _poll(owner, actor, limit=limit)['sessions']] == [sid, cold]
    live.subscribers['viewer'] = actor
    assert _poll(owner, actor, limit=limit) == expected
    live.subscribers.clear()
    assert _poll(owner, actor, limit=limit) == _direct(owner, actor, limit=limit)
    live.settling['started'] = {'status': 'started', 'admission_id': 'started', 'seq': 1}
    assert _poll(owner, actor, limit=limit) == expected
    owner.sessions.pop(sid)
    assert _poll(owner, actor, limit=limit) == _direct(owner, actor, limit=limit)


def test_stored_page_rechecks_cron_identity_after_unrelated_writes(poll_store, monkeypatch):
    from gateway import rpc_latency

    owner, actor = poll_store
    sid = _chat(owner, actor, 'scheduled')
    holder = raw_holder(owner.persistence)
    holder._execute_write(lambda conn: conn.execute("UPDATE sessions SET source='cron' WHERE id=?", (sid,)))
    first = _poll(owner, actor)
    assert [row['id'] for row in first['sessions']] == [sid]
    assert 'cron_job_id' not in first['sessions'][0]
    with monkeypatch.context() as mp:
        mp.setattr(session_listing, '_stored_page', lambda *a, **kw: pytest.fail('stored page rebuilt'))
        seed_session(owner.persistence, 'child', 'subagent', parent_session_id=sid, model_config={'_delegate_from': sid})
        assert _poll(owner, actor) == first
    monkeypatch.setattr(type(owner.persistence.sessions), 'cron_run_jobs', lambda self, ids: {sid: 'later-job'})
    holder._execute_write(lambda conn: conn.execute("UPDATE sessions SET title='noise' WHERE id='child'"))
    with rpc_latency.observe('session.list', {'scope': 'stored'}):
        assert _poll(owner, actor)['sessions'][0]['cron_job_id'] == 'later-job'
        assert {key: value for key, value in rpc_latency.current_stages().items() if key.startswith('miss_')} == {
            'miss_revision': 1,
        }


def test_mounted_recheck_does_not_reuse_generation_after_a_commit(poll_store, monkeypatch):
    owner, actor = poll_store
    sid = _chat(owner, actor, 'cold', title='old')
    create_local_session(owner, actor, {'request_id': 'mounted', 'source': 'gui', 'model': 'fixture', 'toolsets': []})
    assert _poll(owner, actor)['sessions'][0]['title'] == 'old'
    visible = session_listing._page_visible

    def commit(*args):
        monkeypatch.setattr(session_listing, '_page_visible', visible)
        owner.persistence.sessions.set_title(sid, 'new')
        return visible(*args)

    monkeypatch.setattr(session_listing, '_page_visible', commit)
    assert _poll(owner, actor)['sessions'][0]['title'] == 'new'


def test_stored_picker_ignores_a_busy_live_prefix_but_not_a_changed_cursor(poll_store, monkeypatch):
    from gateway import rpc_latency
    from persistence.conversation.messages import NewMessage

    owner, actor = poll_store
    db = owner.persistence
    old = _chat(owner, actor, 'old')
    fresh = _chat(owner, actor, 'fresh')
    sid = create_local_session(owner, actor, {'request_id': 'busy', 'source': 'gui', 'model': 'fixture',
                                              'toolsets': []}).session_id
    db.messages.append_batch(sid, [NewMessage(role='assistant', content='first')])
    before = _poll(owner, actor, limit=1)
    assert [row['id'] for row in before['sessions']] == [fresh] and before['next_cursor']
    expected_all = _poll(owner, actor, limit=20000)
    db.messages.append_batch(sid, [NewMessage(role='assistant', content='second')])
    assert _direct(owner, actor, limit=1) == before
    with monkeypatch.context() as mp:
        mp.setattr(session_listing, '_stored_page', lambda *a, **kw: pytest.fail('live update rebuilt stored page'))
        for limit, expected in [(1, before), (20000, expected_all)]:
            with rpc_latency.observe('session.list'):
                assert _poll(owner, actor, limit=limit) == expected
                assert rpc_latency.current_stages()['page_hit_pct'] == 100
    with closing(sqlite3.connect(raw_holder(db).db_path)) as writer, writer:
        writer.execute('UPDATE messages SET timestamp=1 WHERE session_id=?', (sid,))
        writer.execute('UPDATE sessions SET last_activity_at=NULL, started_at=1 WHERE id=?', (sid,))
    after = _poll(owner, actor, limit=1)
    assert after == _direct(owner, actor, limit=1) and after['next_cursor'] != before['next_cursor']
    assert [row['id'] for row in _poll(owner, actor, limit=1, cursor=after['next_cursor'])['sessions']] == [old]
    db.sessions.end(sid, 'tui_close')
    assert _poll(owner, actor, limit=20000) == _direct(owner, actor, limit=20000) != expected_all


@pytest.mark.parametrize('mounted', [True, False])
def test_picker_revalidates_compressed_owner_across_unrelated_writes(poll_store, monkeypatch, mounted):
    from dataclasses import replace
    from persistence.conversation.lineage import CompressionChild
    from persistence.conversation.messages import NewMessage
    from tests.fixtures.storage_holder import policy_key

    owner, actor = poll_store
    db = owner.persistence
    _chat(owner, actor, 'older')
    sid = create_local_session(owner, actor, {'request_id': 'owner', 'source': 'gui', 'model': 'fixture',
                                              'toolsets': []}).session_id
    assert db.coordination.try_acquire_compression_lock(session_id=sid, holder='fixture')
    try:
        db.lineage.publish_compression_child(sid, CompressionChild(session_id='tip', source='gui'),
            [NewMessage(role='assistant', content='rotated')], compression_lock_holder='fixture')
    finally:
        db.coordination.release_compression_lock(session_id=sid, holder='fixture')
    db.sessions.end('tip', 'tui_close')
    if not mounted:
        owner.sessions.pop(sid)
    peer = replace(actor, transport_id='peer')
    owner._native_legacy_transports[peer.transport_id] = peer
    expected = _poll(owner, actor, limit=1)
    assert expected == _direct(owner, actor, limit=1)
    assert expected['sessions'][0]['id'] == sid and expected['next_cursor']
    seed_session(db, 'child', 'subagent', parent_session_id=sid, model_config={'_delegate_from': sid})
    with monkeypatch.context() as mp:
        mp.setattr(session_listing, '_stored_page', lambda *a, **kw: pytest.fail('rotated page rebuilt'))
        assert _poll(owner, peer, limit=1) == expected
    if mounted:
        owner.sessions[sid].subscribers['viewer'] = actor
    else:
        with closing(sqlite3.connect(raw_holder(db).db_path)) as writer, writer:
            writer.execute("UPDATE state_meta SET value=json_set(value, '$.principal_id', 'other') WHERE key=?",
                           (policy_key(sid),))
    after = _poll(owner, peer, limit=1)
    assert after == _direct(owner, peer, limit=1) and after != expected


def test_picker_reconnect_rechecks_native_transport_before_reuse(poll_store, monkeypatch):
    from dataclasses import replace

    owner, actor = poll_store
    sid = _chat(owner, actor, 'owner')
    expected = _poll(owner, actor)
    assert [row['id'] for row in expected['sessions']] == [sid]
    peer = replace(actor, transport_id='peer')
    assert not _poll(owner, peer)['sessions']
    owner._native_legacy_transports[peer.transport_id] = peer
    with monkeypatch.context() as mp:
        mp.setattr(session_listing, '_stored_page', lambda *a, **kw: pytest.fail('stored page rebuilt'))
        assert _poll(owner, peer) == expected
    foreign = replace(actor, subject='other', transport_id='other')
    owner._native_legacy_transports[foreign.transport_id] = foreign
    assert not _poll(owner, foreign)['sessions']
    owner._native_legacy_transports.pop(peer.transport_id)
    assert not _poll(owner, peer)['sessions']


@pytest.mark.parametrize('after_lookup', [False, True], ids=['before-lookup', 'after-lookup'])
def test_mounted_stored_cache_hit_does_not_restore_retired_session(poll_store, monkeypatch, after_lookup):
    from gateway import rpc_latency
    from gateway.session_retirement import LISTING_READ, retire_idle

    owner, actor = poll_store
    sid = create_local_session(owner, actor, {'request_id': 'mounted', 'source': 'gui', 'model': 'fixture',
                                              'toolsets': []}).session_id
    live = owner.sessions[sid]
    owner.persistence.sessions.end(sid, 'tui_close')
    expected = _poll(owner, actor)
    assert [row['id'] for row in expected['sessions']] == [sid]
    with rpc_latency.observe('session.list', {'scope': 'stored'}):
        assert _poll(owner, actor) == expected
        assert rpc_latency.current_stages()['page_hit_pct'] == 100

    retired = False

    def retire():
        nonlocal retired
        if not retired:
            retired = True
            assert retire_idle(owner, sid, live, sid)

    if after_lookup:
        class RetiringSessions(dict):
            def __contains__(self, key):
                present = super().__contains__(key)
                if present and key == sid and LISTING_READ.get():
                    retire()
                return present

            def get(self, key, default=None):
                value = super().get(key, default)
                if value is live and key == sid and LISTING_READ.get():
                    retire()
                return value

        monkeypatch.setattr(owner, 'sessions', RetiringSessions(owner.sessions))
    else:
        authorize_request = owner._authorize_request

        def authorize_and_retire(actor, ref, capability):
            authorize_request(actor, ref, capability)
            if ref.session_id == sid and LISTING_READ.get():
                retire()

        monkeypatch.setattr(owner, '_authorize_request', authorize_and_retire)

    assert _poll(owner, actor) == expected
    assert retired
    assert sid not in owner.sessions
