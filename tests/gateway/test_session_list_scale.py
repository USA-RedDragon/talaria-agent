"""The stored session listing on a store shaped like a busy owner's: hundreds of local chats with large stored
system prompts beside thousands of delegate rows. A page must not resolve prompt text per row, and its reads
per row stay bounded (the hub polls it from every open page)."""
import collections
import contextlib
import json
import time
from types import SimpleNamespace

import pytest
from tests.fixtures.storage_holder import holder_type
from tests.fixtures.storage_seed import seed_session

from gateway.session_contract import SessionActor

_CAPS = frozenset({'session:create', 'session:read', 'session:submit'})
LOCAL = 120
SUBAGENTS = 600
PROMPT = 'You are an agent. ' * 2000  # ~34 KB, as a stored system prompt


@pytest.fixture
def busy(tmp_path, monkeypatch):
    import asyncio
    from gateway import run
    from gateway.config import GatewayConfig
    from gateway.session import SessionStore
    from gateway.session_authority import initialize_session_authority
    from gateway.session_local import create_local_session
    monkeypatch.setattr(run, '_load_gateway_config', lambda: {'platform_toolsets': {'cli': []}})
    store = SessionStore(tmp_path / 'sessions', GatewayConfig())
    runner = SimpleNamespace(session_store=store, _session_db=store.persistence, adapters={}, _draining=False,
                             _cached_agent_for=lambda route: None)
    runner._adapter_for_source = lambda source: runner.adapters.get(source.platform)
    authority = asyncio.run(initialize_session_authority(runner, profile_id=str(tmp_path / 'home'), instance_id='i'))
    actor = SessionActor('owner', authority.profile_id, _CAPS, 'socket')
    db = authority.persistence
    ids = []
    for i in range(LOCAL):
        ref = create_local_session(authority, actor, {'request_id': f'chat-{i}', 'source': 'gui', 'cwd': str(tmp_path),
                                                      'model': 'frozen', 'toolsets': []})
        db.sessions.update_system_prompt(ref.session_id, PROMPT + str(i))
        authority.__dict__.setdefault("_test_live", {})[ref.session_id] = authority.sessions.pop(ref.session_id)
        ids.append(ref.session_id)
    for i in range(SUBAGENTS):
        seed_session(db, f'sub-{i}', 'subagent', parent_session_id=ids[i % len(ids)],
                     model_config={'_delegate_from': ids[i % len(ids)]})
    peer = SessionActor('owner', authority.profile_id, _CAPS, 'peer')
    authority._native_legacy_transports = {peer.transport_id: peer}
    yield authority, peer, ids
    with contextlib.suppress(Exception):
        db.close()
    with contextlib.suppress(Exception):
        store.persistence.close()


@contextlib.contextmanager
def _statements(monkeypatch):
    """Every SQL statement the read connections run, in order."""
    seen = []
    original = holder_type()._read_ctx

    @contextlib.contextmanager
    def traced(self, *args, **kwargs):
        with original(self, *args, **kwargs) as conn:
            if conn is None:  # ``pooled_only`` with no pooled reader free
                yield conn
                return
            conn.set_trace_callback(seen.append)
            try:
                yield conn
            finally:
                conn.set_trace_callback(None)
    monkeypatch.setattr(holder_type(), '_read_ctx', traced)
    yield seen
    monkeypatch.undo()


def test_live_owners_in_stored_pages_are_checked_in_bulk(busy, monkeypatch):
    from gateway.session_listing import stored_picker_sessions
    authority, peer, ids = busy
    authority.sessions.update(authority._test_live)
    for sid in ids:
        authority.persistence.sessions.end(sid, 'tui_close')
    authority.sessions[ids[0]].subscribers['viewer'] = object()
    authority.sessions[ids[1]].settling['masked'] = {'status': 'started', 'admission_id': 'masked', 'seq': 1}
    foreign = SessionActor('someone-else', authority.profile_id, _CAPS, 'foreign')
    authority._native_legacy_transports[foreign.transport_id] = foreign
    with _statements(monkeypatch) as seen:
        actual = _listed(authority, peer)
    assert actual == set(ids[2:])
    assert not _listed(authority, foreign)
    assert not any('system_prompts' in sql for sql in seen)
    assert len(seen) < 30
    page = stored_picker_sessions(authority, peer, limit=10, session_ids=ids[:5])
    assert [r['id'] for r in page['sessions']] == ids[2:5]


def test_a_page_reads_no_prompt_text_and_few_statements_per_row(busy, monkeypatch):
    from gateway.session_listing import stored_picker_sessions
    authority, peer, _ids = busy
    stored_picker_sessions(authority, peer, limit=100, picker=True)  # warm
    with _statements(monkeypatch) as seen:
        page = stored_picker_sessions(authority, peer, limit=100, picker=True)
    assert len(page['sessions']) == 100
    assert not [sql for sql in seen if 'system_prompts' in sql], 'a listing page resolved stored prompt text'
    assert len(seen) <= 100 * 10 + 20, f'{len(seen)} statements for 100 rows'


def test_a_post_commit_page_crosses_sqlite_in_batches(busy, monkeypatch):
    """Even one fetchall drops the GIL for each sqlite3_step. Count result rows, not statements or wall time."""
    from gateway.session_listing import stored_picker_sessions
    from tests.fixtures.storage_holder import raw_holder

    authority, peer, ids = busy
    first = stored_picker_sessions(authority, peer, limit=200, picker=True)
    assert len(first['sessions']) == LOCAL
    title = 'new 🦊 "title"\nwith punctuation, [null]'
    raw_holder(authority.persistence)._execute_write(lambda conn: conn.execute(
        'UPDATE sessions SET title=? WHERE id=?', (title, ids[3])))
    next(row for row in first['sessions'] if row['id'] == ids[3])['title'] = title
    returned = collections.Counter()
    original = holder_type()._read_ctx
    active = set()

    @contextlib.contextmanager
    def counting(self, *args, **kwargs):
        with original(self, *args, **kwargs) as conn:
            if conn is None or conn in active:  # nested reads reuse the snapshot's connection
                yield conn
                return
            factory = conn.row_factory

            def counted(cursor, values):
                returned[cursor.description[0][0][:50]] += 1
                return factory(cursor, values) if factory else values

            active.add(conn)
            conn.row_factory = counted
            try:
                yield conn
            finally:
                conn.row_factory = factory
                active.remove(conn)

    monkeypatch.setattr(holder_type(), '_read_ctx', counting)
    assert stored_picker_sessions(authority, peer, limit=200, picker=True) == first
    assert sum(returned.values()) < 30, returned


def test_a_page_by_ids_costs_a_few_statements_per_id(busy, monkeypatch):
    from gateway.session_listing import stored_picker_sessions
    authority, peer, ids = busy
    asked = ids[:40]
    stored_picker_sessions(authority, peer, limit=100, session_ids=asked, picker=True)
    with _statements(monkeypatch) as seen:
        page = stored_picker_sessions(authority, peer, limit=100, session_ids=asked, picker=True)
    assert len(page['sessions']) == 40
    assert not [sql for sql in seen if 'system_prompts' in sql]
    assert len(seen) <= 40 * 10 + 20, f'{len(seen)} statements for 40 ids'


def test_the_normal_page_stays_fast(busy):
    from gateway.session_listing import stored_picker_sessions
    authority, peer, ids = busy
    stored_picker_sessions(authority, peer, limit=100, picker=True)
    start = time.perf_counter()
    stored_picker_sessions(authority, peer, limit=100, picker=True)
    page_ms = (time.perf_counter() - start) * 1000
    start = time.perf_counter()
    stored_picker_sessions(authority, peer, limit=100, session_ids=ids[:20], picker=True)
    ids_ms = (time.perf_counter() - start) * 1000
    print(f'page={page_ms:.0f}ms ids={ids_ms:.0f}ms')
    assert page_ms < 500 and ids_ms < 250  # CI headroom over the ~10x lower measured cost



def test_a_compact_get_is_the_full_row_without_prompt_text(busy):
    authority, _peer, ids = busy
    db = authority.persistence
    full, compact = db.sessions.get(ids[0]), db.sessions.get(ids[0], compact=True)
    assert full.system_prompt.startswith(PROMPT) and not compact.system_prompt
    assert (full.session_id, full.source, full.session_key, full.chat_id, full.user_id, full.title) == (
        compact.session_id, compact.source, compact.session_key, compact.chat_id, compact.user_id, compact.title)


def test_the_listing_scans_only_the_rows_it_admits(busy, monkeypatch):
    """Delegate rows outnumber chats; the listing's passes must read the partial index, not every row."""
    from tests.fixtures.storage_holder import raw_holder
    from gateway.session_listing import stored_picker_sessions
    authority, peer, _ids = busy
    with _statements(monkeypatch) as seen:
        stored_picker_sessions(authority, peer, limit=50, picker=True)
    chain = next(sql for sql in seen if 'WITH RECURSIVE chain' in sql)
    marks = chain.count('?')
    with raw_holder(authority.persistence)._read_ctx() as conn:
        plan = ' '.join(row[3] for row in conn.execute(
            'EXPLAIN QUERY PLAN ' + chain, [('kanban', 'tool', 'oneshot', 'api_server')[i % 4] if i < marks - 2 else 50
                                            for i in range(marks)]).fetchall())
    assert plan.count('SCAN s USING INDEX idx_sessions_listable') == 2, plan  # the seed pass and the page pass
    assert 'SCAN s ' not in plan.replace('SCAN s USING INDEX idx_sessions_listable', ''), plan


def test_a_warm_page_judges_its_rows_in_a_few_reads(busy, monkeypatch):
    """A page judges each row from reads made for its whole batch: rows already judged under the same receipts, rows
    and admissions cost no read of their own (each statement is a GIL hand-off on a busy gateway)."""
    from gateway.session_listing import stored_picker_sessions
    authority, peer, _ids = busy
    stored_picker_sessions(authority, peer, limit=100)  # warm
    with _statements(monkeypatch) as seen:
        page = stored_picker_sessions(authority, peer, limit=100)
    assert len(page['sessions']) == 100
    assert len(seen) <= 12, '\n'.join(seen)


def _rewrite_receipt(authority, sid, **changes):
    from tests.fixtures.storage_holder import policy_key, raw_holder
    holder = raw_holder(authority.persistence)
    with holder._read_ctx() as conn:
        receipt = json.loads(conn.execute('SELECT value FROM state_meta WHERE key=?', (policy_key(sid),)).fetchone()[0])
    before = {key: receipt.get(key) for key in changes}
    receipt.update(changes)
    holder._execute_write(lambda conn: conn.execute('UPDATE state_meta SET value=? WHERE key=?',
                                                    (json.dumps(receipt), policy_key(sid))))
    return before


def _listed(authority, peer):
    from gateway.session_listing import stored_picker_sessions
    return {row['id'] for row in stored_picker_sessions(authority, peer, limit=200)['sessions']}


def test_a_judged_row_is_judged_again_when_its_receipt_changes(busy):
    authority, peer, ids = busy
    assert ids[3] in _listed(authority, peer)
    before = _rewrite_receipt(authority, ids[3], principal_id='someone-else')
    assert ids[3] not in _listed(authority, peer)
    _rewrite_receipt(authority, ids[3], **before)
    assert ids[3] in _listed(authority, peer)


def test_a_judged_row_is_judged_again_when_an_admission_waits_on_it(busy):
    from tests.fixtures.storage_holder import raw_holder
    authority, peer, ids = busy
    assert ids[4] in _listed(authority, peer)
    holder = raw_holder(authority.persistence)
    holder._execute_write(lambda conn: conn.execute(
        "INSERT INTO session_admissions (admission_id, request_id, principal_id, target_session_id, lineage_json, "
        "payload_json, payload_digest, intent, status) VALUES ('a1', 'r1', 'owner', ?, '[]', '{}', 'd', 'queue', "
        "'queued')", (ids[4],)))
    assert ids[4] not in _listed(authority, peer)
    holder._execute_write(lambda conn: conn.execute("UPDATE session_admissions SET status='terminal'"))
    assert ids[4] in _listed(authority, peer)


def test_a_judged_row_is_judged_again_once_it_goes_live(busy, monkeypatch):
    """A row whose chat is live again is judged by its live session, never by the stored verdict."""
    from gateway import session_listing
    authority, peer, ids = busy
    assert ids[5] in _listed(authority, peer)
    judged = []
    original = session_listing._closed_local_session

    def spy(authority_, actor, row, tip, live_facts):
        judged.append(row.session_id)
        return original(authority_, actor, row, tip, live_facts)
    monkeypatch.setattr(session_listing, '_closed_local_session', spy)
    monkeypatch.setitem(authority.sessions, ids[5], object())  # a live handle: the live branch judges it
    with contextlib.suppress(Exception):
        session_listing.stored_picker_sessions(authority, peer, limit=200)
    assert ids[5] in judged


def test_cold_closed_picker_batches_owner_and_reply_reads(busy, monkeypatch):
    from gateway import session_listing
    from tests.fixtures.storage_seed import seed_messages
    authority, peer, ids = busy
    replies = {sid: sid[:18] for sid in ids[::9]}
    for sid, reply in replies.items():
        seed_messages(authority.persistence, sid, {'role': 'assistant', 'content': 'older'},
                       {'role': 'assistant', 'content': reply})
    with _statements(monkeypatch) as statements:
        page = session_listing.stored_picker_sessions(authority, peer, limit=20000, picker=True)
    assert {row['id'] for row in page['sessions']} == set(ids)
    assert len(statements) < 40, len(statements)
    assert all(row['last_reply'] == replies.get(row['id']) for row in page['sessions'])
    monkeypatch.setattr(session_listing._ListingReceipts, 'get', lambda self, sid: None)
    monkeypatch.setattr(session_listing, '_verdict_memo', lambda _: session_listing._Verdicts())
    direct = session_listing.stored_picker_sessions(authority, peer, limit=20000, picker=True, uncached=True)
    assert json.dumps(page) == json.dumps(direct)
