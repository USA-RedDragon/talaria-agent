"""The stored picker on a store where most local rows belong to another principal (a scheduler's runs).

Production, Dec 2026: 828 listed rows, 666 of them cron runs the hub's owner is never offered, 159 offered. Each
hub poll walked every row: it projected each one's preview, re-read each rejected row on its own, and listed in
five batches. A rejected row must cost no read of its own, the listing must not project what the page will not
show, and a mostly-rejected listing must not take a batch per page size.
"""
import contextlib
import time
from types import SimpleNamespace

import pytest

from gateway.session_contract import SessionActor

_CAPS = frozenset({'session:create', 'session:read', 'session:submit'})
OWN = 30
FOREIGN = 700


@pytest.fixture
def foreign(tmp_path, monkeypatch):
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
    owner = SessionActor('owner', authority.profile_id, _CAPS, 'socket')
    scheduler = SessionActor('cron-owner', authority.profile_id, _CAPS, 'cron-ticker')
    own, theirs = [], []
    for i in range(OWN + FOREIGN):
        # Interleaved, newest last: the owner's chats are spread through the listing as in production.
        actor = owner if i % ((OWN + FOREIGN) // OWN) == 0 and len(own) < OWN else scheduler
        ref = create_local_session(authority, actor, {'request_id': f'chat-{i}', 'source': 'gui', 'cwd': str(tmp_path),
                                                      'model': 'frozen', 'toolsets': []})
        authority.sessions.pop(ref.session_id)
        (own if actor is owner else theirs).append(ref.session_id)
    peer = SessionActor('owner', authority.profile_id, _CAPS, 'peer')
    authority._native_legacy_transports = {peer.transport_id: peer}
    yield authority, peer, own, theirs
    with contextlib.suppress(Exception):
        store.persistence.close()


@contextlib.contextmanager
def _statements(monkeypatch):
    from tests.fixtures.storage_holder import holder_type
    seen = []
    original = holder_type()._read_ctx

    @contextlib.contextmanager
    def traced(self, *args, **kwargs):
        with original(self, *args, **kwargs) as conn:
            if conn is None:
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


def _page(authority, peer):
    from gateway.session_listing import stored_picker_sessions
    return stored_picker_sessions(authority, peer, limit=200, picker=True)


def test_the_page_offers_only_the_owners_rows(foreign):
    authority, peer, own, _theirs = foreign
    assert {row['id'] for row in _page(authority, peer)['sessions']} == set(own)


def test_a_warm_page_reads_no_rejected_row_on_its_own(foreign, monkeypatch):
    authority, peer, _own, _theirs = foreign
    _page(authority, peer)  # warm
    with _statements(monkeypatch) as seen:
        page = _page(authority, peer)
    assert len(page['sessions']) == OWN
    # A handful per batch, plus each offered row's last-reply read; nothing per rejected row.
    assert len(seen) <= OWN + 20, f'{len(seen)} statements:\n' + '\n'.join(sql[:120] for sql in seen[:60])


def test_the_listing_projects_no_preview_for_rows_it_judges(foreign, monkeypatch):
    authority, peer, _own, _theirs = foreign
    with _statements(monkeypatch) as seen:
        _page(authority, peer)
    listings = [sql for sql in seen if 'WITH RECURSIVE chain' in sql]
    assert listings and not [sql for sql in listings if "m.role = 'user'" in sql]


def test_a_mostly_rejected_listing_reads_in_few_batches(foreign, monkeypatch):
    authority, peer, _own, _theirs = foreign
    with _statements(monkeypatch) as seen:
        _page(authority, peer)
    assert len([sql for sql in seen if 'WITH RECURSIVE chain' in sql]) <= 2


def test_a_page_with_nothing_written_since_reuses_the_last_reads(foreign, monkeypatch):
    """The hub asks the same page every few seconds; with no commit since, the store is not read again."""
    authority, peer, _own, _theirs = foreign
    _page(authority, peer)  # learns how far the listing walks
    first = _page(authority, peer)
    with _statements(monkeypatch) as seen:
        again = _page(authority, peer)
    assert again == first
    assert not [sql for sql in seen if 'WITH RECURSIVE chain' in sql or 'state_meta' in sql], '\n'.join(seen)


def test_a_commit_from_another_connection_is_read_on_the_next_page(foreign):
    import sqlite3
    from tests.fixtures.storage_holder import raw_holder
    authority, peer, own, _theirs = foreign
    _page(authority, peer)
    other = sqlite3.connect(raw_holder(authority.persistence).db_path)
    with other:
        other.execute("INSERT INTO messages (session_id, role, content, timestamp) VALUES (?, 'user', 'from elsewhere', ?)",
                      (own[5], time.time()))
        other.execute("UPDATE sessions SET title = 'renamed elsewhere' WHERE id = ?", (own[6],))
    other.close()
    rows = {row['id']: row for row in _page(authority, peer)['sessions']}
    assert rows[own[5]]['preview'] == 'from elsewhere'
    assert rows[own[6]]['title'] == 'renamed elsewhere'


def test_a_reused_page_still_judges_the_asker(foreign):
    """Only store reads are reused: another principal asking the same page gets its own verdicts."""
    authority, peer, own, _theirs = foreign
    assert {row['id'] for row in _page(authority, peer)['sessions']} == set(own)
    stranger = SessionActor('stranger', authority.profile_id, _CAPS, 'peer2')
    authority._native_legacy_transports[stranger.transport_id] = stranger
    from gateway.session_listing import stored_picker_sessions
    assert stored_picker_sessions(authority, stranger, limit=200, picker=True)['sessions'] == []


def _chat_commit(authority, sid):
    """A commit like a running chat's: a new message, no receipt touched."""
    import sqlite3
    from tests.fixtures.storage_holder import raw_holder
    other = sqlite3.connect(raw_holder(authority.persistence).db_path)
    with other:
        other.execute("INSERT INTO messages (session_id, role, content, timestamp) VALUES (?, 'assistant', 'hi', ?)",
                      (sid, time.time()))
    other.close()


def test_a_page_after_a_chat_commit_reads_no_receipt_text(foreign, monkeypatch):
    """Chats commit every second on a busy gateway; receipts (30 KB each) change only when a chat is created,
    reset or moved. A page after a chat's commit must not read every receipt again."""
    authority, peer, own, _theirs = foreign
    _page(authority, peer)
    _chat_commit(authority, own[1])
    with _statements(monkeypatch) as seen:
        page = _page(authority, peer)
    assert {row['id'] for row in page['sessions']} == set(own)
    receipt_reads = [sql for sql in seen if 'CAST(value AS BLOB)' in sql or "GLOB 'gateway.local_policy" in sql
                     or 'json_array_length' in sql]
    assert not receipt_reads, '\n'.join(sql[:160] for sql in receipt_reads)


def test_a_page_after_a_chat_commit_rebuilds_only_the_changed_rows(foreign, monkeypatch):
    """Every listed row was built into a record on every poll; only the rows a commit changed need it."""
    import persistence.sqlite.conversation.sessions as repo
    authority, peer, own, _theirs = foreign
    _page(authority, peer)
    _chat_commit(authority, own[1])
    built = []
    original = repo.session_record
    monkeypatch.setattr(repo, 'session_record', lambda row: built.append(row['id']) or original(row))
    rows = {row['id']: row for row in _page(authority, peer)['sessions']}
    assert len(built) <= 3, built
    assert rows[own[1]]['last_reply'] == 'hi'


def _other(authority):
    import sqlite3
    from tests.fixtures.storage_holder import raw_holder
    return sqlite3.connect(raw_holder(authority.persistence).db_path)


def test_a_page_after_a_chat_commit_reads_only_that_chats_messages(foreign, monkeypatch):
    authority, peer, own, _theirs = foreign
    _page(authority, peer)
    _chat_commit(authority, own[2])
    with _statements(monkeypatch) as seen:
        _page(authority, peer)
    replies = [sql for sql in seen if "role = 'assistant'" in sql]
    assert len(replies) <= 1, '\n'.join(sql[:140] for sql in replies)
    assert not [sql for sql in replies if own[2] not in sql]


def test_a_reply_deactivated_elsewhere_leaves_the_next_page(foreign):
    authority, peer, own, _theirs = foreign
    _chat_commit(authority, own[9])
    assert {row['id']: row for row in _page(authority, peer)['sessions']}[own[9]]['last_reply'] == 'hi'
    other = _other(authority)
    with other:
        other.execute("UPDATE messages SET active = 0 WHERE session_id = ?", (own[9],))
    other.close()
    assert {row['id']: row for row in _page(authority, peer)['sessions']}[own[9]]['last_reply'] is None


def test_a_first_prompt_deleted_elsewhere_leaves_the_next_page(foreign):
    authority, peer, own, _theirs = foreign
    other = _other(authority)
    with other:
        other.execute("INSERT INTO messages (session_id, role, content, timestamp) VALUES (?, 'user', 'first', ?)",
                      (own[10], time.time()))
    other.close()
    assert {row['id']: row for row in _page(authority, peer)['sessions']}[own[10]]['preview'] == 'first'
    other = _other(authority)
    with other:
        other.execute("DELETE FROM messages WHERE session_id = ?", (own[10],))
    other.close()
    assert {row['id']: row for row in _page(authority, peer)['sessions']}[own[10]]['preview'] is None


def test_a_receipt_rewritten_by_another_connection_is_judged_again(foreign):
    import json
    import sqlite3
    from tests.fixtures.storage_holder import policy_key, raw_holder
    authority, peer, own, _theirs = foreign
    assert own[7] in {row['id'] for row in _page(authority, peer)['sessions']}
    other = sqlite3.connect(raw_holder(authority.persistence).db_path)
    with other:
        receipt = json.loads(other.execute('SELECT value FROM state_meta WHERE key=?', (policy_key(own[7]),)).fetchone()[0])
        receipt['principal_id'] = 'someone-else'
        other.execute('UPDATE state_meta SET value=? WHERE key=?', (json.dumps(receipt), policy_key(own[7])))
    other.close()
    assert own[7] not in {row['id'] for row in _page(authority, peer)['sessions']}


def test_a_trashed_row_leaves_the_next_page(foreign):
    import sqlite3
    from tests.fixtures.storage_holder import raw_holder
    authority, peer, own, _theirs = foreign
    _page(authority, peer)
    other = sqlite3.connect(raw_holder(authority.persistence).db_path)
    with other:
        other.execute("INSERT INTO state_meta (key, value) VALUES (?, '{}')", ('gateway.trash.v1.' + own[8],))
    other.close()
    assert own[8] not in {row['id'] for row in _page(authority, peer)['sessions']}


def test_a_repeated_page_ranks_its_listing_once(foreign, monkeypatch):
    """A page walks as far as the last one did: one ranking pass, not one per batch."""
    authority, peer, own, _theirs = foreign
    _page(authority, peer)
    _chat_commit(authority, own[3])
    with _statements(monkeypatch) as seen:
        page = _page(authority, peer)
    assert {row['id'] for row in page['sessions']} == set(own)
    assert len([sql for sql in seen if 'WITH RECURSIVE chain' in sql]) == 1


def test_previews_still_come_from_each_offered_rows_segment(foreign):
    from tests.fixtures.storage_holder import raw_holder
    authority, peer, own, _theirs = foreign
    holder = raw_holder(authority.persistence)
    holder._execute_write(lambda conn: conn.execute(
        "INSERT INTO messages (session_id, role, content, timestamp) VALUES (?, 'user', 'hello there', ?)",
        (own[3], time.time())))
    rows = {row['id']: row for row in _page(authority, peer)['sessions']}
    assert rows[own[3]]['preview'] == 'hello there'
    assert rows[own[4]]['preview'] is None
