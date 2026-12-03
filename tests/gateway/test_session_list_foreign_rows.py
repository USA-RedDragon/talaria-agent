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
