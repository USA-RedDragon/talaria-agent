"""The stored picker on a store of old unadopted rows where most rows are ones the picker never offers.

Lab store at production scale, Dec 2026: 2970 rows, 2056 of them delegate runs left without a parent and 738 cron
runs, none ever offered; 117 old CLI/GUI chats offered. Each hub poll (every ~6 s) walked all of them and re-read every
local row two more times by id (its tip, then again to judge it as legacy history): ~85% of the gateway's RPC CPU. A
row the picker can never offer must leave the listing in SQL, and a listed row must not be read again by id.
"""
import contextlib
from types import SimpleNamespace

import pytest
from tests.fixtures.storage_seed import seed_session

from gateway.session_contract import SessionActor

_CAPS = frozenset({'session:create', 'session:read', 'session:submit'})
OWN = 40
DROPPED = 300


def _authority(tmp_path, monkeypatch):
    import asyncio
    from gateway import run
    from gateway.config import GatewayConfig
    from gateway.session import SessionStore
    from gateway.session_authority import initialize_session_authority
    monkeypatch.setattr(run, '_load_gateway_config', lambda: {'platform_toolsets': {'cli': []}})
    store = SessionStore(tmp_path / 'sessions', GatewayConfig())
    runner = SimpleNamespace(session_store=store, _session_db=store.persistence, adapters={}, _draining=False,
                             _cached_agent_for=lambda route: None)
    runner._adapter_for_source = lambda source: runner.adapters.get(source.platform)
    authority = asyncio.run(initialize_session_authority(runner, profile_id=str(tmp_path / 'home'), instance_id='i'))
    peer = SessionActor('owner', authority.profile_id, _CAPS, 'peer')
    authority._native_legacy_transports = {peer.transport_id: peer}
    return store, authority, peer


@pytest.fixture
def legacy(tmp_path, monkeypatch):
    """Old unadopted rows, interleaved: the owner's CLI chats among cron runs, parentless delegate runs and ACP rows."""
    store, authority, peer = _authority(tmp_path, monkeypatch)
    db = authority.persistence
    own = []
    for i in range(OWN + DROPPED):
        if i % ((OWN + DROPPED) // OWN) == 0 and len(own) < OWN:
            own.append(seed_session(db, f'cli-{i:04d}', 'cli', title=f'chat {i}'))
        else:
            seed_session(db, f'drop-{i:04d}', ('cron', 'subagent', 'cron', 'acp', 'local')[i % 5], title=f'run {i}')
    yield authority, peer, own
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


def _page(authority, peer, **kwargs):
    from gateway.session_listing import stored_picker_sessions
    return stored_picker_sessions(authority, peer, limit=200, **kwargs)


def test_the_page_offers_the_old_local_chats_and_nothing_else(legacy):
    authority, peer, own = legacy
    page = _page(authority, peer)
    assert [row['id'] for row in page['sessions']] == list(reversed(own))
    assert page['next_cursor'] is None
    assert [row['id'] for row in _page(authority, peer, picker=True)['sessions']] == list(reversed(own))


def test_rows_the_picker_never_offers_leave_the_listing_in_sql(legacy, monkeypatch):
    """Delegate, ACP and unowned cron/local rows are never offered: the listing must not return them to be judged."""
    authority, peer, own = legacy
    store = authority.persistence
    listed = []
    original = type(store.sessions).list_sessions

    def counted(self, *args, **kwargs):
        rows = original(self, *args, **kwargs)
        listed.extend(entry.session.session_id for entry in rows)
        return rows
    monkeypatch.setattr(type(store.sessions), 'list_sessions', counted)
    _page(authority, peer)
    assert sorted(listed) == sorted(own)


def test_a_listed_row_is_not_read_again_by_id(legacy, monkeypatch):
    """The listing already read each row: judging it (its tip, its legacy checks) reads it by id no more."""
    authority, peer, _own = legacy
    _page(authority, peer)  # warm
    store = authority.persistence
    gets = []
    original = type(store.sessions).get

    def counted(self, session_id, **kwargs):
        gets.append(session_id)
        return original(self, session_id, **kwargs)
    monkeypatch.setattr(type(store.sessions), 'get', counted)
    with _statements(monkeypatch) as seen:
        page = _page(authority, peer)
    assert len(page['sessions']) == OWN
    assert gets == []
    # Per offered row only its history authorization (row + binding) remains, whatever the dropped rows number.
    assert len(seen) <= 2 * OWN + 12, '\n'.join(seen)


def test_a_cursor_from_another_drop_rule_is_refused(legacy):
    """Offsets count the rows the listing returns: a cursor minted under other dropped labels names other rows."""
    from persistence.core.errors import AuthorityRefusal
    from gateway import session_listing
    authority, peer, _own = legacy
    stale = session_listing._encode_cursor(5, (None, None, False))
    with pytest.raises(AuthorityRefusal):
        session_listing.stored_picker_sessions(authority, peer, limit=10, cursor=stale)
