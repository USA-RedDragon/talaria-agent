"""``session.list``'s stored scope looks chats up by id (``session_ids``), without reading the history.

The hub finds a user's pinned chats this way: a 20000-row listing of a big store took longer than the hub waits
and left the sidebar without its pins.

Invariants:
  1. Only the asked rows come back, whatever their age, and an id Hermes lacks or this picker does not offer is skipped.
  2. The lookup reads no listing page: its cost follows the ids asked, not the size of the store.
  3. ``session_ids`` is a list of 1 to 100 non-empty strings, stored scope only, and takes no cursor, query,
     workspace or title.
"""
import pytest

from tests.gateway.test_session_list_cursor import _stored

_ROWS = [(f's{n:03}', f'chat {n}', n % 5 != 1) for n in range(240)]


@pytest.mark.asyncio
async def test_the_asked_rows_come_back_and_the_rest_do_not(tmp_path, monkeypatch):
    async with _stored(tmp_path, monkeypatch, _ROWS) as listing:
        # s006 and s241 are not offered or do not exist; s000 is the oldest row, past any newest page.
        reply = await listing(scope='stored', picker=True, limit=20000, session_ids=['s000', 's006', 'nope', 's239'])
        assert 'result' in reply, reply
        rows = reply['result']['sessions']
        assert sorted(row['id'] for row in rows) == ['s000', 's239']
        assert reply['result']['next_cursor'] is None
        assert {row['title'] for row in rows} == {'chat 0', 'chat 239'}
        assert all('last_active_at' in row for row in rows)


@pytest.mark.asyncio
async def test_the_lookup_reads_no_listing_page(tmp_path, monkeypatch):
    import gateway.session_listing as listing_module

    async with _stored(tmp_path, monkeypatch, _ROWS) as listing:
        def scanned(*args, **kwargs):
            raise AssertionError('an id lookup walked the storage listing')
        monkeypatch.setattr(listing_module, '_stored_candidates', scanned)
        reply = await listing(scope='stored', session_ids=['s002'])
        assert [row['id'] for row in reply['result']['sessions']] == ['s002'], reply


@pytest.mark.asyncio
@pytest.mark.parametrize('params', [
    {'session_ids': []},
    {'session_ids': 's001'},
    {'session_ids': ['']},
    {'session_ids': [1]},
    {'session_ids': [f's{n}' for n in range(101)]},
    {'session_ids': ['s001'], 'cursor': 'x'},
    {'session_ids': ['s001'], 'query': 'chat'},
    {'session_ids': ['s001'], 'workspace': '/w'},
    {'session_ids': ['s001'], 'title': 't'},
    {'session_ids': ['s001'], 'scope': 'live'},
])
async def test_session_ids_is_refused_when_malformed_or_mixed(tmp_path, monkeypatch, params):
    async with _stored(tmp_path, monkeypatch, _ROWS[:3]) as listing:
        reply = await listing(**({'scope': 'stored'} | params))
        assert 'error' in reply, reply


@pytest.mark.asyncio
async def test_a_hundred_ids_are_accepted(tmp_path, monkeypatch):
    async with _stored(tmp_path, monkeypatch, _ROWS[:3]) as listing:
        reply = await listing(scope='stored', session_ids=['s000'] + [f'x{n}' for n in range(99)])
        assert [row['id'] for row in reply['result']['sessions']] == ['s000'], reply
