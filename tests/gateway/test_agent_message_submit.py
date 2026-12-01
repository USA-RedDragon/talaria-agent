"""The hub's delivery of another agent's message (``injected_kind``) is admitted as the chat's next input."""
import pytest

from tests.gateway.test_surface_admission import _authority


@pytest.mark.asyncio
async def test_an_agent_message_is_admitted_to_an_idle_session(tmp_path, monkeypatch):
    from gateway.session_controls import AuthorityConnection
    from tests.fixtures.legacy_seed import list_session_admissions

    async def answer(event):
        return 'ok'
    authority = await _authority(tmp_path, monkeypatch, answer)
    connection = AuthorityConnection(authority, object(), {'user_id': 'owner'})
    try:
        await connection.dispatch({'id': 1, 'method': 'session.resume', 'params': {'session_id': 's'}})
        reply = await connection.dispatch({'id': 2, 'method': 'prompt.submit', 'params': {
            'session_id': 's', 'submission_id': 'am_1', 'text': 'hello', 'injected_kind': 'agent_message'}})
        assert reply.get('result', {}).get('status') in ('started', 'queued'), reply
        await authority.sessions['s'].task
        refused = await connection.dispatch({'id': 3, 'method': 'prompt.submit', 'params': {
            'session_id': 's', 'submission_id': 'am_2', 'text': 'x', 'injected_kind': 'unattributed'}})
        assert refused['error']['message'] == 'invalid_params', refused
    finally:
        await connection.close()
    rows = {row['request_id']: row for row in list_session_admissions(authority.persistence, session_id='s', pending_only=False)}
    assert rows['am_1']['payload']['display_v1'] == {'injected': 'agent_message'}
    assert 'am_2' not in rows


@pytest.mark.asyncio
async def test_an_agent_message_to_a_busy_session_queues_behind_the_turn(tmp_path, monkeypatch):
    import asyncio
    from gateway.session_controls import AuthorityConnection

    release = asyncio.Event()
    async def answer(event):
        await release.wait()
        return 'ok'
    authority = await _authority(tmp_path, monkeypatch, answer)
    connection = AuthorityConnection(authority, object(), {'user_id': 'owner'})
    try:
        await connection.dispatch({'id': 1, 'method': 'session.resume', 'params': {'session_id': 's'}})
        first = await connection.dispatch({'id': 2, 'method': 'prompt.submit', 'params': {
            'session_id': 's', 'submission_id': 'typed', 'text': 'work'}})
        assert first.get('result', {}).get('status') in ('started', 'queued'), first
        second = await connection.dispatch({'id': 3, 'method': 'prompt.submit', 'params': {
            'session_id': 's', 'submission_id': 'am_busy', 'text': 'hello', 'injected_kind': 'agent_message'}})
        assert second.get('result', {}).get('status') == 'queued', second
    finally:
        release.set()
        await connection.close()
