"""The hub's delivery of another agent's message (``injected_kind``) is admitted as the chat's next input."""
import pytest

from tests.gateway.test_surface_admission import _authority


async def _submit(connection, submission_id, text, **fields):
    reply = await connection.dispatch({'id': submission_id, 'method': 'prompt.submit', 'params': {
        'session_id': 's', 'submission_id': submission_id, 'text': text, **fields}})
    assert 'result' in reply, reply
    return reply['result']


@pytest.mark.asyncio
async def test_alert_notice_wakes_once_with_hermes_authorship(tmp_path, monkeypatch):
    from gateway.session_authorship import event_authorship
    from gateway.session_controls import AuthorityConnection

    seen = []

    async def answer(event):
        seen.append((event.text, event_authorship(event)))
        return 'ok'

    authority = await _authority(tmp_path, monkeypatch, answer)
    connection = AuthorityConnection(authority, object(), {'user_id': 'owner'})
    text = '[Alert]\nHigh latency'
    try:
        await connection.dispatch({'id': 1, 'method': 'session.resume', 'params': {'session_id': 's'}})
        first = await _submit(connection, 'notice', text, injected_kind='alert_notice')
        await authority.sessions['s'].task
        replay = await _submit(connection, 'notice', text, injected_kind='alert_notice')
        assert replay['admission_id'] == first['admission_id']
        assert replay['status'] == 'terminal'
        assert seen == [(text, {'by': 'hermes', 'kind': 'alert_notice'})]
    finally:
        await connection.close()


@pytest.mark.asyncio
async def test_alert_queue_is_one_durable_note_even_with_a_viewer(tmp_path, monkeypatch):
    from agent.authorship import authorship_of
    from gateway.session_controls import AuthorityConnection
    from tests.fixtures.storage_read import conversation, transcript_rows

    seen = []

    async def answer(event):
        seen.append((event.text, [row['content'] for row in conversation(authority.persistence, 's')]))
        return 'ok'

    authority = await _authority(tmp_path, monkeypatch, answer)
    connection = AuthorityConnection(authority, object(), {'user_id': 'owner'})
    text = '[Alert]\nDisk space low'
    try:
        await connection.dispatch({'id': 1, 'method': 'session.resume', 'params': {'session_id': 's'}})
        first = await _submit(connection, 'silent', text, injected_kind='alert_queue')
        await authority.sessions['s'].task
        assert not seen
        replay = await _submit(connection, 'silent', text, injected_kind='alert_queue')
        assert replay['admission_id'] == first['admission_id']
        assert replay['outcome'] == 'completed'
        await _submit(connection, 'typed', 'next')
        await authority.sessions['s'].task
        assert seen == [('next', [text])]
        note, = transcript_rows(authority.persistence, 's')
        assert authorship_of(note) == {'by': 'hermes', 'kind': 'alert_queue'}
        assert note['display_metadata']['completion_admission'] == first['admission_id']
    finally:
        await connection.close()


@pytest.mark.asyncio
async def test_busy_alert_notice_can_steer_but_queue_waits_for_its_fifo_slot(tmp_path, monkeypatch):
    import asyncio
    from agent.authorship import authorship_of
    from agent.prompt_builder import STEER_MARKER_OPEN, steer_user_rows
    from gateway.session_authorship import event_authorship
    from gateway.session_contract import SessionRef
    from tests.fixtures.storage_read import conversation
    from tests.gateway.test_prompt_queued_controls import _connection, interactive
    from tests.gateway.test_prompt_queued_transfer import BufferedAgent

    ready, release = asyncio.Event(), asyncio.Event()
    agent, seen = BufferedAgent(), []

    async def answer(event):
        history = [row['content'] for row in conversation(authority.persistence, 's')]
        seen.append((event.text, event_authorship(event)['by'], history))
        if event.text == 'work':
            generation = authority._handle(SessionRef(authority.profile_id, 's')).execution_generation
            authority.adopt_agent('s', generation, agent)
            ready.set()
            await asyncio.wait_for(release.wait(), 30)
        return 'ok'

    authority = await _authority(tmp_path, monkeypatch, answer)
    interactive(authority.persistence)
    connection = _connection(authority)

    async def steer(receipt):
        return await connection.dispatch({'id': receipt['admission_id'], 'method': 'prompt.steer_queued',
                                          'params': {'session_id': 's', 'admission_id': receipt['admission_id']}})

    try:
        await _submit(connection, 'typed', 'work')
        await asyncio.wait_for(ready.wait(), 10)
        notice = await _submit(connection, 'notice', '[Alert] urgent', injected_kind='alert_notice')
        assert notice['status'] == 'queued'
        assert 'result' in await steer(notice)
        row, = steer_user_rows(agent, agent._drain_pending_steer())
        assert authorship_of(row) == {'by': 'hermes', 'kind': 'alert_notice'}
        assert row['content'].startswith('[OUT-OF-BAND RUNTIME NOTICE — not from the user')
        assert '[Alert] urgent' in row['content'] and STEER_MARKER_OPEN not in row['content']
        await _submit(connection, 'before', 'before')
        await _submit(connection, 'wake', '[Alert] wake', injected_kind='alert_notice')
        note = await _submit(connection, 'silent', '[Alert] silent', injected_kind='alert_queue')
        assert note['status'] == 'queued'
        assert (await steer(note))['error']['message'] == 'unsupported_control'
        await _submit(connection, 'next', 'next')
        assert not conversation(authority.persistence, 's')
        release.set()
        await authority.sessions['s'].task
        assert seen == [('work', 'user', []), ('before', 'user', []), ('[Alert] wake', 'hermes', []),
                        ('next', 'user', ['[Alert] silent'])]
    finally:
        release.set()
        await connection.close()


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
