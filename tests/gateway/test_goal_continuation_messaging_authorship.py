"""A goal continuation on a messaging route (Telegram, Discord) is stored as Hermes' ``goal`` row, never the user's.

Real GatewayRunner, adapter and session authority over SQLite; the turn body is a stand-in. The continuation
the post-turn judge queues (``_enqueue_goal_continuation``) used to go on the adapter FIFO as a plain event, which
the authority admitted as the human's own message.
"""
import pytest

from tests.waiting import async_wait_until

pytestmark = pytest.mark.usefixtures("authority_cwd_in_tmp")


@pytest.mark.asyncio
async def test_messaging_goal_continuation_is_admitted_as_a_hermes_goal_turn(monkeypatch):
    from gateway.platforms.event import MessageEvent
    from gateway.session_authority import initialize_session_authority
    from gateway.session_authorship import event_authorship
    from gateway.session_results import execution_result
    from tests.gateway.test_messaging_slash_command_fifo import _owner

    runner, adapter, _sent = _owner(monkeypatch)
    await initialize_session_authority(runner, profile_id='default', instance_id='owner')
    runner._wire_adapter_handlers(adapter)
    source = adapter.build_source(chat_id='42', chat_type='dm', user_id='42')
    key, ran = runner.session_store._generate_session_key(source), []

    async def turn(event, source, quick_key, run_generation):
        ran.append(event)
        if (captured := execution_result.get()) is not None:
            captured['result'] = {'final_response': 'ok', 'messages': []}
        return 'ok'

    async def no_judge(**_):
        return None
    monkeypatch.setattr(runner, '_handle_message_with_agent', turn)
    monkeypatch.setattr(runner, '_post_turn_goal_continuation', no_judge)

    def idle():
        return not adapter._active_sessions and not runner._is_session_running(key)
    await adapter.handle_message(MessageEvent(text='hello', source=source, message_id='H'))
    await async_wait_until(lambda: ran and idle(), what='a session for the goal')

    assert await runner._enqueue_goal_continuation(source, '[Continuing toward your standing goal]\nGoal: ship it') is True
    await async_wait_until(lambda: len(ran) >= 2 and idle(), what='the continuation turn')

    assert 'standing goal' in ran[-1].text
    assert event_authorship(ran[0]) == {'by': 'user', 'typed_text': 'hello'}
    assert event_authorship(ran[-1]) == {'by': 'hermes', 'kind': 'goal'}, event_authorship(ran[-1])
