"""Provider replay is private, even on reads of pre-redaction rows."""
import json
from types import SimpleNamespace

import pytest

from agent import redact_vault_values as vault
from agent.anthropic_message_convert import convert_messages_to_anthropic
from agent.chat_completion_helpers import build_assistant_message
from agent.redact_phone_policy import redact_assistant_reply
from agent.stream_delivery import StreamDeliveryMixin
from agent.turn_response_intake import _relay_thinking
from tests.agent.test_reasoning_persistence_redaction import _Agent, _Msg
from tests.fixtures.storage_read import conversation
from tests.fixtures.storage_seed import seed_messages, seed_session
from tests.gateway.test_canonical_resume_display_projection import _native

EXACT = 'rare purple lantern'
SHAPE = 'sk-' + 'a' * 40
TEXT = f'Thinking about {EXACT} and {SHAPE} now.'
SIGNED = {'type': 'thinking', 'thinking': TEXT, 'signature': 'signed-by-provider'}
NATIVE = {'type': 'claude-subscription-directsdk-experimental.native_assistant', 'version': 1,
          'messages': [{'role': 'assistant', 'content': [SIGNED, {'type': 'text', 'text': TEXT}]}],
          'projection': {'content': TEXT}}


@pytest.fixture(autouse=True)
def secrets(monkeypatch):
    monkeypatch.setattr('agent.redact._REDACT_ENABLED', True)
    monkeypatch.setattr(vault, '_VAULT_REDACTION_VALUES', {})
    vault.register_vault_redaction_value(EXACT)


@pytest.mark.asyncio
async def test_legacy_reads_and_replay(tmp_path, monkeypatch):
    from hermes_cli.session_export import to_legacy_export_dict
    from hermes_cli.web_routers.sessions import _project_for_display
    db, connection = await _native(tmp_path, monkeypatch)
    vault.register_vault_redaction_value(EXACT)  # _native switches to the session's profile
    sid = 'old-tui'
    seed_session(db, sid, 'tui', model='fake-model')
    seed_messages(db, sid, {'role': 'user', 'content': 'question'})
    seed_messages(db, sid, {'role': 'assistant', 'content': 'done', 'reasoning': TEXT, 'reasoning_content': TEXT,
                             'reasoning_details': [SIGNED, NATIVE],
                             'codex_reasoning_items': [{'encrypted_content': 'sealed', 'summary': [{'text': TEXT}]}],
                             'codex_message_items': [{'role': 'assistant', 'type': 'message',
                                                      'content': [{'text': TEXT[:19]}, {'text': TEXT[19:]}]}]})
    db.sessions.end(sid, 'tui_shutdown')
    views = {}
    for method, params in [('session.resume', {'display_projection': True}), ('session.history', {}),
                           ('session.transcript', {}), ('session.export', {})]:
        reply = await connection.dispatch({'id': 1, 'method': method, 'params': {'session_id': sid, **params}})
        assert 'result' in reply, reply
        views[method] = reply['result']
    views['export'] = to_legacy_export_dict(db.maintenance.export_session(sid))
    views['desktop'] = _project_for_display([row.as_wire_row() for row in db.messages.read_transcript(sid)])
    assert not [key for key, view in views.items() if any(v in json.dumps(view) for v in (EXACT, SHAPE, 'signed-by-provider', 'sealed'))]
    assert views['session.resume']['messages'][-1]['reasoning'] == redact_assistant_reply(TEXT)
    history = conversation(db, sid)
    replay = history[-1]
    _, wire = convert_messages_to_anthropic(history, model='claude-sonnet-5-5')
    assert wire[-1]['content'][0] == SIGNED
    assert replay['reasoning_details'][1] == NATIVE
    assert replay['codex_reasoning_items'][0]['encrypted_content'] == 'sealed'


async def _check_pool_snapshot(tmp_path, monkeypatch):
    db, connection = await _native(tmp_path, monkeypatch)
    sid = 'legacy-pool'
    # Positive control at the actual persisted offsets. No registered values are
    # needed at read time: a restart may have lost the old in-memory registry.
    vault.clear_vault_redaction_values()
    stored = conversation(db, sid)[-1]
    detail = stored['reasoning_details'][0]
    assert detail['messages'][0]['content'][1]['text'] == detail['projection']['content'] == TEXT
    assert EXACT not in stored['content'] and SHAPE not in stored['content']
    for method, params in [('session.resume', {'display_projection': True}),
                           ('session.resume', {'tail_rows': 1}), ('session.history', {}),
                           ('session.transcript', {}), ('session.export', {'format': 'json'})]:
        reply = await connection.dispatch({'id': 1, 'method': method, 'params': {'session_id': sid, **params}})
        assert 'result' in reply, reply
        result = reply['result']
        if method == 'session.export':
            result = json.loads(result['content'])
        assert stored['content'] in json.dumps(result, ensure_ascii=False), method
        assert not any(value in json.dumps(result) for value in (EXACT, SHAPE, 'signed-by-provider')), method
    assert conversation(db, sid)[-1]['reasoning_details'] == [NATIVE]


@pytest.mark.asyncio
async def test_t104_pool_row_after_restart(tmp_path, monkeypatch):
    from agent import chat_completion_helpers as helpers
    from persistence_assembly import open_persistence, profile_scope

    # Freeze the t104 writer's treatment of this opaque carrier: mask the two
    # plain mirrors and pass the entire native record through, unchanged.
    def t104_mask(row):
        for key in ('reasoning', 'reasoning_content'):
            row[key] = redact_assistant_reply(row[key])

    with monkeypatch.context() as writer:
        writer.setenv('HERMES_HOME', str(tmp_path))
        vault.register_vault_redaction_value(EXACT)
        writer.setattr(helpers, 'redact_reasoning_fields', t104_mask)
        row = build_assistant_message(_Agent(), _Msg(content=TEXT, reasoning=TEXT, reasoning_details=[NATIVE]), 'stop')
        with open_persistence(profile_scope(home=tmp_path)) as db:
            seed_session(db, 'legacy-pool', 'tui', model='claude-sonnet-5-5')
            seed_messages(db, 'legacy-pool', {'role': 'user', 'content': 'question'}, row)
            db.sessions.end('legacy-pool', 'tui_shutdown')
    await _check_pool_snapshot(tmp_path, monkeypatch)


def test_rewritten_projection_not_persisted():
    msg = build_assistant_message(_Agent(), _Msg(content=TEXT, reasoning=TEXT, reasoning_details=[NATIVE]), 'stop')
    assert msg['content'] == redact_assistant_reply(TEXT)
    assert EXACT not in json.dumps(msg)
    matching = {**NATIVE, 'projection': {'content': 'done'},
                'messages': [{'role': 'assistant', 'content': [SIGNED, {'type': 'text', 'text': 'done'}]}]}
    msg = build_assistant_message(_Agent(), _Msg(reasoning=TEXT, reasoning_details=[matching]), 'stop')
    assert msg['reasoning_details'] == [matching]


@pytest.mark.parametrize('enabled', [True, False])
def test_reasoning_stream(monkeypatch, enabled):
    monkeypatch.setattr('agent.redact._REDACT_ENABLED', enabled)
    from tests.tui_gateway.test_show_reasoning_display_gate import _capture, _session, server
    events = _capture(monkeypatch)
    _session(monkeypatch, 'stream', show_reasoning=True, effort='high')
    sinks = server._agent_cbs('stream')
    agent = StreamDeliveryMixin()
    agent.reasoning_callback = sinks['reasoning_callback']

    def joined():
        return ''.join(payload['text'] for kind, _, payload in events if kind == 'reasoning.delta')

    agent._stream_reasoning_hooks_enabled = False
    expected = redact_assistant_reply(TEXT)
    for char in TEXT:
        agent._fire_reasoning_delta(char)
        assert expected.startswith(joined())
    assert joined()
    agent._emit_stream_end(final_text='done', finished=True, error=None)
    assert joined() == expected
    sinks['thinking_callback'](TEXT)
    assert events[-1][0] == 'thinking.delta'
    assert events[-1][2]['text'] == expected


def test_progress_and_nonstream():
    frames = []
    agent = _Agent()
    agent.reasoning_callback = frames.append
    agent.tool_progress_callback = lambda *args: frames.append(args[2])
    message = SimpleNamespace(reasoning=TEXT, content='done')
    build_assistant_message(agent, message, 'stop')
    _relay_thinking(agent, 'done', message)
    assert frames == [redact_assistant_reply(TEXT)] * 2


def test_completion_and_save_fallback():
    from gateway.session_settlement_recovery import completion_payload
    from hermes_cli.session_export import render_session_for_save
    result = {'local_viewer': True, 'last_reasoning': TEXT}
    payload = completion_payload({'admission_id': 'a', 'request_id': 'r'}, {'outcome': 'completed'},
                                 'done', {'result': result})
    assert payload['reasoning'] == redact_assistant_reply(TEXT)
    snapshot = {'messages': [{'role': 'assistant', 'content': 'done', 'reasoning_details': [NATIVE]}]}
    assert EXACT not in render_session_for_save(snapshot, 'json')


def test_one_phone_policy_lookup_per_read_or_stream(tmp_path, monkeypatch):
    from unittest.mock import patch
    from agent import redact_phone_policy as policy
    from agent.reasoning_projection import public_history
    from gateway.stream_consumer_redact import ReasoningStream

    monkeypatch.setenv('HERMES_HOME', str(tmp_path))
    path = tmp_path / 'config.yaml'
    phone = '+' + '12345678912'
    rows = [{'role': 'assistant', 'reasoning': phone, 'reasoning_content': phone}] * 100
    with patch.object(policy, 'chat_keeps_phone_numbers', wraps=policy.chat_keeps_phone_numbers) as resolve:
        assert public_history([{'role': 'user', 'content': 'x'}])
        assert resolve.call_count == 0
        assert phone not in json.dumps(public_history(rows))
        assert resolve.call_count == 1
        path.write_text('security: {redact_phone_numbers: false}\n')
        assert public_history(rows) == rows
        assert resolve.call_count == 2
        stream = ReasoningStream()
        assert ''.join(stream.feed(c) for c in phone) + stream.finish() == phone
        assert resolve.call_count == 3


@pytest.mark.asyncio
async def test_many_row_rpc_resolves_policy_once(tmp_path, monkeypatch):
    from unittest.mock import patch
    from agent import redact_phone_policy as policy
    db, connection = await _native(tmp_path, monkeypatch)
    sid = 'policy-reads'
    seed_session(db, sid, 'tui', model='fake-model')
    for i in range(20):
        seed_messages(db, sid, {'role': 'user', 'content': 'question'},
                      {'role': 'assistant', 'content': f'answer-{i}', 'reasoning': TEXT})
    db.sessions.end(sid, 'tui_shutdown')
    for method, options in [('session.resume', {}), ('session.resume', {'display_projection': True}),
                            ('session.history', {}), ('session.export', {'format': 'json'})]:
        with patch.object(policy, 'chat_keeps_phone_numbers', wraps=policy.chat_keeps_phone_numbers) as resolve:
            reply = await connection.dispatch({'id': 1, 'method': method, 'params': {'session_id': sid, **options}})
            assert 'answer-19' in json.dumps(reply['result'])
            assert resolve.call_count == 1, (method, options, resolve.call_count)
