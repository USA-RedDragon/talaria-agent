"""The viewer receives the stored assistant text, never an unmasked draft."""
from types import SimpleNamespace

import pytest

from agent import redact_vault_values as vault
from agent.redact_phone_policy import redact_assistant_reply
from tests.tui_gateway.test_silence_marker_never_shown import _runner_callbacks, _session, _shown, _turn, srv


def _tui(monkeypatch, events, drive):
    monkeypatch.setattr(srv, '_emit', lambda kind, _sid, payload=None: events.append((kind, payload)))
    monkeypatch.setattr(srv, '_load_interim_assistant_messages', lambda: False)
    monkeypatch.setattr(srv, '_session_live_title', lambda *a: 'Scratch')
    monkeypatch.setattr(srv, '_start_usage_ticker', lambda *a: (SimpleNamespace(set=lambda: None),
                                                               SimpleNamespace(join=lambda: None)))

    def run(_message, **kwargs):
        drive(kwargs['stream_callback'])
        return {'final_response': 'done'}

    agent = SimpleNamespace(_session_title_hint='Scratch', run_conversation=run)
    st = srv._TurnRun(agent=agent, one_turn_restore=None, terminal_callback=None, receipt_committed=True)
    srv._invoke_agent('sid', {**_session(), 'agent': agent}, st, 'ping', 'ping', None, [], None, None)


@pytest.mark.parametrize('route', ['runner', 'tui'])
@pytest.mark.parametrize('enabled', [True, False])
def test_live_egress_matches_stored_row(monkeypatch, route, enabled):
    monkeypatch.setattr('agent.redact._REDACT_ENABLED', enabled)
    monkeypatch.setattr(vault, '_VAULT_REDACTION_VALUES', {})
    vault.register_vault_redaction_value('rare purple lantern')
    chunks = ['Here ', 'is ', 'the ', 'safe ', 'text ', 'of ', 'this ', 'reply. ',
              'rare ', 'purple ', 'lantern ', 'and ', 'sk-', 'a' * 24, 'b' * 12, ' more ',
              '-----BEGIN ', 'PRIVATE KEY-----\n', 'YWJj' * 20 + '\n', '-----END PRIVATE KEY-----\n', 'done.']
    stored = redact_assistant_reply(''.join(chunks))
    events, frames = [], []

    def drive(cb):
        for chunk in chunks:
            cb(chunk)
            frames.append(_shown(events))

    if route == 'runner':
        delta, _ = _runner_callbacks(events)
        drive(delta)
        delta(None)
    else:
        _tui(monkeypatch, events, drive)
    assert len(set(frames[:8])) >= 7
    assert all('rare' not in frame for frame in frames)
    if enabled:
        assert all('YWJj' not in frame and 'a' * 10 not in frame for frame in frames)
        assert 'REDACTED PRIVATE KEY' not in frames[18]
        assert 'REDACTED PRIVATE KEY' in frames[19]
    assert all(stored.startswith(frame) for frame in frames)
    assert _shown(events) == stored


def test_tui_completion_uses_stored_policy(monkeypatch):
    monkeypatch.setattr('agent.redact._REDACT_ENABLED', True)
    monkeypatch.setattr(srv, '_get_usage', lambda _agent: {})
    monkeypatch.setattr(srv, 'render_message', lambda _text, _cols: None)
    monkeypatch.setattr(srv, '_clear_inflight_turn', lambda _session: None)
    monkeypatch.setattr(srv, '_session_live_title', lambda _s, _k: 'Scratch')
    raw = 'Credential: sk-' + 'a' * 40
    payload, _, _ = srv._complete_turn_payload(_session(), _turn({'final_response': raw}), None, 80)
    assert payload['text'] == redact_assistant_reply(raw)


@pytest.mark.parametrize('rewrite', [True, False])
def test_authority_completion_uses_stored_policy(monkeypatch, rewrite):
    from gateway.session_settlement_recovery import completion_payload
    monkeypatch.setattr('agent.redact._REDACT_ENABLED', True)
    raw = 'Here is the result: sk-' + 'b' * 32
    result = {'local_viewer': True, 'response_transformed': rewrite, 'final_response': raw}
    payload = completion_payload({'admission_id': 'a', 'request_id': 'r'}, {'outcome': 'completed'},
                                 None if rewrite else raw, {'result': result})
    assert payload['content'] == payload['text'] == redact_assistant_reply(raw)
