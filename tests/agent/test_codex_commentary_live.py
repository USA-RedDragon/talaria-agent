"""Responses commentary must reach the same live display sink as answer deltas."""
from types import SimpleNamespace as NS

import pytest

from tests.agent.test_run_agent_codex_responses import _build_agent, _codex_request_kwargs


def _play(monkeypatch, chunks):
    agent = _build_agent(monkeypatch)
    monkeypatch.setattr('agent.redact._REDACT_ENABLED', True)
    display, interims, previews = [], [], []
    agent.stream_delta_callback = display.append
    agent.interim_assistant_callback = lambda text, *, already_streamed: interims.append((text, already_streamed))
    full = ''.join(chunks)
    item = NS(type='message', phase='commentary', id='note', status='completed',
              content=[NS(type='output_text', text=full)])

    def events(**kwargs):
        yield NS(type='response.output_item.added', item=NS(type='message', phase='commentary', id='note'))
        for chunk in chunks:
            yield NS(type='response.output_text.delta', item_id='note', delta=chunk)
            previews.append(''.join(display))
        yield NS(type='response.output_item.done', item=item)
        yield NS(type='response.completed', response=NS(status='completed'))

    agent.client = NS(responses=NS(create=events))
    agent._run_codex_stream(_codex_request_kwargs())
    expected = agent._visible_commentary(full)
    assert len(set(previews)) >= min(12, len(chunks) // 2), previews
    assert all(expected.startswith(p) for p in previews)
    assert ''.join(display) == expected
    assert interims == [(expected, True)]
    assert not agent._current_streamed_assistant_text
    return previews


def test_one_paragraph_reaches_live_display_before_item_done(monkeypatch):
    words = 'I am checking the live stream at each stage to see when a new reader begins to delay the first'.split()
    assert len(words) == 20
    frames = _play(monkeypatch, [word + ' ' for word in words])
    assert len(set(frames)) >= 16


@pytest.mark.parametrize('chunks,hidden', [
    (['sk-', 'AAAAAA', 'B' * 30, ' '], 'AAAAAA'),
    (['{"password": "', 'never shown ', 'secret value', '"} '], 'never shown'),
    (['-----BEGIN ', 'PRIVATE KEY-----\n', 'QUJD' * 20 + '\n', '-----END PRIVATE KEY-----\n'], 'QUJD'),
    (['<thi', 'nk>private ', 'words here', '</think> '], 'private'),
    (['violet ', 'lantern ', 'under ', 'moonlight '], 'violet'),
    (['violet', ' lantern', ' under', ' moonlight'], 'violet'),
    (['{"password": "', 'never shown ', 'secret', ' value"}'], 'never shown'),
    (['<thought>', 'private ', 'words here', '</thought> '], 'private'),
])
def test_sensitive_suffix_is_held_then_stream_resumes(monkeypatch, chunks, hidden):
    from agent import redact_vault_values as vault
    monkeypatch.setattr(vault, '_VAULT_REDACTION_VALUES', {})
    vault.register_vault_redaction_value('violet lantern under moonlight')
    frames = _play(monkeypatch, ['Checking ', 'this ', 'now. '] + chunks + ['Moving ', 'on ', 'again. '])
    assert all(hidden not in frame for frame in frames)
    assert 'Moving' in frames[-2]


def test_exact_source_suffix_released_as_soon_as_it_diverges(monkeypatch):
    from agent import redact_secret_sources as sources
    from hermes_constants import hermes_home_key

    monkeypatch.setattr(sources, '_VALUES_BY_HOME', {hermes_home_key(): ('violet lantern under moonlight',)})
    frames = _play(monkeypatch, ['Looking ', 'for ', 'violet ', 'lantern ', 'over ', 'there. ',
                                'violet ', 'lantern ', 'under ', 'moonlight ', 'Finished. '])
    assert frames[2] == frames[3] == 'Looking for'
    assert frames[4] == 'Looking for violet lantern over'
    assert all(frame.count('violet') == 1 for frame in frames[5:])


def test_held_commentary_never_reaches_live_callbacks(monkeypatch):
    from agent.commentary_stream import CommentaryStream

    agent = _build_agent(monkeypatch)
    display = []
    agent._hold_stream = True
    agent.stream_delta_callback = display.append
    agent.interim_assistant_callback = lambda text, **kwargs: display.append(text)
    stream = CommentaryStream(agent)
    stream.feed('not for display ')
    stream.finish('not for display')
    assert not display
