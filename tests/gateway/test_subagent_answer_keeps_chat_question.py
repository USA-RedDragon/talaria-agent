"""A subagent's prompt answered with its own (older) generation keeps the chat's open question on the viewers,
and a question a local chat's viewers cannot be shown returns at once instead of waiting the clarify timeout."""
import asyncio
import os
from pathlib import Path
import subprocess
import sys
import threading
import time
from types import SimpleNamespace

import pytest

from gateway.config import Platform
from tools import clarify_gateway


def test_real_gateway_subagent_answer_keeps_the_chat_question(tmp_path):
    """Turn 1 spawns a subagent that asks; turn 2's agent asks too. Answering the subagent's card with the
    generation it carries took the turn's question off every viewer (``clarify.settled``, gone from
    ``session.resume``) while its clarify tool kept waiting: a running tool card with no form."""
    home, state = tmp_path / 'home', tmp_path / 'state'
    home.mkdir()
    state.mkdir()
    repo = Path(__file__).resolve().parents[2]
    env = {key: os.environ[key] for key in ('PATH', 'LANG', 'TZ') if key in os.environ}
    env.update(HOME=str(home), USERPROFILE=str(home), HERMES_HOME=str(state), PYTHONPATH=str(repo))
    result = subprocess.run(
        [sys.executable, str(Path(__file__).parent / 'fixtures' / 'subagent_answer_peer.py')],
        cwd=repo, env=env, stdin=subprocess.DEVNULL, capture_output=True, text=True, timeout=120, check=False)
    assert result.returncode == 0, result.stdout + result.stderr
    assert (state / 'subagent-answer-passed').read_text() == 'chat question kept and answered'


class _Events:
    def __init__(self):
        self.lock = threading.RLock()
        self.out = []

    def publish(self, session_id, payload, event_type):
        self.out.append((event_type, payload.get('prompt_id')))


@pytest.mark.parametrize('kind', ['clarify', 'approval'])
def test_answering_an_older_subagent_prompt_prunes_by_the_running_generation(kind, monkeypatch):
    from gateway.session_authority import SessionAuthority
    from gateway.session_pending_controls import PendingControls
    events = _Events()
    controls = PendingControls(events)
    main = clarify_gateway.register('main-q', 'route-k', 'Ship it?', ['ship', 'hold'])
    try:
        if kind == 'clarify':
            sub = clarify_gateway.register('sub-q', 'route-k', 'Which lane?', ['a', 'b'], subagent='lane')
            controls.register_clarify('s', 4, sub, background=True)
            answer = {'answer': 'a'}
        else:
            import tools.approval as approval
            monkeypatch.setattr(approval, 'resolve_gateway_approval', lambda *a, **k: True)
            import gateway.session_pending_controls as spc
            monkeypatch.setattr(spc, 'list_gateway_approvals', lambda route: [{'request_id': 'sub-q'}])
            monkeypatch.setattr(spc, 'resolve_gateway_approval', lambda *a, **k: True, raising=False)
            controls.register('s', 'route-k', 4, {'request_id': 'sub-q', 'command': 'rm x', 'subagent': 'lane'},
                              background=True)
            answer = {'choice': 'once'}
        controls.register_clarify('s', 5, main)
        actor = object()
        fake = SimpleNamespace(
            authorize=lambda *a: None,
            sessions={'s': SimpleNamespace(event_stream=events, subscribers={'v': actor}, controls=controls)},
            check_approval_generation=lambda *a: pytest.fail('a subagent prompt is not fenced to a turn'),
            _handle=lambda ref: SimpleNamespace(execution_generation=5, execution_state='running'))
        ref = SimpleNamespace(session_id='s')
        reply = asyncio.run(SessionAuthority.respond(fake, actor, ref, 4, 'sub-q', answer, kind=kind))
        assert reply['status'] == 'resolved'
        assert 'main-q' in controls.pending, events.out
        assert ('clarify.settled', 'main-q') not in events.out
    finally:
        clarify_gateway.clear_session('route-k')


class _Runner:
    """Just enough of a TurnRunner to drive one real ``_ask_clarify_question`` through the real delivery chain."""

    def __init__(self, adapter, owner, loop):
        from gateway.run_turn_runner import TurnRunner
        self._approval_owner = owner
        self._ctx = SimpleNamespace(_status_adapter=adapter, session_key='route-local', _status_chat_id='chat',
                                    _status_thread_metadata=None, _loop_for_step=loop,
                                    source=SimpleNamespace(platform=Platform.LOCAL, chat_id='chat'),
                                    stream_consumer_holder=[None])
        self._send_shared_clarify = TurnRunner._send_shared_clarify.__get__(self)
        self.ask = TurnRunner._ask_clarify_question.__get__(self)

    def _schedule(self, coro, _message):
        return asyncio.run_coroutine_threadsafe(coro, self._ctx._loop_for_step)

    def _close_native_stream_boundary(self, *args, **kwargs):
        return True

    def _stream_consumer(self):
        return None


@pytest.fixture
def loop():
    loop = asyncio.new_event_loop()
    thread = threading.Thread(target=loop.run_forever, daemon=True)
    thread.start()
    yield loop
    loop.call_soon_threadsafe(loop.stop)
    thread.join(timeout=5)


def _local_adapter():
    from gateway.session_local import LocalSessionAdapter
    return LocalSessionAdapter(SimpleNamespace(runner=None, sessions={}))


@pytest.mark.parametrize('case', ['registration_fails', 'no_owner'])
def test_a_local_question_no_viewer_can_see_returns_at_once(case, loop, monkeypatch):
    """A local chat's question reaches a person only as its viewers' card. When that card cannot be
    registered, the plain-text re-ask went to ``LocalSessionAdapter.send`` (which publishes nothing), was
    acknowledged, and the agent waited the whole clarify timeout for an answer nobody could give."""
    from gateway.run_turn_runner_clarify_delivery import UNDELIVERED_NOT_SHOWN
    from persistence.core.errors import AuthorityRefusal
    monkeypatch.setattr(clarify_gateway, 'get_clarify_timeout', lambda: 30)

    def refuse(*args, **kwargs):
        raise AuthorityRefusal('stale_generation')
    authority = SimpleNamespace(sessions={}, register_clarify=refuse)
    owner = None if case == 'no_owner' else (authority, 'chat', 7)
    runner = _Runner(_local_adapter(), owner, loop)
    started = time.monotonic()
    response, answered = runner.ask('Ship it?', ['ship', 'hold'], False)
    assert (response, answered) == (UNDELIVERED_NOT_SHOWN, False)
    assert time.monotonic() - started < 10, 'the agent waited for an answer nobody could give'
    assert 'could not be shown to the user' in response
    assert not clarify_gateway.has_pending('route-local')


def test_a_local_subagent_question_with_no_live_chat_returns_at_once(loop, monkeypatch):
    from gateway.run_turn_runner_clarify_delivery import UNDELIVERED_NOT_SHOWN
    monkeypatch.setattr(clarify_gateway, 'get_clarify_timeout', lambda: 30)
    authority = SimpleNamespace(sessions={}, register_background_clarify=lambda *a, **k: False)
    runner = _Runner(_local_adapter(), (authority, 'chat', 7), loop)
    started = time.monotonic()
    response, answered = runner.ask('Subagent "lane" asks: Which?', ['a', 'b'], False, rearm=False, subagent='lane')
    assert (response, answered) == (UNDELIVERED_NOT_SHOWN, False)
    assert time.monotonic() - started < 10


def test_the_local_adapter_has_no_invisible_text_fallback():
    from gateway.run_turn_runner_clarify_delivery import text_fallback_coro
    assert text_fallback_coro(_local_adapter(), chat_id='chat', question='q', choices=['a'], clarify_id='x',
                              session_key='k') is None
