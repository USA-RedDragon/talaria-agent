"""A command a local viewer runs, and the verdicts the owner shows, are stored where they happened.

Viewers (the hub, Ink, Desktop) reach the owner through ``slash.exec`` / ``command.dispatch`` /
``session.mutate`` compress on the session authority, never through tui_gateway's own handlers, so the
display-only rows (agent/display_rows.py) must be written by these entries. A reload then shows the typed
line with its output, and ``/goal``'s notice stays in place.
"""
import asyncio
import json
import signal
import sqlite3
import threading
from http.server import ThreadingHTTPServer
from pathlib import Path
from types import SimpleNamespace

import pytest

from gateway.session_authority import SessionAuthority
from gateway.session_controls import AuthorityConnection
from gateway.session_local import create_local_session
from persistence.conversation.messages import TranscriptRead, TranscriptView
from tests.fixtures.storage_read import session_row
from tests.fixtures.storage_seed import seed_messages
from tests.gateway.fixtures.local_recovery_probe import Model, child_env, daemon, rpc, websocket
from tests.gateway.fixtures.storage_handles import storage_handle


def _shown(db, session_id):
    return [r for r in db.messages.read_transcript(session_id, TranscriptRead(view=TranscriptView.DISPLAY))]


@pytest.mark.asyncio
async def test_a_compress_report_is_stored_as_the_command_row(tmp_path, monkeypatch):
    from agent.context_compressor import ContextCompressor
    from gateway import run
    from gateway.config import GatewayConfig
    from gateway.session import SessionStore

    monkeypatch.setattr(run, '_load_gateway_config', dict)
    store = SessionStore(tmp_path / 'sessions', GatewayConfig())
    db = store.persistence
    epoch = db.runtime.begin_epoch(instance_id='owner')
    monkeypatch.setattr(ContextCompressor, '__init__', lambda self, *a, **k: None)
    monkeypatch.setattr(ContextCompressor, 'compress', lambda self, messages, **kw: messages)
    runner = SimpleNamespace(session_store=store, _session_db=db, adapters={}, _draining=False,
                             _evict_cached_agent=lambda route: None,
                             _resolve_session_agent_runtime=lambda **k: ('frozen', {}))
    authority = SessionAuthority(runner, profile_id=str(tmp_path), instance_id='owner',
                                 persistence=storage_handle(db.scope.profile_dir), epoch=epoch)
    owner = AuthorityConnection(authority, object(), {'user_id': 'human'})
    ref = create_local_session(authority, owner.actor, dict(request_id='rows', source='cli', cwd=str(tmp_path),
                                                              model='frozen', toolsets=[]))
    for i in range(4):
        seed_messages(db, ref.session_id, {'role': 'user', 'content': f'question {i}'})
        seed_messages(db, ref.session_id, {'role': 'assistant', 'content': f'answer {i}'})
    before = session_row(db, ref.session_id)
    reply = await owner.dispatch({'id': 1, 'method': 'session.mutate', 'params': {
        'session_id': ref.session_id, 'request_id': 'rows-1', 'expected_revision': before['runtime_revision'],
        'expected_generation': before['runtime_generation'], 'operation': 'compress',
        'payload': {'preview': True, 'focus': 'billing'}}})
    assert reply['result']['status'] == 'preview', reply
    rows = [r for r in _shown(db, ref.session_id) if r.display_kind == 'slash_command']
    assert [r.content for r in rows] == ['/compress billing'], rows
    assert rows[0].display_metadata['output'] == '\n'.join(reply['result']['lines'])
    assert rows[0].display_metadata['authorship'] == {'by': 'hermes', 'kind': 'slash_command'}
    # The model never reads it.
    assert all(r.content != '/compress billing' for r in db.messages.read_transcript(ref.session_id))


def test_compress_report_text_matches_what_the_hub_prints():
    from gateway.session_display_rows import compress_report
    assert compress_report({'lines': ['a', 'b']}) == 'a\nb'
    assert compress_report({'summary': {'headline': 'No changes', 'token_line': '~1 tokens', 'note': ''}}) == 'No changes\n~1 tokens'
    assert compress_report({'status': 'applied'}) == 'Compressed'
    assert compress_report(None) == ''


@pytest.mark.platforms('linux')  # the daemon is stopped with SIGINT, which raises on Windows
def test_goal_through_slash_exec_stores_the_typed_line_and_its_notice(tmp_path):
    """The real owner daemon, the call a hub makes: ``/goal`` and ``/goal clear`` over ``slash.exec``."""
    root = Path(__file__).resolve().parents[2]
    home, user, work = tmp_path / 'state', tmp_path / 'user', tmp_path / 'work'
    home.mkdir(mode=0o700)
    user.mkdir()
    work.mkdir()
    peer = ThreadingHTTPServer(('127.0.0.1', 0), Model)
    peer.requests = []
    peer.blocked, peer.release = threading.Event(), threading.Event()
    thread = threading.Thread(target=peer.serve_forever, daemon=True)
    thread.start()
    url = f'http://127.0.0.1:{peer.server_port}/v1'
    (home / 'config.yaml').write_text(json.dumps({
        'gateway': {'multiplex_profiles': False},
        'model': {'provider': 'custom', 'default': 'gate-model', 'base_url': url},
        'auxiliary': {'title_generation': {'enabled': False}},
    }))
    env = child_env()
    env.update(HOME=str(user), USERPROFILE=str(user), HERMES_HOME=str(home), PYTHONPATH=str(root),
               OPENAI_API_KEY='loopback-only', OPENAI_BASE_URL=url, PYTHONUNBUFFERED='1')
    out = {}

    async def probe(desc):
        async with websocket(home, desc) as ws:
            created = await rpc(ws, 'session.create', request_id='rows', source='cli', toolsets=[], cwd=str(work))
            out['sid'] = sid = created['result']['session_id']
            for command in ('goal ship the cache', 'goal clear'):
                reply = await rpc(ws, 'slash.exec', session_id=sid, command=command)
                out[command] = reply.get('result') or reply.get('error')
            # The reads the hub makes on a reload.
            out['transcript'] = (await rpc(ws, 'session.transcript', session_id=sid, limit=50, order='oldest')).get('result')

    try:
        with daemon(root, home, env, barrier=False) as (proc, desc):
            asyncio.run(probe(desc))
            proc.send_signal(signal.SIGINT)
            proc.wait(timeout=20)
    finally:
        peer.shutdown()
        peer.server_close()
        thread.join(timeout=5)

    sent = out['goal ship the cache']
    assert sent['type'] == 'exec' and 'Goal set' in sent['output'] and 'message' not in sent, out  # the gateway starts the turn
    assert out['goal clear'].get('recorded') is None, out
    conn = sqlite3.connect(home / 'state.db')
    rows = conn.execute("SELECT content, display_metadata FROM messages WHERE display_kind = 'slash_command' ORDER BY id").fetchall()
    conn.close()
    assert [content for content, _ in rows] == ['/goal ship the cache', '/goal clear'], rows
    shown = [(r.get('role'), r.get('content') or r.get('text'), r.get('display_kind')) for r in out['transcript']['rows']]
    assert ('user', '/goal ship the cache', 'slash_command') in shown, shown
    assert ('user', '/goal clear', 'slash_command') in shown, shown
    first, second = (json.loads(meta) for _, meta in rows)
    assert 'Goal set' in first['output'] and first['authorship'] == {'by': 'hermes', 'kind': 'slash_command'}, first
    assert second['output'] == out['goal clear']['output'], (second, out)


@pytest.mark.asyncio
async def test_a_goal_verdict_on_a_local_session_is_stored_where_it_was_shown(monkeypatch):
    """``Goal achieved`` reaches viewers as a live status.update only; it is stored too."""
    from gateway import session_display_rows
    from gateway import session_authorities
    from gateway.config import Platform
    from gateway.run_goals import GatewayGoalsMixin

    published, stored = [], []
    live = SimpleNamespace(event_stream=SimpleNamespace(publish=lambda sid, payload, event_type: published.append((sid, payload, event_type))))
    authority = SimpleNamespace(sessions={'chat-1': live})
    monkeypatch.setattr(session_authorities, 'active_authority', lambda runner: authority)

    async def record(auth, sid, text):
        stored.append((auth, sid, text))
        return True
    monkeypatch.setattr(session_display_rows, 'record_notice', record)
    source = SimpleNamespace(platform=Platform.LOCAL, chat_id='chat-1')
    await GatewayGoalsMixin._send_goal_status_notice(object(), source, '✓ Goal achieved: both replies exist')
    assert published == [('chat-1', {'kind': 'goal', 'text': '✓ Goal achieved: both replies exist'}, 'status.update')]
    assert stored == [(authority, 'chat-1', '✓ Goal achieved: both replies exist')]


@pytest.mark.asyncio
async def test_a_display_row_that_cannot_be_stored_is_an_error_naming_the_cause(monkeypatch, caplog):
    """The command still answers; the failed write is logged at error level with its session and cause."""
    import logging
    from gateway import session_display_rows
    from gateway import session_viewer_close

    def boom(authority, session_id):
        raise RuntimeError('stale epoch')
    monkeypatch.setattr(session_viewer_close, '_physical_target', boom)
    with caplog.at_level(logging.WARNING):
        stored = await session_display_rows.record_command(SimpleNamespace(), 'sess-1', '/usage', 'out')
    assert stored is False
    errors = [r for r in caplog.records if r.levelno >= logging.ERROR]
    assert errors and 'sess-1' in errors[0].getMessage() and 'stale epoch' in errors[0].getMessage(), caplog.records
