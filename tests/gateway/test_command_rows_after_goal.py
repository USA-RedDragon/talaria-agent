"""Commands typed after a goal reached ``Goal achieved`` are stored like any other.

The real owner daemon, the calls a hub makes: a goal is set over ``slash.exec`` and driven by the model
to the judge's ``done``; ``/goal clear``, ``/usage`` and ``/goal status`` then run over ``slash.exec``.
Each stored row is what a reload shows.
"""
import asyncio
import io
import json
import signal
import sqlite3
import threading
import time
from http.server import ThreadingHTTPServer
from pathlib import Path

import pytest

from tests.gateway.fixtures.local_recovery_probe import Model, child_env, daemon, rpc, websocket


class JudgingModel(Model):
    """The loopback model, and the goal judge's endpoint: it answers the judge's prompt with ``done``."""

    def do_POST(self):
        length = int(self.headers['Content-Length'])
        raw = self.rfile.read(length)
        if b'strict judge' in raw:
            self.server.judge_models.append(json.loads(raw)['model'])
            self.server.verdicts += 1
            verdict = 'continue' if self.server.verdicts == 1 else 'done'
            if verdict == 'done':
                self.server.judged.set()
            body = json.dumps({'id': 'j', 'choices': [{'index': 0, 'finish_reason': 'stop', 'message': {
                'role': 'assistant', 'content': json.dumps({'verdict': verdict, 'reason': 'both replies exist'})}}],
                'usage': {'prompt_tokens': 1, 'completion_tokens': 1, 'total_tokens': 2}}).encode()
            self.send_response(200)
            self.send_header('Content-Type', 'application/json')
            self.send_header('Content-Length', str(len(body)))
            self.end_headers()
            self.wfile.write(body)
            return
        self.rfile = io.BytesIO(raw)
        super().do_POST()


@pytest.mark.platforms('linux')
@pytest.mark.parametrize('how', ['slash.exec', 'command.dispatch'])
def test_commands_after_goal_achieved_are_stored(tmp_path, how):
    root = Path(__file__).resolve().parents[2]
    home, user, work = tmp_path / 'state', tmp_path / 'user', tmp_path / 'work'
    home.mkdir(mode=0o700)
    user.mkdir()
    work.mkdir()
    peer = ThreadingHTTPServer(('127.0.0.1', 0), JudgingModel)
    peer.requests, peer.judged, peer.verdicts = [], threading.Event(), 0
    peer.judge_models = []
    peer.blocked, peer.release = threading.Event(), threading.Event()
    thread = threading.Thread(target=peer.serve_forever, daemon=True)
    thread.start()
    url = f'http://127.0.0.1:{peer.server_port}/v1'
    (home / 'config.yaml').write_text(json.dumps({
        'gateway': {'multiplex_profiles': False},
        'model': {'provider': 'custom', 'default': 'gate-model', 'base_url': url},
        'auxiliary': {'title_generation': {'enabled': False},
                      'goal_judge': {'provider': 'custom', 'model': 'global-judge', 'base_url': url, 'api_key': 'loopback-only'}},
    }))
    (home / 'model-profiles.json').write_text(json.dumps({'profiles': [{
        'id': 'test-profile', 'name': 'Test profile', 'match': {'models': ['gate-model']},
        'settings': {'auxiliary': {'goal_judge': {
            'provider': 'custom', 'model': 'profile-judge', 'base_url': url, 'api_key': 'loopback-only',
        }}},
    }]}))
    env = child_env()
    env.update(HOME=str(user), USERPROFILE=str(user), HERMES_HOME=str(home), PYTHONPATH=str(root),
               OPENAI_API_KEY='loopback-only', OPENAI_BASE_URL=url, PYTHONUNBUFFERED='1')
    out = {}

    def stored(sid=None):
        conn = sqlite3.connect(home / 'state.db')
        try:
            return [c for (c,) in conn.execute("SELECT content FROM messages WHERE display_kind IN ('slash_command') ORDER BY id")]
        finally:
            conn.close()

    async def probe(desc):
        async with websocket(home, desc) as ws:
            created = await rpc(ws, 'session.create', request_id='rows', source='cli', toolsets=[], cwd=str(work))
            sid = created['result']['session_id']
            async def run(line):
                if how == 'slash.exec':
                    return await rpc(ws, how, session_id=sid, command=line)
                name, _, arg = line.partition(' ')
                return await rpc(ws, how, session_id=sid, name=name, arg=arg)
            assert (await run('goal ship the cache'))['result']['type'] == 'exec'  # the gateway starts the turn
            deadline = time.time() + 40
            while time.time() < deadline and not any(
                    'Goal achieved' in (r.get('text') or '')
                    for r in (await rpc(ws, 'session.transcript', session_id=sid, limit=80, order='oldest')).get('result', {}).get('rows', [])):
                await asyncio.sleep(0.5)
            out['achieved_before'] = [r.get('text') for r in (await rpc(ws, 'session.transcript', session_id=sid, limit=80, order='oldest'))['result']['rows']]
            out['raw'] = (await rpc(ws, 'session.transcript', session_id=sid, limit=80, order='oldest'))['result']['rows']
            for command in ('goal clear', 'usage', 'goal status'):
                out[command] = (await run(command)).get('result')
            out['after'] = [(r.get('text'), r.get('display_kind')) for r in (await rpc(ws, 'session.transcript', session_id=sid, limit=80, order='oldest'))['result']['rows']]

    try:
        with daemon(root, home, env, barrier=False) as (proc, desc):
            asyncio.run(probe(desc))
            proc.send_signal(signal.SIGINT)
            proc.wait(timeout=20)
    finally:
        peer.shutdown()
        peer.server_close()
        thread.join(timeout=5)

    assert peer.judged.is_set(), out
    assert peer.judge_models == ['profile-judge', 'profile-judge']
    assert any('Goal achieved' in (c or '') for c in out['achieved_before']), out['raw']
    rows = stored()
    assert rows == ['/goal ship the cache', '/goal clear', '/usage', '/goal status'], (rows, out)
    shown = [text for text, kind in out['after'] if kind == 'slash_command']
    assert shown == ['/goal ship the cache', '/goal clear', '/usage', '/goal status'], out['after']
