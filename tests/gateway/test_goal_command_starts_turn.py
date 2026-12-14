"""``/goal <text>`` and ``/goal resume`` in a hub chat start their turn at once, written by Hermes.

The real owner daemon, the calls a hub makes. Before, ``slash.exec`` answered a ``send`` directive and the
turn only ran if the client submitted it (as the user's own typed text); a client that did not left the goal
idle until the next real message, although ``/goal resume`` said "Continuing now". Now the gateway admits the
goal turn itself through the session's FIFO (a running turn is never interrupted), authored by Hermes as a
``goal`` row, and ``slash.exec`` answers the notice only. Each test submits nothing but the slash commands.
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


class GoalModel(Model):
    """The loopback model and the goal judge. The judge answers ``peer.verdict``; the first goal turn blocks while
    ``peer.hold`` is set, until ``peer.release``."""

    def do_POST(self):
        raw = self.rfile.read(int(self.headers['Content-Length']))
        if b'strict judge' in raw:
            verdict = self.server.verdict
            if verdict == 'done':
                self.server.judged.set()
            body = json.dumps({'id': 'j', 'choices': [{'index': 0, 'finish_reason': 'stop', 'message': {
                'role': 'assistant', 'content': json.dumps({'verdict': verdict, 'reason': 'not yet'})}}],
                'usage': {'prompt_tokens': 1, 'completion_tokens': 1, 'total_tokens': 2}}).encode()
            self.send_response(200)
            self.send_header('Content-Type', 'application/json')
            self.send_header('Content-Length', str(len(body)))
            self.end_headers()
            self.wfile.write(body)
            return
        if self.server.hold and b'ship the cache' in raw and not self.server.blocked.is_set():
            self.server.blocked.set()
            self.server.release.wait(60)
        self.rfile = io.BytesIO(raw)
        super().do_POST()


def _run(tmp_path, scenario, source='gui'):
    root = Path(__file__).resolve().parents[2]
    home, user, work = tmp_path / 'state', tmp_path / 'user', tmp_path / 'work'
    home.mkdir(mode=0o700)
    user.mkdir()
    work.mkdir()
    peer = ThreadingHTTPServer(('127.0.0.1', 0), GoalModel)
    peer.requests, peer.judged, peer.verdict, peer.hold = [], threading.Event(), 'done', False
    peer.blocked, peer.release = threading.Event(), threading.Event()
    thread = threading.Thread(target=peer.serve_forever, daemon=True)
    thread.start()
    url = f'http://127.0.0.1:{peer.server_port}/v1'
    (home / 'config.yaml').write_text(json.dumps({
        'gateway': {'multiplex_profiles': False},
        'model': {'provider': 'custom', 'default': 'gate-model', 'base_url': url},
        'auxiliary': {'title_generation': {'enabled': False},
                      'goal_judge': {'provider': 'custom', 'model': 'gate-model', 'base_url': url, 'api_key': 'loopback-only'}},
    }))
    env = child_env()
    env.update(HOME=str(user), USERPROFILE=str(user), HERMES_HOME=str(home), PYTHONPATH=str(root),
               OPENAI_API_KEY='loopback-only', OPENAI_BASE_URL=url, PYTHONUNBUFFERED='1')
    out = {}

    def stored_user_rows():
        conn = sqlite3.connect(home / 'state.db')
        try:
            return [(json.loads(meta or '{}').get('authorship'), content) for meta, content in conn.execute(
                "SELECT display_metadata, content FROM messages WHERE role = 'user' AND display_kind IS NOT 'slash_command'"
                " AND display_kind IS NOT 'lifecycle_notice' ORDER BY id")]
        finally:
            conn.close()

    async def probe(desc):
        async with websocket(home, desc) as ws:
            created = await rpc(ws, 'session.create', request_id='rows', source=source, toolsets=[], cwd=str(work))
            await scenario(ws, created['result']['session_id'], peer, out)

    try:
        with daemon(root, home, env, barrier=False) as (proc, desc):
            asyncio.run(probe(desc))
            out['rows'] = stored_user_rows()
            proc.send_signal(signal.SIGINT)
            proc.wait(timeout=20)
    finally:
        peer.release.set()
        peer.shutdown()
        peer.server_close()
        thread.join(timeout=5)
    out['turns'] = _chat_requests(peer)
    return out


def _chat_requests(peer):
    return [r for r in peer.requests if 'strict judge' not in json.dumps(r)]


async def _until(check, what, limit=40):
    deadline = time.time() + limit
    while time.time() < deadline:
        if check():
            return
        await asyncio.sleep(0.2)
    raise AssertionError(what)


@pytest.mark.platforms('linux')
def test_goal_set_starts_one_hermes_turn_without_a_client_submit(tmp_path):
    async def scenario(ws, sid, peer, out):
        out['set'] = await rpc(ws, 'slash.exec', session_id=sid, command='goal ship the cache')
        await _until(peer.judged.is_set, 'the goal turn never started: nothing judged')
        await asyncio.sleep(1.5)  # a second turn, if one were wrongly started, would land here

    out = _run(tmp_path, scenario)
    assert out['set']['result']['type'] == 'exec', out['set']  # nothing for the client to submit
    assert len(out['turns']) == 1, out['turns']
    assert [author for author, _ in out['rows']] == [{'by': 'hermes', 'kind': 'goal'}], out['rows']


@pytest.mark.platforms('linux')
def test_goal_resume_starts_one_hermes_turn_after_the_running_turn_ends(tmp_path):
    async def scenario(ws, sid, peer, out):
        peer.hold, peer.verdict = True, 'continue'
        await rpc(ws, 'slash.exec', session_id=sid, command='goal ship the cache')
        await _until(peer.blocked.is_set, 'the kickoff turn never reached the model')
        out['pause'] = await rpc(ws, 'slash.exec', session_id=sid, command='goal pause')
        peer.verdict = 'done'
        peer.release.set()
        await _until(lambda: len(_chat_requests(peer)) == 1, 'the kickoff turn did not reach the model')
        await asyncio.sleep(3)  # the paused goal is not judged: nothing may follow
        out['before_resume'] = len(_chat_requests(peer))
        out['resume'] = await rpc(ws, 'slash.exec', session_id=sid, command='goal resume')
        await _until(peer.judged.is_set, 'resume started no turn: nothing judged')
        await asyncio.sleep(1.5)

    out = _run(tmp_path, scenario)
    assert out['before_resume'] == 1, out
    assert out['resume']['result']['type'] == 'exec', out['resume']
    assert len(out['turns']) == 2, out['turns']
    assert [author for author, _ in out['rows']] == [{'by': 'hermes', 'kind': 'goal'}] * 2, out['rows']


@pytest.mark.platforms('linux')
def test_goal_set_answers_at_once_while_a_turn_runs(tmp_path):
    """The command's reply never waits for its goal turn to be admitted: with a turn running, ``/goal <text>``
    answers its notice at once and its turn starts after the running one."""
    async def scenario(ws, sid, peer, out):
        peer.hold, peer.verdict = True, 'continue'
        await rpc(ws, 'slash.exec', session_id=sid, command='goal ship the cache')
        await _until(peer.blocked.is_set, 'the kickoff turn never reached the model')
        started = time.monotonic()
        out['replace'] = await asyncio.wait_for(
            rpc(ws, 'slash.exec', session_id=sid, command='goal ship the cache twice'), 10)
        out['waited'] = time.monotonic() - started
        peer.verdict = 'done'
        peer.release.set()
        await _until(lambda: len(_chat_requests(peer)) >= 2, 'the replacing goal never started its turn')

    out = _run(tmp_path, scenario)
    assert out['replace']['result']['type'] == 'exec', out['replace']
    assert out['waited'] < 5, out['waited']


@pytest.mark.platforms('linux')
def test_classic_cli_goal_after_a_finished_turn_answers_and_starts_its_turn(tmp_path):
    """The classic CLI view's order: a cli session, one finished turn, then ``/goal <text>``: the command answers
    "Goal set" at once and its goal turn reaches the model."""
    async def scenario(ws, sid, peer, out):
        await rpc(ws, 'prompt.submit', session_id=sid, submission_id='first', text='first question')
        await _until(lambda: len(_chat_requests(peer)) >= 1, 'the first turn never reached the model')
        await asyncio.sleep(2)
        started = time.monotonic()
        out['set'] = await asyncio.wait_for(rpc(ws, 'slash.exec', session_id=sid, command='goal ship the cache'), 15)
        out['waited'] = time.monotonic() - started
        await _until(lambda: len(_chat_requests(peer)) >= 2, 'the goal turn never reached the model')

    out = _run(tmp_path, scenario, source='cli')
    assert out['set']['result']['type'] == 'exec' and 'Goal set' in out['set']['result']['output'], out['set']
    assert out['waited'] < 5, out['waited']
