"""Real owner, real delegation, real terminal tool: a subagent that waits on its own background job.

A loopback model drives the turns. The parent delegates a child; the child starts a quiet background job
(``terminal`` background=true, optionally on a stand-in non-local backend), hands it off with
``process_manage(handoff, resume_on_exit=true)`` and ends its turn, so it shows as ``waiting``. A viewer of the
parent session then reads ``process.list`` (the hub's Activity panel), stops the job with ``process.kill`` (the hub's
Stop button) and reads what the child was told. Every reply lands in ``receipt.json``.

``WAITING_JOB_REBUILT=1`` cuts the children's parent link first, as a rebuilt parent agent does.
``WAITING_JOB_BACKEND=device`` runs the job through ``spawn_via_env`` with a shell stand-in for the device
(the registry holds it with ``pid_scope`` "sandbox" and an ``env_ref``, as a Talaria device job).
"""
import asyncio
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
import json
import os
from pathlib import Path
import subprocess
import tempfile
import threading
import time
import traceback

from tests.waiting import async_wait_until

SUBAGENT = 'You are a focused subagent'
JOB = 'sleep 600'


class Peer(BaseHTTPRequestHandler):
    def log_message(self, *a):
        pass

    def do_GET(self):
        self.send_response(200)
        self.end_headers()
        self.wfile.write(b'{"data": []}')

    def do_POST(self):
        request = json.loads(self.rfile.read(int(self.headers['Content-Length'])))
        messages = request.get('messages', [])
        system = json.dumps(messages[:1])
        tools = [m for m in messages if m.get('role') == 'tool']
        if SUBAGENT in system:
            users = [m.get('content') for m in messages if m.get('role') == 'user']
            self.server.child_inputs[:] = [u for u in users if isinstance(u, str)]
            if not tools:
                reply = (None, ('terminal', {'command': JOB, 'background': True}))
            elif len(tools) == 1:
                job = json.loads(tools[0]['content'])['session_id']
                handoff = {'action': 'handoff', 'session_id': job, 'data': 'watch the job'}
                if not self.server.to_parent:
                    handoff['resume_on_exit'] = True
                names = {t.get('function', {}).get('name') for t in request.get('tools') or []}
                if 'process_manage' in names:
                    reply = (None, ('process_manage', handoff))
                else:  # a Hermes that keeps it behind tool_search
                    reply = (None, ('tool_call', {'calls': [{'name': 'process_manage', 'arguments': handoff}]}))
            else:
                reply = ('CHILD_WAITING', None)
        else:
            reply = ('PARENT_DONE', None) if tools else (None, ('delegate_task', {'tasks': [{'goal': 'JOB_GOAL'}]}))
        content, call = reply
        message = {'role': 'assistant', 'content': content}
        if call:
            message['tool_calls'] = [{'index': 0, 'id': f'call-{call[0]}-{time.monotonic_ns()}', 'type': 'function',
                                      'function': {'name': call[0], 'arguments': json.dumps(call[1])}}]
        finish = 'tool_calls' if call else 'stop'
        self.send_response(200)
        if not request.get('stream'):
            self.send_header('Content-Type', 'application/json')
            self.end_headers()
            self.wfile.write(json.dumps({'id': 'x', 'object': 'chat.completion', 'created': 1, 'model': 'm',
                'choices': [{'index': 0, 'message': message, 'finish_reason': finish}],
                'usage': {'prompt_tokens': 1, 'completion_tokens': 1, 'total_tokens': 2}}).encode())
            return
        self.send_header('Content-Type', 'text/event-stream')
        self.end_headers()
        for delta, fin in [(message, None), ({}, finish)]:
            frame = {'id': 'x', 'object': 'chat.completion.chunk', 'created': 1, 'model': 'm',
                     'choices': [{'index': 0, 'delta': delta, 'finish_reason': fin}]}
            self.wfile.write(('data: ' + json.dumps(frame) + '\n\n').encode())
        self.wfile.write(b'data: [DONE]\n\n')
        self.wfile.flush()


class ShellDevice:
    """A non-local backend stand-in: each command runs in a fresh bash, as on a device."""

    def __init__(self, tmp):
        self.tmp = str(tmp)
        self.host_cwd = None
        self.env = {}

    def get_temp_dir(self):
        return self.tmp

    def execute(self, command, cwd='', timeout=10, **_kwargs):
        with tempfile.TemporaryFile(mode='w+') as out:
            code = subprocess.run(['bash', '-c', command], check=False, cwd=cwd or self.tmp, stdout=out,
                                  stderr=subprocess.STDOUT, stdin=subprocess.DEVNULL, timeout=timeout,
                                  start_new_session=True).returncode
            out.seek(0)
            return {'output': out.read(), 'returncode': code}


class Viewer:
    def __init__(self, ws):
        self.ws, self.waiters, self.rid = ws, {}, 0
        self.task = asyncio.create_task(self.read())

    async def read(self):
        async for raw in self.ws:
            frame = json.loads(raw)
            if frame.get('id') in self.waiters:
                self.waiters.pop(frame['id']).set_result(frame)

    async def rpc(self, method, **params):
        self.rid += 1
        future = asyncio.get_running_loop().create_future()
        self.waiters[self.rid] = future
        await self.ws.send(json.dumps({'jsonrpc': '2.0', 'id': self.rid, 'method': method, 'params': params}))
        frame = await asyncio.wait_for(future, 20)
        return frame.get('result', frame.get('error'))


def registry_rows():
    from tools.process_registry import process_registry
    return [{'id': p.id, 'command': p.command, 'session_key': p.session_key, 'owner': p.owner_task_id,
             'task_id': p.task_id, 'pid_scope': p.pid_scope, 'has_env': p.env_ref is not None, 'exited': p.exited,
             'reason': p.completion_reason}
            for p in (*process_registry._running.values(), *process_registry._finished.values())]


async def probe(server, tmp):
    import websockets
    from gateway.run import GatewayRunner
    from gateway.run_api import start_gateway_api, stop_gateway_api
    from gateway.session_authority import initialize_session_authority
    from hermes_cli import web_server
    from hermes_cli.dashboard_auth.ws_tickets import mint_ticket

    runner = GatewayRunner()
    await initialize_session_authority(runner, profile_id='fixture', instance_id='waiting-job')
    api = await start_gateway_api(runner)
    web_server.app.state.auth_required = True
    origin = api.api_origin.replace('http:', 'ws:')
    receipt, viewers = {}, []
    try:
        for actor in ('owner', 'foreign_viewer'):
            ticket = mint_ticket(user_id=actor, provider='fixture')
            viewers.append(Viewer(await websockets.connect(f'{origin}/api/ws?ticket={ticket}', max_size=8 * 1024 * 1024)))
        owner, foreign = viewers
        sid = (await owner.rpc('session.create', request_id='job-parent', source='gui',
                               toolsets=['terminal', 'delegation']))['session_id']
        other = (await foreign.rpc('session.create', request_id='job-other', source='gui', toolsets=[]))['session_id']
        await owner.rpc('session.resume', session_id=sid)
        await foreign.rpc('session.resume', session_id=other)

        async def waiting():
            rows = (await owner.rpc('subagent.list', session_id=sid)).get('subagents') or []
            return rows if any(r.get('status') == 'waiting' for r in rows) else None

        async def until(check, what, timeout=40, soft=False):
            deadline = time.monotonic() + timeout
            while time.monotonic() < deadline:
                got = await check()
                if got:
                    return got
                await asyncio.sleep(0.2)
            if soft:
                return []
            raise AssertionError('timed out waiting for ' + what)

        await owner.rpc('prompt.submit', session_id=sid, input_id='delegate', text='delegate it')
        if server.to_parent:
            async def parent_done():
                return any(r['command'] == JOB and r['owner'] != r['task_id'] for r in registry_rows()) and \
                    not (await owner.rpc('subagent.list', session_id=sid)).get('subagents')
            await until(parent_done, 'the child to hand the job to the parent')
            receipt['subagents'] = []
        else:
            receipt['subagents'] = await until(waiting, 'the child to wait on its job')
        if os.environ.get('WAITING_JOB_REBUILT'):
            # A parent agent rebuilt after eviction, /model or a restart: its children's parent link is gone and the
            # roster finds them by their durable owner id only.
            from tools.delegate_tool_registry import _active_subagents
            for record in list(_active_subagents.values()):
                record['agent']._delegate_parent_ref = lambda: None
            receipt['subagents'] = await until(waiting, 'the roster to keep the child')
        receipt['registry'] = registry_rows()
        receipt['listed'] = (await owner.rpc('process.list', session_id=sid)).get('processes')
        receipt['foreign_listed'] = (await foreign.rpc('process.list', session_id=other)).get('processes')
        job = next((r for r in receipt['registry'] if r['command'] == JOB), None)
        receipt['kill'] = await owner.rpc('process.kill', session_id=sid, process_id=(job or {}).get('id', 'none'))
        receipt['foreign_kill'] = await foreign.rpc('process.kill', session_id=other,
                                                    process_id=(job or {}).get('id', 'none'))

        async def told():
            return [u for u in server.child_inputs if 'stopped' in u.lower() or 'killed' in u.lower()] or None

        receipt['child_told'] = [] if server.to_parent else await until(told, 'the child to be told of the stop', timeout=15, soft=True)
        receipt['registry_after'] = registry_rows()
    finally:
        for v in viewers:
            await v.ws.close()
        await stop_gateway_api(api)
    Path(os.environ['HERMES_HOME'], 'receipt.json').write_text(json.dumps(receipt))


def main():
    home = Path(os.environ['HERMES_HOME'])
    server = ThreadingHTTPServer(('127.0.0.1', 0), Peer)
    server.child_inputs = []
    server.to_parent = os.environ.get('WAITING_JOB_MODE') == 'parent'
    threading.Thread(target=server.serve_forever, daemon=True).start()
    url = f'http://127.0.0.1:{server.server_port}/v1'
    os.environ.update(OPENAI_API_KEY='loopback-only', OPENAI_BASE_URL=url, TERMINAL_ENV='local')
    (home / 'config.yaml').write_text(
        f'model:\n  default: local-live\n  provider: custom\n  base_url: {url}\n'
        'streaming:\n  enabled: false\ndelegation:\n  max_spawn_depth: 1\n'
        'auxiliary:\n  title_generation:\n    enabled: false\n')
    if os.environ.get('WAITING_JOB_BACKEND') == 'device':
        install_device(home / 'device')
    try:
        asyncio.run(probe(server, home))
    finally:
        server.shutdown()


def install_device(tmp):
    """Run background terminal jobs through ``spawn_via_env`` on a stand-in device."""
    tmp.mkdir()
    from tools import terminal_tool, terminal_tool_background
    device = ShellDevice(tmp)
    original = terminal_tool_background._spawn

    def spawn(process_registry, *, env, env_type, **kw):
        return original(process_registry, env=device, env_type='device', **kw)

    terminal_tool_background._spawn = spawn
    del terminal_tool


if __name__ == '__main__':
    status = 0
    try:
        main()
    except BaseException:
        traceback.print_exc()
        status = 1
    os._exit(status)
