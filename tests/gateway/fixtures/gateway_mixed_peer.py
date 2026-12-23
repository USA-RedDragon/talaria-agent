"""An isolated gateway taking input while viewers poll and real nested delegations run.

The only provider is the local scripted HTTP peer. A real terminal call, tool results,
child transcripts and an additional user submission must all reach the database.
"""
import asyncio
from collections import Counter
from http.server import ThreadingHTTPServer
import json
import os
from pathlib import Path
import shlex
import sys
import threading
import time
import traceback

from tests.gateway.fixtures.subagent_live_peer import Peer, Viewer
from tests.waiting import async_wait_until


async def exercise(owner, viewer, schedule):
    completed = Counter()
    inputs, live, children = [], set(), set()
    parents = []
    for i in range(sum(method == 'session.resume' for _, method, _ in schedule)):
        created = await owner.rpc('session.create', request_id=f'mixed-{i}', source='gui',
                                  toolsets=['terminal', 'delegation'])
        parents.append(created['session_id'])

    async def submit(sid, text):
        before = time.monotonic()
        receipt = await owner.rpc('prompt.submit', session_id=sid, input_id=text, text=text)
        assert receipt['admission_id']
        inputs.append(time.monotonic() - before)

    def events(sid, kind):
        return [e for e in owner.subagent_frames() if e['session_id'] == sid and e['type'] == kind]

    async def work(sid):
        await submit(sid, f'delegate-{sid}')
        await async_wait_until(lambda: any(e['depth'] == 1 for e in events(sid, 'subagent.start')),
                               timeout=30, what='nested child start')
        roster, _ = await asyncio.gather(viewer.rpc('subagent.list', session_id=sid),
                                         submit(sid, f'follow-{sid}'))
        started = {e['subagent_id'] for e in events(sid, 'subagent.start')}
        seen = {r['subagent_id'] for r in roster['subagents']}
        assert seen and seen <= started
        live.update(seen)
        await async_wait_until(lambda: len(events(sid, 'subagent.complete')) >= 2,
                               timeout=40, what='both child completions')
        assert {e['subagent_id'] for e in events(sid, 'subagent.complete')} == started
        for event in events(sid, 'subagent.complete'):
            child = event['subagent_id']
            page = await viewer.rpc('session.transcript', session_id=sid, subagent_id=child)
            rows = page['rows']
            assert any(r.get('role') == 'tool' and r.get('name') == ('terminal' if event['depth'] else 'delegate_task')
                       for r in rows), (event, rows)
            assert rows[-1]['text'] == ('LEAF_FINAL' if event['depth'] else 'CHILD_FINAL')
            children.add(child)

    cursors = {}
    deltas = Counter()

    async def poll(method, index):
        sid = parents[index % len(parents)]
        params = {'session_id': sid}
        if method == 'session.list':
            params = {'scope': 'live', 'picker': True, 'limit': 200}
        elif method == 'session.transcript':
            params.update(order='oldest', limit=500)
            if sid in cursors:
                params['cursor'] = cursors[sid]
        result = await viewer.rpc(method, **params)
        if method == 'session.transcript':
            if not result['reset']:
                deltas[sid] += len(result['rows'])
            cursors[sid] = result['next_cursor']
        elif method == 'session.list':
            assert {row['session_id'] for row in result['sessions']} >= set(parents)
        elif method == 'session.info':
            assert 'model' in result, result.keys()
        elif method == 'subagent.list':
            assert 'subagents' in result
        elif method == 'session.resume':
            assert result['subscription_id']
            await work(sid)
        completed[method] += 1

    start, cpu = time.monotonic(), time.process_time()
    async with asyncio.TaskGroup() as group:
        for offset, method, index in schedule:
            remaining = start + offset - time.monotonic()
            if remaining > 0:
                await asyncio.sleep(remaining)
            group.create_task(poll(method, index))
    for sid in parents:
        page = await viewer.rpc('session.transcript', session_id=sid)
        text = [r.get('text') for r in page['rows']]
        assert f'delegate-{sid}' in text and f'follow-{sid}' in text and 'PARENT_DONE' in text, text
    used, wall = time.process_time() - cpu, time.monotonic() - start
    assert all(deltas[sid] > 0 for sid in parents), deltas
    return dict(completed=completed, parents=len(parents), inputs=len(inputs), max_submit=max(inputs),
                live=len(live), children=len(children), deltas=sum(deltas.values()), cpu=used, wall=wall)


async def probe(schedule):
    import websockets
    from gateway.run import GatewayRunner
    from gateway.run_api import start_gateway_api, stop_gateway_api
    from gateway.session_authority import initialize_session_authority
    from hermes_cli import web_server
    from hermes_cli.dashboard_auth.ws_tickets import mint_ticket

    runner = GatewayRunner()
    await initialize_session_authority(runner, profile_id='fixture', instance_id='mixed')
    api = await start_gateway_api(runner)
    web_server.app.state.auth_required = True
    origin = api.api_origin.replace('http:', 'ws:')

    def connect(actor):
        ticket = mint_ticket(user_id=actor, provider='fixture')
        return websockets.connect(f'{origin}/api/ws?ticket={ticket}', max_size=8 * 1024 * 1024)

    try:
        async with connect('owner') as sender, connect('viewer') as observer:
            return await exercise(Viewer(sender), Viewer(observer), schedule)
    finally:
        await stop_gateway_api(api)


def main():
    schedule = json.load(sys.stdin)
    home = Path(os.environ['HERMES_HOME'])
    server = ThreadingHTTPServer(('127.0.0.1', 0), Peer)
    server.command = 'echo LEAF_TOOL_DONE >> ' + shlex.quote(str(home / 'leaf-results'))
    threading.Thread(target=server.serve_forever, daemon=True).start()
    url = f'http://127.0.0.1:{server.server_port}/v1'
    os.environ.update(OPENAI_API_KEY='loopback-only', OPENAI_BASE_URL=url, TERMINAL_ENV='local')
    (home / 'config.yaml').write_text(
        f'model:\n  default: local-live\n  provider: custom\n  context_length: 256000\n  base_url: {url}\n'
        'streaming:\n  enabled: false\ndelegation:\n  max_spawn_depth: 2\n'
        'auxiliary:\n  title_generation:\n    enabled: false\n')
    try:
        result = asyncio.run(probe(schedule))
        # The viewer's tool row shows its arguments even when execution fails.
        # Count actual leaf writes, not the peer's scripted final response.
        writes = (home / 'leaf-results').read_text().splitlines()
        assert writes == ['LEAF_TOOL_DONE'] * result['parents'], writes
        result['terminal_writes'] = len(writes)
        (home / 'metrics.json').write_text(json.dumps(result))
    finally:
        server.shutdown()


if __name__ == '__main__':
    try:
        main()
    except BaseException:
        traceback.print_exc()
        os._exit(1)
    os._exit(0)
