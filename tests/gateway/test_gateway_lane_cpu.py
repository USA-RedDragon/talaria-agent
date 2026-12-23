"""CPU and wakeup budget for eighteen concurrent gateway waits and a quiet gateway."""
import asyncio
from concurrent.futures import Future, ThreadPoolExecutor
import threading
import time

import pytest

from agent.chat_completion_helpers import _StreamingCall
from agent.interrupt_control import InterruptControlMixin
from agent.tool_executor import _poll_sequential_future
from tests.gateway.test_session_list_deep_limit import _native
from tools import created_paths


class Lane(InterruptControlMixin):
    base_url = 'https://provider.invalid'
    provider = 'openai'
    _interrupt_requested = False
    _execution_thread_id = None
    quiet_mode = True

    def __init__(self):
        self._active_children = []
        self._active_children_lock = threading.Lock()
        self.checks = 0

    def _touch_activity(self, *args):
        pass

    def _emit_wait_notice(self, text):
        pass

    def __getattribute__(self, name):
        if name == '_interrupt_requested':
            self.checks += 1
        return super().__getattribute__(name)


def _monitor(agent, release):
    monitor = object.__new__(_StreamingCall)
    monitor.agent = agent
    monitor._stream_stale_timeout = 120
    monitor.api_kwargs = {}
    monitor._call_done = threading.Event()
    monitor.last_chunk_time = {'t': time.time()}
    monitor.result = {'response': None, 'error': None}
    monitor._call = release.wait
    monitor._abort_for_interrupt = lambda elapsed: release.set()
    return monitor


def _unrelated_worker():
    # A different RPC consumes CPU while all the admission slots are parked.
    # The old process-wide charge delayed the next admission by ~0.85s.
    until = time.thread_time() + .14
    while time.thread_time() < until:
        sum(range(1000))


@pytest.mark.asyncio
async def test_resume_backlog_never_charges_other_workers_while_parked():
    from gateway.session_resume_budget import resume_slot

    full, release = asyncio.Event(), asyncio.Event()
    admitted, completed = [], []

    async def viewer(n):
        async with resume_slot() as priority:
            assert not priority
            admitted.append(n)
            if len(admitted) == 3:
                full.set()
            await release.wait()
            completed.append(n)

    async with asyncio.TaskGroup() as group:
        for n in range(40):
            group.create_task(viewer(n))
        await asyncio.wait_for(full.wait(), 2)
        await asyncio.to_thread(_unrelated_worker)
        assert len(admitted) == 3 and not completed
        start = time.monotonic()
        release.set()
    assert time.monotonic() - start < .4
    assert sorted(completed) == list(range(40))


@pytest.mark.asyncio
async def test_viewer_backlog_does_not_keep_old_input_debt():
    from gateway.session_resume_budget import resume_slot

    started, release = asyncio.Event(), asyncio.Event()
    completed = []

    async def deliver(n):
        async with resume_slot(for_input=True) as priority:
            assert priority
            started.set()
            await release.wait()
            completed.append(n)

    async with resume_slot(), resume_slot(), resume_slot():
        async with asyncio.timeout(3), asyncio.TaskGroup() as group:
            for n in range(8):
                group.create_task(deliver(n))
            await started.wait()
            await asyncio.to_thread(_unrelated_worker)
            start = time.monotonic()
            release.set()
        assert time.monotonic() - start < .4
        assert sorted(completed) == list(range(8))


@pytest.mark.asyncio
async def test_restart_leaves_workers_for_other_rpcs(tmp_path, monkeypatch):
    from gateway import session_local_adoption

    store, client = await _native(tmp_path, monkeypatch, 5)
    entered = asyncio.Event()
    release = asyncio.Event()
    active = peak = 0
    original = session_local_adoption.adopt_before_restore

    async def held(*args):
        nonlocal active, peak
        active += 1
        peak = max(active, peak)
        if active >= 3:
            entered.set()
        try:
            await release.wait()
            return await original(*args)
        finally:
            active -= 1

    monkeypatch.setattr(session_local_adoption, 'adopt_before_restore', held)
    tasks = [asyncio.create_task(client.dispatch({'id': n, 'method': 'session.resume',
             'params': {'session_id': f'chat{n:04d}'}})) for n in range(5)]
    try:
        await asyncio.wait_for(entered.wait(), 3)
        reply = await asyncio.wait_for(client.dispatch({'id': 6, 'method': 'session.list',
                                       'params': {'scope': 'stored', 'picker': True}}), 3)
        assert len(reply['result']['sessions']) == 5
        assert peak == 3
    finally:
        release.set()
        for task in tasks:
            task.cancel()
        await asyncio.gather(*tasks, return_exceptions=True)
        await client.close()
        store.close_all_db_handles()


@pytest.mark.asyncio
@pytest.mark.parametrize('injected', [False, True])
async def test_delivery_starts_turn_ahead_of_forty_viewers(tmp_path, monkeypatch, injected):
    from gateway import session_local_adoption

    store, client = await _native(tmp_path, monkeypatch, 41)
    entered, release, started = asyncio.Event(), asyncio.Event(), asyncio.Event()
    original = session_local_adoption.adopt_before_restore
    target = 'chat0040'
    viewers = []

    async def hold_viewers(authority, sid):
        if sid != target:
            viewers.append(sid)
            if len(viewers) == 3:
                entered.set()
            await release.wait()
        return await original(authority, sid)

    async def execute(authority, ref, row):
        if ref.session_id == target and row['payload']['text'] == 'deliver':
            started.set()
        return 'ok'

    async def deliver():
        resume = await client.dispatch({'id': 41, 'method': 'session.resume',
                                       'params': {'session_id': target, 'for_input': True}})
        assert 'result' in resume, resume
        params = {'session_id': target, 'submission_id': 'delivery', 'text': 'deliver'}
        if injected:
            params['injected_kind'] = 'agent_message'
        submit = await client.dispatch({'id': 42, 'method': 'prompt.submit', 'params': params})
        assert 'result' in submit, submit
        if not injected:
            await started.wait()

    monkeypatch.setattr(session_local_adoption, 'adopt_before_restore', hold_viewers)
    monkeypatch.setattr('gateway.session_finite.execute_finite_admission', execute)
    tasks = [asyncio.create_task(client.dispatch({'id': n, 'method': 'session.resume',
             'params': {'session_id': f'chat{n:04d}'}})) for n in range(40)]
    try:
        await asyncio.wait_for(entered.wait(), 3)
        start = time.monotonic()
        await asyncio.wait_for(deliver(), 2)
        print(f'input delivered in {time.monotonic() - start:.3f}s with {len(tasks)} outstanding viewers')
        await asyncio.wait_for(started.wait(), 3)
        print(f'turn started in {time.monotonic() - start:.3f}s')
        assert len(viewers) == 3
    finally:
        release.set()
        for task in tasks:
            task.cancel()
        await asyncio.gather(*tasks, return_exceptions=True)
        if target in client.authority.sessions and (task := client.authority.sessions[target].task):
            await asyncio.wait_for(task, 3)
        await client.close()
        store.close_all_db_handles()


@pytest.mark.asyncio
async def test_restart_resume_burst_stays_under_cpu_budget(tmp_path, monkeypatch):
    from gateway.session_local_migration import resolve_local_target
    from tests.fixtures.storage_holder import raw_holder

    store, client = await _native(tmp_path, monkeypatch, 1500)
    ids = [f'chat{i:04d}' for i in range(40)]
    try:
        for sid in ids:
            resolve_local_target(client.authority, client.actor, sid)
        await client.close()
        store.close_all_db_handles()
        store, client = await _native(tmp_path, monkeypatch, 0)
        holder = raw_holder(store.persistence)
        probes = []
        generation = holder.read_generation

        def counted():
            probes.append(1)
            return generation()

        monkeypatch.setattr(holder, 'read_generation', counted)

        async def resume(sid):
            reply = await client.dispatch({'id': sid, 'method': 'session.resume', 'params': {'session_id': sid}})
            assert reply['result']['session_id'] == sid
            assert reply['result']['message_count'] == 2
            return time.monotonic() - start

        start, cpu = time.monotonic(), time.process_time()
        elapsed = await asyncio.wait_for(asyncio.gather(*(resume(sid) for sid in ids)), timeout=45)
        wall, used = time.monotonic() - start, time.process_time() - cpu
        completed = len(elapsed)
        assert completed == len(ids)
        p95 = sorted(elapsed)[(95 * completed - 1) // 100]
        print(f'restart wall={wall:.3f}s cpu={used:.3f}s busy={used / wall * 1000:.1f}m '
              f'completed={completed} throughput={completed / wall:.2f}/s '
              f'cpu/reopen={used / completed:.6f}s mean wall={sum(elapsed) / completed:.3f}s '
              f'p95={p95:.3f}s max={max(elapsed):.3f}s '
              f'generation checks={len(probes)}')
        # A CPU-bound burst can lower CPU/wall by getting slower. Bound both
        # costs here; the mixed replay charges cold startup and the same 40
        # reopens against 200m over every rolling minute and the full run.
        assert used / completed <= .075, 'restart exceeded 75 ms CPU per reopen'
        assert p95 < 5 and wall < 6, 'restart backlog drained too slowly'
        assert len(probes) <= 10 * len(ids)
    finally:
        await client.close()
        store.close_all_db_handles()


@pytest.mark.asyncio
async def test_gateway_quiet_and_eighteen_waiting_lanes(tmp_path, monkeypatch):
    store, client = await _native(tmp_path, monkeypatch, 19)
    lanes = [Lane() for _ in range(18)]
    release = threading.Event()
    futures = [Future() for _ in range(9)]
    pool = ThreadPoolExecutor(max_workers=18)
    tasks = []
    workers = []

    session = {'session_id': 'chat0000'}

    def leftovers():
        entries = created_paths.load(session['session_id'])['entries']
        assert len(created_paths.uncovered_entries(entries)) == 2000

    async def listing():
        result = await client.dispatch({'id': 1, 'method': 'session.list',
                                        'params': {'scope': 'stored', 'limit': 200, 'picker': True}})
        assert len(result['result']['sessions']) == 18
        for method, field in (('subagent.list', 'subagents'), ('process.list', 'processes')):
            reply = await client.dispatch({'id': 2, 'method': method, 'params': session.copy()})
            assert field in reply.get('result', {}), reply
        await asyncio.to_thread(leftovers)

    try:
        resumed = await client.dispatch({'id': 0, 'method': 'session.resume', 'params': session.copy()})
        assert resumed['result']['session_id'] == session['session_id']
        created_paths._save(session['session_id'], {'entries': [
            {'path': f'{tmp_path}/work/build/output/{i}', 'source': 'file_tool', 'by': session['session_id'],
             'exists': True, 'size': i} for i in range(2000)]})
        await listing()
        start, cpu = time.monotonic(), time.process_time()
        await asyncio.sleep(2)
        idle = (time.process_time() - cpu) / (time.monotonic() - start)
        assert idle < .025, idle
        loop = asyncio.get_running_loop()
        for agent in lanes[:9]:
            monitor = _monitor(agent, release)
            worker = threading.Thread(target=monitor._run_call, daemon=True)
            workers.append(worker)
            worker.start()
            tasks.append(loop.run_in_executor(pool, monitor._poll_until_done))
        for agent, future in zip(lanes[9:], futures):
            tasks.append(loop.run_in_executor(pool, _poll_sequential_future, agent, future, 'test', None,
                                              time.monotonic(), None))
        await asyncio.sleep(.5)
        for agent in lanes:
            agent.checks = 0
        start, cpu = time.monotonic(), time.process_time()
        for tick in range(1, 4):
            await listing()
            await asyncio.sleep(max(0, start + 2 * tick - time.monotonic()))
        busy = (time.process_time() - cpu) / (time.monotonic() - start)
        print(f'gateway idle={idle * 1000:.2f}m active={busy * 1000:.2f}m checks={sum(a.checks for a in lanes)}')
        assert busy <= .2, busy
        assert not any(task.done() for task in tasks)
        assert sum(agent.checks for agent in lanes) <= 18, [agent.checks for agent in lanes]
        for agent in lanes:
            agent.interrupt()
        results = await asyncio.wait_for(asyncio.gather(*tasks), 2)
        assert results[9:] == [('interrupted', None)] * 9
    finally:
        release.set()
        for future in futures:
            future.set_result('done')
        await asyncio.gather(*tasks, return_exceptions=True)
        pool.shutdown(wait=True)
        for worker in workers:
            worker.join(2)
        await client.close()
        store.close_all_db_handles()


_HUB_SECONDS = 314
_HUB_MIX = {'session.info': 170, 'session.transcript': 163, 'session.list': 51,
            'subagent.list': 10, 'session.resume': 6}
_HUB_OPEN = tuple(f'chat{i:04d}' for i in range(10))
_HUB_STORED = {f'chat{i:04d}' for i in range(10, 1500)}


def _hub_schedule():
    return sorted((_HUB_SECONDS * (call + 0.5) / count, method, call)
                  for method, count in _HUB_MIX.items() for call in range(count))


def _hub_request(method, call, cursors):
    if method == 'session.list':
        deep = call in (12, 25, 38)
        return {'scope': 'stored' if deep or call % 2 else 'live',
                'limit': 20000 if deep else 200, 'picker': True}
    sid = _HUB_OPEN[call % len(_HUB_OPEN)]
    params = {'session_id': sid}
    if method == 'session.transcript':
        params.update(limit=500, order='oldest', cursor=cursors[sid])
    return params


def _validate_hub_result(method, params, result):
    if method == 'session.list':
        assert result['scope'] == params['scope']
        ids = {row['session_id'] for row in result['sessions']}
        expected = set(_HUB_OPEN) if params['scope'] == 'live' else _HUB_STORED
        assert len(result['sessions']) == len(ids) == min(params['limit'], len(expected))
        assert ids <= expected
    elif method == 'session.info':
        assert result['title'] == params['session_id']
        assert result['lazy'] is True
    elif method == 'session.transcript':
        assert result['session_id'] == params['session_id']
        assert result['rows'] == [] and result['reset'] is False
        assert result['next_cursor'] == params['cursor']
    elif method == 'subagent.list':
        assert result['subagents'] == []
    elif method == 'session.resume':
        assert result['session_id'] == params['session_id']
        assert result['message_count'] == len(result['messages']) == 500
        assert result['subscription_id']
    else:
        pytest.fail(f'unexpected method: {method}')


def _mixed_gateway(directory, seconds):
    """Repeat the schedule over authenticated WebSockets on a separate real owner.

    The process isolates gateway singletons and the scripted loopback provider. Its CPU
    includes startup, cold reopens, the model peer and viewer. Never credit extra
    time for setup, delayed requests or a compressed replay.
    """
    import json
    from pathlib import Path
    import subprocess
    import sys
    from tests.gateway.fixtures.local_recovery_probe import child_env, seed_offline_models_dev

    root = Path(__file__).resolve().parents[2]
    home, user = directory / 'state', directory / 'user'
    home.mkdir()
    user.mkdir()
    seed_offline_models_dev(home)
    env = child_env()
    env.update(HOME=str(user), USERPROFILE=str(user), HERMES_HOME=str(home),
               PYTHONPATH=str(root), PYTHONUNBUFFERED='1')
    schedule = [(offset * seconds / _HUB_SECONDS, method, n) for offset, method, n in _hub_schedule()]
    result = subprocess.run([sys.executable, str(root / 'tests/gateway/fixtures/gateway_mixed_peer.py')],
                            cwd=directory, env=env, capture_output=True, text=True, timeout=seconds + 120,
                            input=json.dumps(schedule), check=False)
    assert result.returncode == 0, result.stdout + result.stderr
    metrics = json.loads((home / 'metrics.json').read_text())
    busy = (metrics['startup_cpu'] + metrics['cpu']) / min(metrics['wall'], seconds)
    throughput = sum(metrics['completed'].values()) / metrics['wall']
    print(f'mixed gateway={busy * 1000:.2f}m scheduled throughput={throughput:.3f}/s {metrics}', flush=True)
    assert metrics['reopened'] == 40, metrics
    assert metrics['restart_p95'] < 5 and metrics['restart_wall'] < 6, metrics
    assert metrics['peak_minute'] <= .200, metrics
    assert metrics['restart_cpu'] / metrics['reopened'] <= .075, metrics
    assert metrics['completed'] == _HUB_MIX
    assert metrics['parents'] == _HUB_MIX['session.resume']
    assert metrics['inputs'] == metrics['children'] == 2 * metrics['parents']
    assert metrics['live'] >= metrics['parents'] and metrics['deltas'] >= metrics['inputs']
    assert metrics['max_submit'] < 2, metrics
    return busy


@pytest.mark.asyncio
async def test_gateway_hub_polling_cpu_budget(tmp_path, tmp_path_factory, monkeypatch):
    import json
    import os
    from collections import Counter
    from persistence.conversation.messages import NewMessage
    from session_rules.authorship import stamp_missing, typed
    from tui_gateway.ws import WSTransport

    real_cadence = os.environ.get('HERMES_TEST_HUB_REAL_CADENCE', '1') == '1'
    lane_count = int(os.environ.get('HERMES_TEST_HUB_WAIT_LANES', '18'))
    assert lane_count in (3, 18)
    replay_seconds = _HUB_SECONDS if real_cadence else _HUB_SECONDS / 20
    store, client = await _native(tmp_path, monkeypatch, 1500)
    loop = asyncio.get_running_loop()
    frames = []

    class Wire:
        async def send_text(self, payload):
            frames.append(payload)

    transport = WSTransport(Wire(), loop)
    lanes = [Lane() for _ in range(lane_count)]
    release = threading.Event()
    streams = lane_count // 2
    futures = [Future() for _ in lanes[streams:]]
    pool = ThreadPoolExecutor(max_workers=lane_count, thread_name_prefix='hubwait')
    workers = []
    tasks = []

    async def dispatch(request_id, method, params):
        reply = await client.dispatch({'jsonrpc': '2.0', 'id': request_id, 'method': method, 'params': params})
        assert reply['id'] == request_id and 'result' in reply and 'error' not in reply, (method, params, reply)
        return reply

    async def quiet_cpu(seconds):
        start, cpu = time.monotonic(), time.process_time()
        await asyncio.sleep(seconds)
        return (time.process_time() - cpu) / (time.monotonic() - start)

    def message(sid, row):
        record = {'role': 'assistant' if row % 2 else 'user',
                  'content': f'{sid} synthetic row {row}: ' + 'A synthetic conversation about routine work. ' * 6}
        return NewMessage.from_live(record if row % 2 else stamp_missing(record, typed()))

    async def replay(phase, background_rate, cursors):
        frames.clear()
        sent = []
        start, cpu = time.monotonic(), time.process_time()
        async with asyncio.timeout(replay_seconds + 120):
            for request_id, (offset, method, call) in enumerate(_hub_schedule(), 1):
                remaining = start + offset * replay_seconds / _HUB_SECONDS - time.monotonic()
                if remaining > 0:
                    await asyncio.sleep(remaining)
                params = _hub_request(method, call, cursors)
                reply = await dispatch(request_id, method, params)
                assert await transport.write_async(reply)
                sent.append((request_id, method, params))
        used = time.process_time() - cpu
        wall = time.monotonic() - start
        # Never let a compressed replay divide by time it didn't run, or a late
        # finish dilute the original budget. Keep the old projection as a floor.
        projected = (used + background_rate * max(0, _HUB_SECONDS - wall)) / _HUB_SECONDS
        busy = max(used / wall, projected)
        assert Counter(method for _, method, _ in sent) == _HUB_MIX
        assert sum(params.get('limit') == 20000 for _, _, params in sent) == 3
        for (request_id, method, params), payload in zip(sent, frames, strict=True):
            reply = json.loads(payload)
            assert reply['jsonrpc'] == '2.0' and reply['id'] == request_id and 'error' not in reply
            _validate_hub_result(method, params, reply['result'])
        print(f'hub polling {phase}={busy * 1000:.2f}m cpu={used:.3f}s wall={wall:.3f}s '
              f'projected={projected * 1000:.2f}m real_cadence={real_cadence} frames={len(frames)} '
              f'throughput={len(frames) / wall:.3f}/s', flush=True)
        return busy

    try:
        cursors = {}
        db = store.persistence
        for sid in _HUB_OPEN:
            db.sessions.set_title(sid, sid)
            db.messages.append_batch(sid, [message(sid, row) for row in range(2, 500)])
            params = {'session_id': sid}
            resumed = await dispatch(f'open-{sid}', 'session.resume', params)
            _validate_hub_result('session.resume', params, resumed['result'])
            page = await dispatch(f'cursor-{sid}', 'session.transcript', {**params, 'limit': 500, 'order': 'oldest'})
            assert page['result']['reset'] is True and len(page['result']['rows']) == 500
            assert page['result']['rows'][-1]['text'].startswith(f'{sid} synthetic row 499: ')
            cursors[sid] = page['result']['next_cursor']
            assert cursors[sid]

        quiet = await quiet_cpu(3)
        print(f'hub gateway quiet without polling={quiet * 1000:.2f}m', flush=True)
        idle = await replay('idle', quiet, cursors)
        for agent in lanes[:streams]:
            monitor = _monitor(agent, release)
            monitor._stream_stale_timeout = _HUB_SECONDS + 180
            worker = threading.Thread(target=monitor._run_call, daemon=True)
            workers.append(worker)
            worker.start()
            tasks.append(loop.run_in_executor(pool, monitor._poll_until_done))
        for agent, future in zip(lanes[streams:], futures):
            tasks.append(loop.run_in_executor(pool, _poll_sequential_future, agent, future, 'test', None,
                                              time.monotonic(), None))
        wait_rate = await quiet_cpu(4)
        assert not any(task.done() for task in tasks)
        print(f'hub gateway waiting without polling={wait_rate * 1000:.2f}m lanes={lane_count}', flush=True)
        # Keep the unchanged quiet-roster baseline; also measure an independent owner
        # serving new rows, real child work and input at the same arrival times.
        mixed_dir = tmp_path_factory.mktemp('mixed')
        busy, mixed = await asyncio.gather(replay('parked', wait_rate, cursors),
                                           asyncio.to_thread(_mixed_gateway, mixed_dir, replay_seconds))
        for task in tasks:
            assert not task.done(), task.exception()
        assert busy <= .200, f'gateway active hub polling CPU {busy * 1000:.2f}m exceeds 200m'
        assert mixed <= .200, f'gateway mixed hub CPU {mixed * 1000:.2f}m exceeds 200m'
        assert idle <= .010, f'gateway idle hub polling CPU {idle * 1000:.2f}m exceeds 10m'
    finally:
        release.set()
        for future in futures:
            future.set_result('done')
        await asyncio.gather(*tasks, return_exceptions=True)
        pool.shutdown(wait=True)
        for worker in workers:
            worker.join(2)
        transport.close()
        await client.close()
        store.close_all_db_handles()


@pytest.mark.parametrize("request_first", [False, True])
def test_carry_wakes_parked_stream_in_either_order(request_first):
    from agent import turn_boundary_handoff as boundary

    agent = Lane()
    release = threading.Event()
    monitor = _monitor(agent, release)
    registered = threading.Event()

    wait_for_stream = monitor._wait_for_stream

    def park(wake):
        wait = wake.wait

        def waiting(timeout):
            registered.set()
            return wait(min(timeout, 2))

        wake.wait = waiting
        wait_for_stream(wake)

    monitor._wait_for_stream = park
    with ThreadPoolExecutor(1) as pool:
        task = pool.submit(monitor._poll_until_done)
        assert registered.wait(2)
        if request_first:
            boundary.request(agent, tool_round=False)
        boundary.mark_restarting_child(agent)
        if not request_first:
            boundary.request(agent, tool_round=False)
        assert release.wait(1)
        task.result(3)
    assert not agent._interrupt_waiters


@pytest.mark.asyncio
async def test_eighteen_midturn_lanes(tmp_path, monkeypatch):
    from collections import Counter
    from types import SimpleNamespace
    from agent.activity_tracking import ActivityTrackingMixin
    from tools import disk_footprint
    from tools.delegate_tool_child_run import _ChildRun, _Heartbeat

    class ActiveLane(ActivityTrackingMixin, Lane):
        _inherited_conversation_id = 'active'

    monkeypatch.setenv('HERMES_HOME', str(tmp_path))
    lanes = [ActiveLane() for _ in range(18)]
    for i, lane in enumerate(lanes):
        lane._subagent_id = f'child-{i}'
        lane.session_id = f'session-{i}'
    base = str(tmp_path / 'work')
    created_paths._save('active', {'home': str(tmp_path), 'tree': {a._subagent_id: 'active' for a in lanes},
                        'entries': [{'path': base if not i else f'{base}/src/file-{i}', 'dir': not i,
                                     'source': 'file_tool', 'by': 'child-0', 'exists': True, 'size': 1,
                                     'time': 1.0, 'checked': 1.0, 'exact': True, 'tool': 'write_file'}
                                    for i in range(12000)]})
    for lane in lanes:
        disk_footprint.step_note(lane, kick=False)
    assert created_paths.device_home(lanes[0]) == str(tmp_path)
    assert len(created_paths.load('active')['entries'][0]['covered']) == 11999
    loop = asyncio.get_running_loop()
    release = threading.Event()
    stream_release = threading.Event()
    monitors = [_monitor(a, stream_release) for a in lanes[:6]]
    beats = [_Heartbeat(a, None, i) for i, a in enumerate(lanes[12:])]
    waits = Counter()
    wait = threading.Event.wait
    ready = set()
    parked = asyncio.Event()

    def track(event, timeout=None):
        thread = threading.current_thread().name
        if thread.startswith('midturn_'):
            waits[thread] += 1
            if thread not in ready:
                ready.add(thread)
                if len(ready) == len(lanes):
                    loop.call_soon_threadsafe(parked.set)
        return wait(event, timeout)

    monkeypatch.setattr(threading.Event, 'wait', track)
    with ThreadPoolExecutor(18, thread_name_prefix='midturn') as pool, ThreadPoolExecutor(12) as workers:
        try:
            for monitor in monitors:
                workers.submit(monitor._run_call)
            tasks = [loop.run_in_executor(pool, m._poll_until_done) for m in monitors]
            for lane in lanes[6:12]:
                tasks.append(loop.run_in_executor(pool, _poll_sequential_future, lane, workers.submit(release.wait),
                                                  'terminal', None, time.monotonic(), None))
            for i, beat in enumerate(beats):
                beat.start()
                tasks.append(loop.run_in_executor(pool, _ChildRun.wait_liveness_aware,
                                                  SimpleNamespace(child=beat.child), beat.settled, 60 if i % 2 else None))
            await asyncio.wait_for(parked.wait(), 5)
            start, cpu = time.monotonic(), time.process_time()
            for tick in range(1, 4):
                for _ in range(100):
                    for monitor in monitors:
                        monitor.last_chunk_time['t'] = time.time()
                        monitor.agent._touch_activity('receiving stream response')
                    for beat in beats:
                        beat.child._touch_activity('receiving stream response')
                if tick == 2:
                    added = await asyncio.to_thread(created_paths.record, lanes[0], [{'path': f'{base}/new'}], 'write_file')
                    assert len(added) == 1
                await asyncio.gather(*(asyncio.to_thread(disk_footprint.step_note, a, kick=False) for a in lanes))
                for lane in lanes[6:12]:
                    await asyncio.to_thread(created_paths.remember_home, created_paths.chat_key(lane), str(tmp_path))
                await asyncio.sleep(max(0, start + tick * 2 - time.monotonic()))
            wall = time.monotonic() - start
            busy = (time.process_time() - cpu) / wall
            print(f'midturn={busy * 1000:.2f}m wall={wall:.2f}s wait calls={dict(waits)}')
            assert busy <= .2, busy
            assert len(waits) == 18 and max(waits.values()) <= 2
            assert not any(task.done() for task in tasks)
            for lane in lanes[:12]:
                lane.interrupt()
            for beat in beats:
                beat.settled.set()
            results = await asyncio.wait_for(asyncio.gather(*tasks), 2)
            assert results[6:12] == [('interrupted', None)] * 6
        finally:
            stream_release.set()
            release.set()
            for beat in beats:
                beat.settled.set()
                beat.stop()


@pytest.mark.asyncio
async def test_resume_shares_folder_probes_across_transcript_writes(tmp_path, monkeypatch):
    from gateway import session_local_inventory as inventory
    from tests.fixtures.legacy_seed import append_message
    from tui_gateway import git_probe

    store, client = await _native(tmp_path, monkeypatch, 2)
    probes = []
    branch, project = git_probe.branch, inventory._project
    monkeypatch.setattr(git_probe, 'branch', lambda cwd: probes.append('branch') or branch(cwd))
    monkeypatch.setattr(inventory, '_project', lambda cwd: probes.append('project') or project(cwd))
    try:
        for sid in ('chat0000', 'chat0001'):
            append_message(store.persistence, sid, 'assistant', sid + ' updated')
            reply = await client.dispatch({'id': sid, 'method': 'session.resume', 'params': {'session_id': sid}})
            assert reply['result']['messages'][-1]['content'] == sid + ' updated'
            assert reply['result']['info']['cwd'] == str(tmp_path)
        assert probes == ['branch', 'project']
    finally:
        await client.close()
        store.close_all_db_handles()


def test_resume_resolves_one_tool_selection_per_policy_refresh(monkeypatch):
    from gateway import session_policy
    from gateway.session_policy_refresh import refreshed_policy
    from tests.gateway.test_restart_reattach_burst import _policy

    calls = []
    resolve = session_policy._resolve_toolsets

    def counted(*args):
        calls.append(args[0])
        return resolve(*args)

    monkeypatch.setattr(session_policy, '_resolve_toolsets', counted)
    live = {'platform_toolsets': {'cli': ['terminal', 'lab']}, 'mcp_servers': {'lab': {'command': 'lab'}}}
    policy, _, _ = refreshed_policy(_policy(), live, {})
    assert {'terminal', 'lab'} <= set(policy.toolsets)
    assert calls == [{}]
    live['platform_toolsets']['cli'] = ['file']
    live['mcp_servers']['lab']['enabled'] = False
    updated, _, _ = refreshed_policy(policy, live, {})
    assert 'file' in updated.toolsets and 'lab' not in updated.toolsets
    assert calls == [{}, {}]


@pytest.mark.asyncio
@pytest.mark.parametrize('compacted', [False, True])
async def test_restart_sizes_live_history_once_only_if_there_is_an_archive(tmp_path, monkeypatch, compacted):
    from gateway import session_local_recovery as recovery
    from tests.gateway.test_resume_display_history import _append, _compact

    store, client = await _native(tmp_path, monkeypatch, 1)
    sizes = []
    size = recovery._row_bytes

    def counted(rows):
        sizes.append(len(rows))
        return size(rows)

    try:
        sid = 'chat0000'
        if compacted:
            _append(store.persistence, sid, 'TAIL_Q', 'TAIL_A')
            _compact(store.persistence, sid, 'in_place')
        monkeypatch.setattr(recovery, '_row_bytes', counted)
        reply = await client.dispatch({'id': 1, 'method': 'session.resume', 'params': {'session_id': sid}})
        rows = reply['result']['messages']
        assert any(row.get('archived') for row in rows) == compacted
        assert rows[0]['content'] == 'chat0000 question'
        assert sizes == ([sum(not row.get('archived') for row in rows)] if compacted else [])
    finally:
        await client.close()
        store.close_all_db_handles()
