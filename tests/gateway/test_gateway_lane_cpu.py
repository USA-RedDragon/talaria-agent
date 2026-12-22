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
