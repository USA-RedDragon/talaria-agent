import asyncio
import json
import threading
import time
from concurrent.futures import ThreadPoolExecutor

import pytest

from agent.phase_cpu import snapshot
from gateway import rpc_latency
from tui_gateway import ws as ws_module


@pytest.mark.asyncio
async def test_background_callable_uses_code_not_arguments_or_mutable_name():
    def collect(value):
        return value

    collect.__qualname__ = 'private_name'
    label = 'gateway.executor.background.test_background_callable_uses_code_not_arguments_or_mutable_name.collect'
    before = snapshot().get(label, {}).get('count', 0)
    rpc_latency.install_executor(asyncio.get_running_loop(), sample_cpu=False)
    assert await asyncio.to_thread(collect, 'private_argument') == 'private_argument'
    after = snapshot()
    assert after.get(label, {}).get('count', 0) == before + 1
    assert not any('private_' in key for key in after)


def test_context_worker_names_the_wrapped_request_not_the_phase_wrapper():
    from agent.chat_completion_helpers import _context_thread_target
    from agent.phase_cpu import callable_phase, phase_function

    @phase_function('test.job')
    def job():
        return 17

    target = _context_thread_target(job)
    assert target() == 17
    assert callable_phase('worker', target).endswith('.job')


def test_callable_labels_bound_new_names_without_losing_existing_ones(monkeypatch):
    from agent import phase_cpu

    monkeypatch.setattr(phase_cpu, '_CALLABLE_LABELS', set())
    label = phase_cpu.callable_phase
    for n in range(128):
        assert label(f'group{n}', snapshot) == f'group{n}.snapshot'
    assert label('overflow', snapshot) == 'overflow'
    assert label('group0', snapshot) == 'group0.snapshot'


class Peer:
    def __init__(self):
        self.requests = asyncio.Queue()
        self.replies = asyncio.Queue()

    async def accept(self):
        pass

    async def send_text(self, text):
        frame = json.loads(text)
        if "id" in frame:
            self.replies.put_nowait(frame)

    async def receive_text(self):
        frame = await self.requests.get()
        if frame is None:
            raise ws_module._WebSocketDisconnect()
        return json.dumps(frame)

    def call(self, rid, method):
        self.requests.put_nowait({"jsonrpc": "2.0", "id": rid, "method": method, "params": {}})


def _burn(duration_ns):
    until = time.thread_time_ns() + duration_ns
    while time.thread_time_ns() < until:
        pass


@pytest.mark.asyncio
async def test_ws_phase_charges_its_worker_but_excludes_unrelated_loop_work(monkeypatch):
    rpc_latency.install_executor(asyncio.get_running_loop())
    peer = Peer()
    started = asyncio.Event()
    release = asyncio.Event()

    class AuthorityConnection:
        actor = type("Actor", (), {"profile_id": "synthetic"})()

        def awaits_profile_start(self, request, held):
            return None

        async def dispatch(self, request):
            if request["method"] == "session.transcript":
                started.set()
                await release.wait()
                await asyncio.to_thread(_burn, 10_000_000)
                return {"jsonrpc": "2.0", "id": request["id"], "result": {"messages": []}}
            return {"jsonrpc": "2.0", "id": request["id"], "error": {"code": -32601, "message": "unknown"}}

        async def close(self):
            pass

    monkeypatch.setattr(ws_module, "_authority_connection", lambda *_: AuthorityConnection())
    monkeypatch.setattr(ws_module, "_start_backend_liveness", lambda: None)
    for name in ("_ensure_skin_watcher", "_ensure_lease_watcher"):
        monkeypatch.setattr(ws_module.server, name, lambda: None)
    before = snapshot()
    task = asyncio.create_task(ws_module.handle_ws(peer))
    try:
        async with asyncio.timeout(10):
            peer.call(1, "session.transcript")
            await started.wait()
            _burn(30_000_000)
            release.set()
            assert (await peer.replies.get())["result"] == {"messages": []}
            peer.call(2, "synthetic-private-method-1")
            peer.call(3, "synthetic-private-method-2")
            errors = [await peer.replies.get(), await peer.replies.get()]
            assert [reply["error"]["code"] for reply in errors] == [-32601, -32601]
    finally:
        release.set()
        peer.requests.put_nowait(None)
        await asyncio.wait_for(task, 10)

    after = snapshot()
    loop_label = "gateway.rpc.session.transcript"
    worker_label = "gateway.rpc.session.transcript.worker"
    unknown_label = "gateway.rpc.unknown"
    assert after[loop_label]["count"] - before.get(loop_label, {}).get("count", 0) == 1
    assert after[worker_label]["count"] - before.get(worker_label, {}).get("count", 0) == 1
    assert after[unknown_label]["count"] - before.get(unknown_label, {}).get("count", 0) == 2
    cpu = after[loop_label]["cpu_ns"] - before.get(loop_label, {}).get("cpu_ns", 0)
    worker_cpu = after[worker_label]["cpu_ns"] - before.get(worker_label, {}).get("cpu_ns", 0)
    assert 0 < cpu < 30_000_000
    assert worker_cpu >= 10_000_000
    assert not any("synthetic-private-method" in name for name in after)


@pytest.mark.asyncio
async def test_detached_jobs_stop_inheriting_finished_request_attribution():
    loop = asyncio.get_running_loop()
    loop.set_default_executor(rpc_latency.ChargingExecutor(max_workers=1))
    rpc_latency.install_executor(loop, sample_cpu=False)
    release = threading.Event()
    waiting = asyncio.Event()
    detached_start = asyncio.Event()
    threads = []

    def hold_worker():
        loop.call_soon_threadsafe(waiting.set)
        assert release.wait(10)

    async def late_work():
        await detached_start.wait()
        await asyncio.to_thread(threads.append, "detached")

    label = "gateway.rpc.process.list.worker"
    before = snapshot().get(label, {}).get("count", 0)
    background = "gateway.executor.background"

    def jobs():
        return sum(row['count'] for name, row in snapshot().items() if name.startswith(background))

    old_background = jobs()
    active_worker = loop.run_in_executor(None, hold_worker)
    try:
        async with asyncio.timeout(10):
            await waiting.wait()
            with rpc_latency.observe("process.list", worker_phase=label):
                accepted = loop.run_in_executor(None, threads.append, "accepted")
                with rpc_latency.observe("opaque"):
                    masked = loop.run_in_executor(None, threads.append, "masked")
                detached = asyncio.create_task(late_work())
            release.set()
            detached_start.set()
            await asyncio.gather(active_worker, accepted, masked, detached)
    finally:
        release.set()
        detached_start.set()
    assert threads == ["accepted", "masked", "detached"]
    assert jobs() == old_background + 3
    assert snapshot().get(label, {}).get("count", 0) == before + 1


@pytest.mark.asyncio
async def test_legacy_worker_already_queued_keeps_its_finished_request_attribution(monkeypatch):
    loop = asyncio.get_running_loop()
    release = threading.Event()
    waiting = asyncio.Event()
    reply = loop.create_future()
    method = "process.list"
    label = f"gateway.rpc.{method}.worker"

    class Sink:
        def write(self, frame):
            loop.call_soon_threadsafe(reply.set_result, frame)

    def hold_worker():
        loop.call_soon_threadsafe(waiting.set)
        assert release.wait(10)

    def handle(rid, params):
        assert params["session_id"] == "synthetic"
        return {"jsonrpc": "2.0", "id": rid, "result": {"processes": []}}

    monkeypatch.setitem(ws_module.server._methods, method, handle)
    before = snapshot().get(label, {}).get("count", 0)
    with ThreadPoolExecutor(max_workers=1) as pool:
        monkeypatch.setattr(ws_module.server, "_pool", pool)
        pool.submit(hold_worker)
        try:
            async with asyncio.timeout(10):
                await waiting.wait()
                with rpc_latency.observe(method, worker_phase=label):
                    assert ws_module.server.dispatch({
                        "jsonrpc": "2.0", "id": 1, "method": method, "params": {"session_id": "synthetic"},
                    }, Sink()) is None
                release.set()
                assert (await reply)["result"] == {"processes": []}
        finally:
            release.set()
    assert snapshot().get(label, {}).get("count", 0) == before + 1
