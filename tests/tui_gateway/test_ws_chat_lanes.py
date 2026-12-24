"""Per-chat dispatch lanes on one WebSocket.

A frame naming a chat (``params.session_id``) runs on that chat's lane: in arrival order with the
chat's other frames, never behind another chat's handler. Frames without a chat keep the serial lane,
and a chat frame starts only after every frame read before it on that lane has finished.

The real ``handle_ws`` dispatcher; only ``_dispatch_request`` is a gated async stand-in.
"""
import asyncio
import json

import pytest

from tui_gateway import server
from tui_gateway import ws as ws_mod


class Socket:
    def __init__(self):
        self.inbound = asyncio.Queue()
        self.received = 0
        self.sent = []
        self.fail_ids = set()

    async def accept(self):
        pass

    async def send_text(self, line):
        frame = json.loads(line)
        if frame.get("id") in self.fail_ids:
            raise RuntimeError("peer gone")
        self.sent.append(frame)

    async def receive_text(self):
        item = await self.inbound.get()
        if item is None:
            raise ws_mod._WebSocketDisconnect()
        self.received += 1
        return json.dumps(item)

    async def close(self):
        pass


@pytest.fixture
def rig(monkeypatch):
    gates, log = {}, []

    async def dispatch(authority, req, method, transport):
        log.append(f"start:{req['id']}")
        try:
            gate = gates.get(req["id"])
            if gate is not None:
                await gate.wait()
        except asyncio.CancelledError:
            log.append(f"cancelled:{req['id']}")
            raise
        log.append(f"done:{req['id']}")
        return {"jsonrpc": "2.0", "id": req["id"], "result": {}}

    monkeypatch.setattr(ws_mod, "_dispatch_request", dispatch)
    monkeypatch.setattr(ws_mod, "_start_backend_liveness", lambda: None)
    monkeypatch.setattr(server, "_ensure_skin_watcher", lambda: None)
    monkeypatch.setattr(server, "_ensure_lease_watcher", lambda: None)
    monkeypatch.setattr(server, "_WS_ORPHAN_REAP_GRACE_S", 0)
    monkeypatch.setattr(server, "_close_sessions_for_transport", lambda transport, end_reason: (log.append("teardown"), (0, 0))[1])
    return Socket(), gates, log


def rpc(req_id, method, session_id=None):
    return {"jsonrpc": "2.0", "id": req_id, "method": method,
            "params": {} if session_id is None else {"session_id": session_id}}


async def settle(predicate, timeout=5.0):
    deadline = asyncio.get_running_loop().time() + timeout
    while not predicate():
        if asyncio.get_running_loop().time() > deadline:
            return False
        await asyncio.sleep(0.01)
    return True


@pytest.mark.asyncio
async def test_input_promotes_only_its_pending_resume_without_reordering(rig, monkeypatch, tmp_path):
    from gateway import session_local_adoption
    from tests.gateway.test_session_list_deep_limit import _native

    sock, _, _ = rig
    store, client = await _native(tmp_path, monkeypatch, 5)
    original = session_local_adoption.adopt_before_restore
    viewers, ready, release = [], asyncio.Event(), asyncio.Event()

    async def hold_viewers(authority, sid):
        if sid != 'chat0004':
            viewers.append(sid)
            if len(viewers) == 3:
                ready.set()
            await release.wait()
        return await original(authority, sid)

    async def dispatch(authority, req, method, transport):
        return await client.dispatch(req)

    monkeypatch.setattr(session_local_adoption, 'adopt_before_restore', hold_viewers)
    monkeypatch.setattr(ws_mod, '_dispatch_request', dispatch)
    task = asyncio.create_task(ws_mod.handle_ws(sock))
    try:
        for n in range(5):
            sock.inbound.put_nowait(rpc(n, 'session.resume', f'chat{n:04d}'))
        await asyncio.wait_for(ready.wait(), 3)
        sock.inbound.put_nowait(rpc(5, 'ping'))
        assert await settle(lambda: any(f.get('id') == 5 for f in sock.sent))
        for sid in ('chat0003', 'chat0004'):
            sock.inbound.put_nowait({'jsonrpc': '2.0', 'method': '$/prioritizeResume',
                                     'params': {'session_id': sid, 'request_id': 4}})
        assert await settle(lambda: any(f.get('id') == 4 for f in sock.sent), 2), sock.sent
        assert len(viewers) == 3
        assert [f['result']['session_id'] for f in sock.sent if f.get('id') == 4] == ['chat0004']
    finally:
        task.cancel()
        await asyncio.gather(task, return_exceptions=True)
        release.set()
        await client.close()
        store.close_all_db_handles()


@pytest.mark.asyncio
async def test_input_behind_active_viewer_keeps_first_reads_and_full_inventory(rig, monkeypatch, tmp_path):
    import threading
    from gateway import session_local_recovery as recovery
    from tests.gateway.test_session_list_deep_limit import _native

    sock, _, _ = rig
    store, client = await _native(tmp_path, monkeypatch, 2)
    db = store.persistence
    sid = 'chat0000'
    prepare, listing = recovery.prepare_local_session, db.admissions.list
    loop = asyncio.get_running_loop()
    entered, queued, release = asyncio.Event(), asyncio.Event(), threading.Event()
    reads, scheduled = [], []

    def restoring(*args, **kwargs):
        item = prepare(*args, **kwargs)
        if not kwargs.get('catch_up', True):  # not the initial legacy adoption
            if not reads:
                loop.call_soon_threadsafe(entered.set)
                assert release.wait(10)
                db.sessions.update_system_prompt('chat0001', 'during restore')
            reads.append('restore')
        return item

    def pending(**kwargs):
        rows = listing(**kwargs)
        if kwargs['session_id'] == sid and sid not in client.subscriptions:
            if 'pending' not in reads:
                db.sessions.update_system_prompt('chat0001', 'during attach')
            reads.append('pending')
        return rows

    async def dispatch(authority, req, method, transport):
        if method == 'ping':  # control lane reached only after both submits were queued
            queued.set()
        return await client.dispatch(req)

    monkeypatch.setattr(recovery, 'prepare_local_session', restoring)
    monkeypatch.setattr(db.admissions, 'list', pending)
    monkeypatch.setattr(client.authority, '_schedule', scheduled.append)  # stop before the provider
    monkeypatch.setattr(ws_mod, '_dispatch_request', dispatch)
    task = asyncio.create_task(ws_mod.handle_ws(sock))
    try:
        viewer = rpc(1, 'session.resume', sid)
        viewer['params'].update(tail_rows=1500, tail_bytes=512 << 10)
        sock.inbound.put_nowait(viewer)
        await asyncio.wait_for(entered.wait(), 10)
        for i in (2, 3):
            prompt = rpc(i, 'prompt.submit', sid)
            prompt['params'].update(submission_id=f'input-{i}', text=f'input {i}')
            sock.inbound.put_nowait(prompt)
        sock.inbound.put_nowait(rpc(4, 'ping'))
        await asyncio.wait_for(queued.wait(), 5)
        assert sid not in client.subscriptions and not scheduled
        release.set()
        sock.inbound.put_nowait(None)
        await asyncio.wait_for(task, 15)
        replies = [f for f in sock.sent if f.get('id') in (1, 2, 3)]
        assert [f['id'] for f in replies] == [1, 2, 3]
        view, first, second = (f['result'] for f in replies)
        assert [r['content'] for r in view['messages']] == ['chat0000 question', 'chat0000 answer']
        assert not view['pending'] and 'enabled_toolsets' in view['info']
        assert [r.session_id for r in scheduled] == [sid, sid]
        rows = await asyncio.to_thread(listing, session_id=sid)
        assert [r.request_id for r in rows] == ['input-2', 'input-3']
        assert [r.admission_id for r in rows] == [first['admission_id'], second['admission_id']]
        assert reads == ['restore', 'pending']
    finally:
        release.set()
        task.cancel()
        await asyncio.gather(task, return_exceptions=True)
        await client.close()
        store.close_all_db_handles()


@pytest.mark.asyncio
async def test_a_chat_waiting_on_its_lock_does_not_hold_other_frames(rig):
    sock, gates, log = rig
    gates["stuck"] = release = asyncio.Event()
    task = asyncio.create_task(ws_mod.handle_ws(sock))
    sock.inbound.put_nowait(rpc("stuck", "prompt.submit", "a"))
    sock.inbound.put_nowait(rpc("list", "session.list"))
    sock.inbound.put_nowait(rpc("other", "prompt.submit", "b"))
    sock.inbound.put_nowait(rpc("attach", "image.attach_bytes", "b"))
    try:
        assert await settle(lambda: {"done:list", "done:other", "done:attach"} <= set(log)), log
        assert "done:stuck" not in log
    finally:
        release.set()
    assert await settle(lambda: "done:stuck" in log)
    sock.inbound.put_nowait(None)
    await asyncio.wait_for(task, 10)
    assert {frame["id"] for frame in sock.sent if "id" in frame} == {"stuck", "list", "other", "attach"}


@pytest.mark.asyncio
async def test_one_chats_frames_keep_arrival_order(rig):
    sock, gates, log = rig
    gates["submit"] = release = asyncio.Event()
    task = asyncio.create_task(ws_mod.handle_ws(sock))
    sock.inbound.put_nowait(rpc("submit", "prompt.submit", "a"))
    sock.inbound.put_nowait(rpc("interrupt", "session.interrupt", "a"))
    sock.inbound.put_nowait(rpc("info", "session.info", "a"))
    assert await settle(lambda: "start:submit" in log)
    assert not await settle(lambda: "start:interrupt" in log, timeout=0.5), "a chat's later frame overtook its running one"
    release.set()
    assert await settle(lambda: "done:info" in log)
    sock.inbound.put_nowait(None)
    await asyncio.wait_for(task, 10)
    assert [e for e in log if e.startswith("start:")] == ["start:submit", "start:interrupt", "start:info"]


@pytest.mark.asyncio
async def test_a_chat_frame_waits_for_the_connection_frames_read_before_it(rig):
    """Connection-wide state a client sets first (``client.capabilities``) is in place for its chat frames."""
    sock, gates, log = rig
    gates["caps"] = release = asyncio.Event()
    task = asyncio.create_task(ws_mod.handle_ws(sock))
    sock.inbound.put_nowait(rpc("caps", "client.capabilities"))
    sock.inbound.put_nowait(rpc("submit", "prompt.submit", "a"))
    assert await settle(lambda: "start:caps" in log)
    assert not await settle(lambda: "start:submit" in log, timeout=0.5), "a chat frame overtook an earlier connection frame"
    release.set()
    assert await settle(lambda: "done:submit" in log)
    sock.inbound.put_nowait(None)
    await asyncio.wait_for(task, 10)


@pytest.mark.asyncio
async def test_waiting_chat_frames_keep_reader_backpressure(rig, monkeypatch):
    sock, gates, log = rig
    gates[0] = dispatch_release = asyncio.Event()
    send_entered = [asyncio.Event(), asyncio.Event()]
    send_release = [asyncio.Event(), asyncio.Event()]
    send_text = sock.send_text

    async def gated_send(line):
        req_id = json.loads(line).get("id")
        if req_id in (0, 1):
            send_entered[req_id].set()
            await send_release[req_id].wait()
        await send_text(line)

    monkeypatch.setattr(sock, "send_text", gated_send)
    burst = ws_mod._WS_DISPATCH_QUEUE_MAX * 4
    # The running head still owns its lane slot. Beyond the two bounded queues,
    # the dispatcher and reader each hold at most one frame awaiting admission.
    bound = ws_mod._WS_DISPATCH_QUEUE_MAX + ws_mod._WS_CHAT_LANE_WAITING_MAX + 2
    loop = asyncio.get_running_loop()
    full = {n: loop.create_future() for n in (bound - 1, bound)}
    put = asyncio.Queue.put

    async def observe_put(queue, frame):
        # Observe the real dispatch queue immediately before its put suspends.
        if isinstance(frame, dict) and frame.get("method") == "prompt.submit":
            reached = full.get(frame["id"])
            if reached is not None:
                reached.set_result(queue.qsize() if queue.full() else None)
        await put(queue, frame)

    async def assert_reader_parked(received):
        assert await asyncio.wait_for(full[received - 1], 5) == ws_mod._WS_DISPATCH_QUEUE_MAX
        assert sock.received == received and sock.inbound.qsize() == burst - received

    monkeypatch.setattr(asyncio.Queue, "put", observe_put)
    for n in range(burst):
        sock.inbound.put_nowait(rpc(n, "prompt.submit", "a"))
    task = asyncio.create_task(ws_mod.handle_ws(sock))
    try:
        await assert_reader_parked(bound)
        assert log == ["start:0"]
        (ready,) = sock.sent
        assert ready["method"] == "event" and ready["params"]["type"] == "gateway.ready"

        dispatch_release.set()
        await asyncio.wait_for(send_entered[0].wait(), 5)
        assert sock.received == bound and log == ["start:0", "done:0"]
        assert sock.sent == [ready]

        send_release[0].set()
        await asyncio.wait_for(send_entered[1].wait(), 5)
        await assert_reader_parked(bound + 1)
        assert log == ["start:0", "done:0", "start:1", "done:1"]
        assert sock.sent == [ready, {"jsonrpc": "2.0", "id": 0, "result": {}}]

        send_release[1].set()
        sock.inbound.put_nowait(None)
        await asyncio.wait_for(task, 30)
    finally:
        if not task.done():
            task.cancel()
            await asyncio.gather(task, return_exceptions=True)

    assert sock.received == burst
    assert sock.sent == [ready] + [{"jsonrpc": "2.0", "id": n, "result": {}} for n in range(burst)]
    assert [e for e in log if e.startswith("start:")] == [f"start:{n}" for n in range(burst)]


@pytest.mark.asyncio
async def test_hang_up_finishes_frames_read_before_it(rig):
    """As on the serial lane: a viewer leaving never drops a chat's frames already read, and the
    transport teardown runs after them."""
    sock, gates, log = rig
    gates["submit"] = release = asyncio.Event()
    task = asyncio.create_task(ws_mod.handle_ws(sock))
    sock.inbound.put_nowait(rpc("submit", "prompt.submit", "a"))
    sock.inbound.put_nowait(rpc("interrupt", "session.interrupt", "a"))
    assert await settle(lambda: sock.received == 2 and "start:submit" in log)
    sock.inbound.put_nowait(None)
    assert not await settle(lambda: "teardown" in log, timeout=1.0), "teardown ran under a chat's running frame"
    release.set()
    await asyncio.wait_for(task, 10)
    assert log[-3:] == ["start:interrupt", "done:interrupt", "teardown"]


@pytest.mark.asyncio
async def test_server_shutdown_does_not_wait_for_a_chat_frame(rig):
    sock, gates, log = rig
    gates["submit"] = release = asyncio.Event()
    task = asyncio.create_task(ws_mod.handle_ws(sock))
    sock.inbound.put_nowait(rpc("submit", "prompt.submit", "a"))
    try:
        assert await settle(lambda: "start:submit" in log)
        task.cancel()
        done, _ = await asyncio.wait({task}, timeout=5)
        assert task in done, "socket shutdown still waits for the chat's frame"
        assert "cancelled:submit" in log
    finally:
        release.set()
        await asyncio.gather(task, return_exceptions=True)


@pytest.mark.asyncio
async def test_a_failed_chat_reply_ends_the_link_and_drops_the_chats_unstarted_frames(rig):
    sock, gates, log = rig
    gates["first"] = release = asyncio.Event()
    sock.fail_ids.add("first")
    task = asyncio.create_task(ws_mod.handle_ws(sock))
    sock.inbound.put_nowait(rpc("first", "prompt.submit", "a"))
    sock.inbound.put_nowait(rpc("second", "session.interrupt", "a"))
    assert await settle(lambda: sock.received == 2 and "start:first" in log)
    release.set()
    await asyncio.wait_for(task, 10)
    assert "start:second" not in log
    assert log[-1] == "teardown"


@pytest.mark.asyncio
@pytest.mark.parametrize("method, count", [("session.info", 1), ("session.list", 1), ("session.active_list", 1),
                                           ("session.transcript", 10), ("session.transcript", 11)])
async def test_picker_congestion_does_not_park_controls_or_heartbeat(rig, method, count):
    sock, gates, log = rig
    release = asyncio.Event()
    task = asyncio.create_task(ws_mod.handle_ws(sock))
    try:
        for n in range(count):
            gates[n] = release
            sock.inbound.put_nowait(rpc(n, method, None if method.endswith("list") else f"chat-{n}"))
        assert await settle(lambda: "start:0" in log)
        sock.inbound.put_nowait(rpc("submit", "prompt.submit", "input"))
        sock.inbound.put_nowait(rpc("stop", "session.interrupt", "another"))
        sock.inbound.put_nowait(rpc("heartbeat", "gateway.ping"))
        assert await settle(lambda: {"submit", "stop", "heartbeat"} <= {
            f.get("id") for f in sock.sent if "result" in f}, timeout=1), (sock.received, log)
        assert "done:0" not in log
    finally:
        release.set()
        assert await settle(lambda: len(sock.sent) == count + 4)
        sock.inbound.put_nowait(None)
        await asyncio.wait_for(task, 5)
    assert {f["id"] for f in sock.sent if "id" in f} == {*range(count), "submit", "stop", "heartbeat"}
