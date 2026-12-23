"""One loopback hub socket with a restart backlog, blocked input and saturated transcript reads."""
import asyncio
import json
import time

import pytest
from websockets.asyncio.client import connect
from websockets.asyncio.server import serve
from websockets.exceptions import ConnectionClosed

from gateway import session_finite, session_local_adoption, session_stored_reads
from tests.gateway.test_session_list_deep_limit import _native
from tests.gateway.test_stop_withdraws_inputs import StopAgent
from tui_gateway import server, ws


class _Socket:
    """Adapt websockets' accepted connection to handle_ws's Starlette interface."""

    def __init__(self, peer, authority):
        self.scope = {"hermes.session_authority": authority}
        self.send_text, self.close, self.peer = peer.send, peer.close, peer

    async def accept(self):
        pass

    async def receive_text(self):
        try:
            return await self.peer.recv()
        except ConnectionClosed as exc:
            raise ws._WebSocketDisconnect() from exc


@pytest.mark.asyncio
async def test_one_input_and_a_full_picker_do_not_block_another_turn_or_stop(tmp_path, monkeypatch):
    store, native = await _native(tmp_path, monkeypatch, 42)
    authority = native.authority
    target = "chat0041"
    release, one_viewer, turn_done = asyncio.Event(), asyncio.Event(), asyncio.Event()
    running, agent = asyncio.Queue(), StopAgent()
    active, reads, replies = [], [], {}
    adopt, transcript = session_local_adoption.adopt_before_restore, session_stored_reads.transcript

    async def hold_resume(owner, sid):
        if sid not in ("chat0000", target):
            active.append(sid)
            await (one_viewer if sid == "chat0002" else release).wait()
        return await adopt(owner, sid)

    async def hold_read(connection, ref, params):
        reads.append(ref.session_id)
        await release.wait()
        return await transcript(connection, ref, params)

    async def execute(owner, ref, row):
        owner.adopt_agent(ref.session_id, row["generation"], agent)
        running.put_nowait((ref.session_id, row["payload"]["text"], row["generation"]))
        await turn_done.wait()
        return "ok"

    async def handle(peer):
        await ws.handle_ws(_Socket(peer, authority), auth_identity=native._identity)

    monkeypatch.setattr(session_local_adoption, "adopt_before_restore", hold_resume)
    monkeypatch.setattr(session_stored_reads, "transcript", hold_read)
    monkeypatch.setattr(session_finite, "execute_finite_admission", execute)
    monkeypatch.setattr(ws, "_start_backend_liveness", lambda: None)
    monkeypatch.setattr(server, "_ensure_skin_watcher", lambda: None)
    monkeypatch.setattr(server, "_ensure_lease_watcher", lambda: None)

    async def send(rid, method, **params):
        frame = {"jsonrpc": "2.0", "method": method, "params": params}
        if rid is not None:
            frame["id"] = rid
        await client.send(json.dumps(frame))

    async def receive(rid):
        while rid not in replies:
            for line in (await client.recv()).splitlines():
                frame = json.loads(line)
                if "id" in frame:
                    assert frame["id"] not in replies
                    replies[frame["id"]] = frame
        return replies[rid]

    try:
        async with serve(handle, "127.0.0.1", 0) as listener:
            port = listener.sockets[0].getsockname()[1]
            async with connect(f"ws://127.0.0.1:{port}") as client:
                try:
                    await send(0, "session.resume", session_id="chat0000")
                    assert (await asyncio.wait_for(receive(0), 5))["result"]["session_id"] == "chat0000"
                    await send(1, "session.resume", session_id="chat0001", for_input=True)
                    for n in range(2, 42):
                        await send(n, "session.resume", session_id=f"chat{n:04d}")
                    for n in range(11):
                        await send(f"read{n}", "session.transcript", session_id="chat0000")
                    start = time.monotonic()
                    async with asyncio.timeout(2):
                        await send(None, "$/prioritizeResume", session_id=target, request_id=41)
                        await send("submit", "prompt.submit", session_id=target, submission_id="delivery", text="deliver")
                        await send("ping", "gateway.ping")
                        await send("fence", "ping")  # dispatched after promotion, unlike the heartbeat
                        assert (await receive("ping"))["result"]["ok"]
                        assert (await receive("fence"))["result"]["pong"]
                        assert (await receive("read10"))["error"]["data"]["retryable"]
                        assert active == [f"chat{i:04d}" for i in range(1, 5)]
                        assert reads == ["chat0000"] * 2
                        one_viewer.set()  # one worker is available, but the first input is still stuck
                        assert (await receive(41))["result"]["session_id"] == target
                        assert "result" in await receive("submit")
                        sid, text, generation = await running.get()
                        assert (sid, text) == (target, "deliver")
                        started = time.monotonic()
                        await send("stop", "session.interrupt", session_id=target, execution_generation=generation)
                        assert (await receive("stop"))["result"]["withdrawn_inputs"] == []
                        assert agent._hard_interrupt_requested.is_set()
                        assert 1 not in replies and "read0" not in replies
                        stopped = time.monotonic()
                        print(f"turn start {started - start:.3f}s, Stop {stopped - started:.3f}s")
                        assert started - start < 1, "turn start took a second under picker load"
                        assert stopped - started < .5, "Stop took half a second under picker load"
                finally:
                    one_viewer.set()
                    release.set()
                    turn_done.set()
                async with asyncio.timeout(10):
                    for n in range(42):
                        assert (await receive(n))["result"]["session_id"] == f"chat{n:04d}"
                    for n in range(10):
                        assert (await receive(f"read{n}"))["result"]["session_id"] == "chat0000"
                assert list(replies).index(41) < list(replies).index("submit")
    finally:
        if target in authority.sessions and (task := authority.sessions[target].task):
            await asyncio.wait_for(task, 3)
        await native.close()
        store.close_all_db_handles()
