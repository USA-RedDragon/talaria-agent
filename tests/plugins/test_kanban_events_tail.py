"""The kanban events stream starts at the board's tail unless the client names a cursor.

``/events`` opened without ``since`` used to start at cursor 0 and replay every
``task_events`` row. The ``/board`` snapshot already holds the past; a client
that wants history asks for it with ``since``.
"""

from __future__ import annotations

import asyncio
import importlib.util
import sys
import threading
from pathlib import Path

import pytest


def _load_plugin_module():
    repo_root = Path(__file__).resolve().parents[2]
    plugin_file = repo_root / "plugins" / "kanban" / "dashboard" / "plugin_api.py"
    spec = importlib.util.spec_from_file_location(
        "hermes_dashboard_plugin_kanban_events_tail_test", plugin_file
    )
    assert spec is not None and spec.loader is not None
    mod = importlib.util.module_from_spec(spec)
    sys.modules[spec.name] = mod
    spec.loader.exec_module(mod)
    return mod


class _Ws:
    def __init__(self, query_params: dict[str, str]):
        self.query_params = query_params
        self.sent: list[dict] = []
        self._disconnect = asyncio.Event()

    async def accept(self):
        pass

    async def receive(self):
        await self._disconnect.wait()
        return {"type": "websocket.disconnect"}

    async def send_json(self, payload):
        self.sent.append(payload)

    async def close(self, code=None):
        pass


def _event(event_id: int, kind: str = "created") -> dict:
    return {
        "id": event_id,
        "task_id": "t",
        "run_id": None,
        "kind": kind,
        "payload": None,
        "created_at": event_id,
    }


class _Board:
    """Events 1..450 are already on disk; event 451 lands on the second poll."""

    def __init__(self):
        self.cursors: list[int] = []
        self.tail_reads = 0
        self.thread_ids: list[int] = []

    def event_cursor(self):
        self.tail_reads += 1
        self.thread_ids.append(threading.get_ident())
        return 450

    def events_after(self, cursor):
        self.cursors.append(cursor)
        self.thread_ids.append(threading.get_ident())
        on_disk = [_event(i) for i in range(1, 451)] + (
            [_event(451, "spawned")] if len(self.cursors) >= 2 else []
        )
        rows = [row for row in on_disk if row["id"] > cursor][:200]
        return rows[-1]["id"] if rows else cursor, rows

    def close(self):
        pass


async def _drive(monkeypatch, mod, ws, conn, polls: int) -> None:
    waits = 0

    async def _wait_for(awaitable, timeout):
        nonlocal waits
        waits += 1
        awaitable.close()
        if waits <= polls:
            raise TimeoutError
        return {"type": "websocket.disconnect"}

    monkeypatch.setattr(mod.asyncio, "wait_for", _wait_for)
    monkeypatch.setattr(mod.kbc, "connect", lambda *, board=None: conn)
    monkeypatch.setattr(mod, "_ws_upgrade_authorized", lambda ws: True)
    await mod.stream_events(ws)


@pytest.mark.asyncio
async def test_without_since_the_stream_starts_at_the_boards_tail(monkeypatch):
    mod = _load_plugin_module()
    conn, ws = _Board(), _Ws({})
    await _drive(monkeypatch, mod, ws, conn, polls=2)
    assert conn.cursors[0] == 450, "the first poll must start at the tail, not at 0"
    assert [event["id"] for frame in ws.sent for event in frame["events"]] == [451]
    assert ws.sent[-1]["cursor"] == 451
    assert len(set(conn.thread_ids)) == 1


@pytest.mark.asyncio
@pytest.mark.parametrize("since", ["0", "100"], ids=["replay-all", "catch-up"])
async def test_an_explicit_since_replays_from_exactly_there(monkeypatch, since):
    mod = _load_plugin_module()
    conn, ws = _Board(), _Ws({"since": since})
    await _drive(monkeypatch, mod, ws, conn, polls=1)
    assert conn.tail_reads == 0
    assert conn.cursors[0] == int(since)
    assert ws.sent[0]["events"][0]["id"] == int(since) + 1


@pytest.mark.asyncio
async def test_garbage_since_is_treated_as_no_cursor(monkeypatch):
    mod = _load_plugin_module()
    conn, ws = _Board(), _Ws({"since": "latest"})
    await _drive(monkeypatch, mod, ws, conn, polls=1)
    assert conn.cursors[0] == 450
