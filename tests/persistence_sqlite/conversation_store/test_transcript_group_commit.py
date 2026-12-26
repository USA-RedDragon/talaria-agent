"""Transcript appends from many streaming subagents share write transactions.

Production t184 ran ~55 subagents streaming into one state.db: every append flush was its own write
transaction, its commit (an fsync) was most of the writer mutex hold, and the flushes queued behind each other
for 5 s of mutex wait in 20 minutes. Appends that arrive while one is writing now share the next transaction,
each in its own savepoint, and a caller returns only once that transaction committed.
"""

import contextlib
import json
import sqlite3
import threading
import time

import pytest

from persistence.conversation.messages import NewMessage
from persistence.sqlite._holder import StoreHolder
from persistence.sqlite._state import write as writer
from persistence.core.errors import TurnLeaseLost
from persistence.sqlite.conversation import messages as repo
from persistence.sqlite.conversation._store.sessions import create_session

SESSIONS = 1800
ACTIVE = 60
ROUNDS = 10


class _Store:
    def __init__(self, holder):
        self._holder = holder

    def holder(self):
        return self._holder


@pytest.fixture()
def fleet(tmp_path):
    handle = StoreHolder(tmp_path / "state.db")
    for n in range(SESSIONS):
        create_session(handle, f"s{n:04d}", "test")
    yield handle
    handle.close()


@pytest.fixture()
def mutex(monkeypatch):
    seen = {"holds": [], "waits": []}
    held = writer._held_writer

    @contextlib.contextmanager
    def timed(lock, deadline, db, site):
        asked = time.monotonic()
        with held(lock, deadline, db, site):
            got = time.monotonic()
            seen["waits"].append(got - asked)
            try:
                yield
            finally:
                seen["holds"].append(time.monotonic() - got)

    monkeypatch.setattr(writer, "_held_writer", timed)
    return seen


def _round(i, r):
    call = {"id": f"c{i}-{r}", "type": "function",
            "function": {"name": "terminal", "arguments": json.dumps({"command": "ls " * 50})}}
    return [NewMessage(role="assistant", content=f"step {i} {r} " + "thinking " * 100, tool_calls=(call,)),
            NewMessage(role="tool", content=f"out {i} {r} " + "x " * 2000, tool_call_id=call["id"],
                       tool_name="terminal")]


def _stored(path, sid):
    conn = sqlite3.connect(path)
    try:
        rows = conn.execute("SELECT role, content FROM messages WHERE session_id = ? AND active = 1 ORDER BY id",
                            (sid,)).fetchall()
        count = conn.execute("SELECT message_count, tool_call_count FROM sessions WHERE id = ?", (sid,)).fetchone()
        return rows, count
    finally:
        conn.close()


def test_sixty_streaming_subagents_share_write_transactions(fleet, mutex):
    messages = repo.SQLiteMessageRepository(_Store(fleet))
    mutex["holds"].clear()
    mutex["waits"].clear()
    errors, waited = [], []

    def stream(i):
        sid = f"s{i * (SESSIONS // ACTIVE):04d}"
        for r in range(ROUNDS):
            started = time.monotonic()
            try:
                result = messages.append_batch(sid, _round(i, r))
            except Exception as exc:
                errors.append(exc)
                return
            waited.append(time.monotonic() - started)
            assert len(result.outcomes) == 2

    cpu = time.process_time()
    threads = [threading.Thread(target=stream, args=(i,)) for i in range(ACTIVE)]
    for thread in threads:
        thread.start()
    for thread in threads:
        thread.join(120)
    cpu = time.process_time() - cpu
    holds, waits = mutex["holds"], mutex["waits"]
    print(f"group commit: {ACTIVE * ROUNDS} flushes in {len(holds)} transactions, cpu {cpu:.2f}s, "
          f"hold max {max(holds) * 1e3:.0f}ms sum {sum(holds):.2f}s, mutex wait max {max(waits) * 1e3:.0f}ms "
          f"sum {sum(waits):.2f}s, caller wait sum {sum(waited):.1f}s")
    assert not errors, errors[0]
    assert len(holds) <= ACTIVE * ROUNDS // 3, len(holds)
    assert max(holds) < 0.5, max(holds)
    assert max(waits) < 0.25, max(waits)
    assert sum(waits) < 5.0, sum(waits)
    for i in range(ACTIVE):
        sid = f"s{i * (SESSIONS // ACTIVE):04d}"
        rows, count = _stored(fleet.db_path, sid)
        expected = [(m.role, m.content) for r in range(ROUNDS) for m in _round(i, r)]
        assert rows == expected, sid
        assert tuple(count) == (2 * ROUNDS, ROUNDS)


def test_a_refused_append_in_a_shared_transaction_fails_alone(fleet):
    messages = repo.SQLiteMessageRepository(_Store(fleet))
    held, release = threading.Event(), threading.Event()

    def slow(conn):
        held.set()
        release.wait(30)

    blocker = threading.Thread(target=lambda: fleet._execute_write(slow))
    blocker.start()
    assert held.wait(5)
    outcomes = {}

    def append(i, lease=None):
        try:
            outcomes[i] = messages.append_batch(f"s{i:04d}", _round(i, 0), turn_lease_holder=lease)
        except Exception as exc:
            outcomes[i] = exc

    threads = [threading.Thread(target=append, args=(i, "not-the-holder" if i == 1 else None)) for i in range(4)]
    for thread in threads:
        thread.start()
    time.sleep(0.2)
    release.set()
    blocker.join(10)
    for thread in threads:
        thread.join(30)
    assert isinstance(outcomes[1], TurnLeaseLost), outcomes[1]
    assert _stored(fleet.db_path, "s0001") == ([], (0, 0))
    for i in (0, 2, 3):
        assert len(outcomes[i].outcomes) == 2
        rows, count = _stored(fleet.db_path, f"s{i:04d}")
        assert rows == [(m.role, m.content) for m in _round(i, 0)]
        assert tuple(count) == (2, 1)


def test_an_append_is_committed_when_it_returns(fleet):
    messages = repo.SQLiteMessageRepository(_Store(fleet))
    for r in range(3):
        result = messages.append_batch("s0007", _round(7, r))
        conn = sqlite3.connect(fleet.db_path)
        try:
            ids = [row[0] for row in conn.execute("SELECT id FROM messages WHERE session_id = 's0007' ORDER BY id")]
        finally:
            conn.close()
        assert len(ids) == 2 * (r + 1)
        assert [o.id for o in result.outcomes] == ids[-2:]
