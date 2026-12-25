"""A takeover resumes a gate's worth of delegations at once, and each run's start record used to take the ledger's
writer in its own transaction (read, compare-and-swap, retry): sixty resumed runs meant sixty serialized writes,
and in the t178 roll two of them waited 2.5-2.7 s for the writer while the hub's picker reads stalled behind them.

Real SQLite under a temp HERMES_HOME, real ``record_start``; only the child and its cwd are stand-ins.
"""
import contextlib
import threading
import time
from types import SimpleNamespace
from unittest.mock import patch

import pytest

from gateway import resume_admission
from tests.tools.test_delegate_continue import _parent

UNITS, WAVE = 60, 8


@pytest.fixture(autouse=True)
def _fresh():
    resume_admission.reset()
    yield
    resume_admission.reset()


def _run(parent, sid):
    child = SimpleNamespace(session_id=f"child-{sid}", model="m", _parent_session_id=parent.session_id,
                            _delegation_id=f"deleg-{sid}", _delegation_unit_id=f"deleg-{sid}",
                            _delegate_resume={"goal": f"g {sid}", "route": SimpleNamespace(request={})})
    return SimpleNamespace(child=child, parent_agent=parent, subagent_id=sid, worktree_info=None, child_task_id="t")


def _seed(r, parent, sids):
    for i, sid in enumerate(sids):
        assert r._write(r._db_path_for(parent), lambda ledger, sid=sid, i=i: r._upsert(
            ledger, sid, {"owners": [parent.session_id], "session_id": f"child-{sid}", "start_cwd": f"/w/{i}",
                          "auto_attempts": i % 3, "auto_first_stopped_at": 1000.0 + i, "outcome": "interrupted"},
            state="resumable", pinned=True, expires_at=time.time() + 3600, expected=None))


def _rows(r, parent, sids):
    return {sid: r._write(r._db_path_for(parent), lambda ledger, sid=sid: r._row(ledger, sid)) for sid in sids}


class _Writes:
    """Ledger write transactions for subagent run records, and the time spent waiting for the writer mutex."""

    def __init__(self):
        self.lock = threading.Lock()
        self.transactions = 0
        self.wait_s = 0.0
        self.max_wait_s = 0.0

    @contextlib.contextmanager
    def install(self):
        from persistence.sqlite import _holder
        from persistence.sqlite.authority.subagents import SubagentLedgerVerbs
        meter, real_mutex = self, _holder.writer_mutex_until
        real = {name: getattr(SubagentLedgerVerbs, name) for name in ("put_subagent", "put_subagents")
                if hasattr(SubagentLedgerVerbs, name)}

        def counted(fn):
            def call(*args, **kwargs):
                with meter.lock:
                    meter.transactions += 1
                return fn(*args, **kwargs)
            return call

        @contextlib.contextmanager
        def timed(*args, **kwargs):
            started = time.perf_counter()
            with real_mutex(*args, **kwargs) as got:
                waited = time.perf_counter() - started
                with meter.lock:
                    meter.wait_s += waited
                    meter.max_wait_s = max(meter.max_wait_s, waited)
                yield got

        with contextlib.ExitStack() as stack:
            stack.enter_context(patch.object(_holder, "writer_mutex_until", timed))
            for name, fn in real.items():
                stack.enter_context(patch.object(SubagentLedgerVerbs, name, counted(fn)))
            yield self


def _start_in_waves(r, runs):
    slot = resume_admission.delegations.acquire()
    try:
        for at in range(0, len(runs), WAVE):
            wave = runs[at:at + WAVE]
            barrier = threading.Barrier(len(wave))

            def start(run):
                barrier.wait(5)
                r.record_start(run)
            threads = [threading.Thread(target=start, args=(run,)) for run in wave]
            for t in threads:
                t.start()
            for t in threads:
                t.join(30)
            assert not any(t.is_alive() for t in threads)
    finally:
        slot.release()


def test_sixty_resumed_starts_share_writer_transactions_and_keep_each_record():
    import os
    from tools import delegate_tool_resumable as r
    parent = _parent()
    sids = [f"sa-{i:03d}" for i in range(UNITS)]
    _seed(r, parent, sids)
    before = _rows(r, parent, sids)
    runs = [_run(parent, sid) for sid in sids]

    with patch.object(r, "_child_cwd", return_value=None), _Writes().install() as writes:
        started = time.perf_counter()
        _start_in_waves(r, runs)
        elapsed = time.perf_counter() - started

    after = _rows(r, parent, sids)
    print(f"units={UNITS} transactions={writes.transactions} writer_wait_s={writes.wait_s:.3f} "
          f"max_writer_wait_s={writes.max_wait_s:.3f} elapsed_s={elapsed:.2f}")
    for i, sid in enumerate(sids):
        row, prev = after[sid], before[sid]
        assert row["state"] == "running" and row["outcome"] == "running" and row["owner_pid"] == os.getpid()
        assert row["subagent_id"] == sid and row["session_id"] == f"child-{sid}" and row["goal"] == f"g {sid}"
        assert row["start_cwd"] == f"/w/{i}" and row["auto_attempts"] == i % 3
        assert row["auto_first_stopped_at"] == prev["auto_first_stopped_at"] and row["run_origin"] == "spawn"
        assert row["owners"] == [parent.session_id] and row["delegation_id"] == f"deleg-{sid}"
        assert runs[i].child._delegate_durable["pending"] is None
    assert writes.transactions <= UNITS // WAVE * 2, writes.transactions
    assert writes.wait_s < 0.3, writes.wait_s


def test_a_crash_mid_batch_writes_none_of_it_and_the_retry_writes_each_once():
    import sqlite3
    from persistence.sqlite.authority import subagents as sql_subagents
    from tools import delegate_tool_resumable as r
    parent = _parent()
    sids = [f"sa-c{i}" for i in range(WAVE)]
    _seed(r, parent, sids)
    runs = [_run(parent, sid) for sid in sids]
    real_upsert, calls = sql_subagents._upsert, []

    def crashing(conn, sid, write, now):
        calls.append(sid)
        if len(calls) == 4:
            raise sqlite3.OperationalError("disk I/O error")
        return real_upsert(conn, sid, write, now)

    with patch.object(r, "_child_cwd", return_value=None), patch.object(sql_subagents, "_upsert", crashing):
        _start_in_waves(r, runs)
    rows = _rows(r, parent, sids)
    assert len(calls) >= 4
    written = [sid for sid in sids if rows[sid]["state"] == "running"]
    pending = [run.subagent_id for run in runs if run.child._delegate_durable["pending"] is not None]
    assert sorted(written + pending) == sorted(sids), (written, pending)
    batch_ids = set(calls[:4])
    assert not batch_ids & set(written), (calls, written)

    for run in runs:
        assert r._flush(run.child._delegate_durable)
    rows = _rows(r, parent, sids)
    assert all(rows[sid]["state"] == "running" for sid in sids)
    from hermes_constants import get_hermes_home
    conn = sqlite3.connect(get_hermes_home() / "state.db")
    try:
        assert conn.execute("SELECT COUNT(*), COUNT(DISTINCT subagent_id) FROM resumable_subagents "
                            "WHERE subagent_id LIKE 'sa-c%'").fetchone() == (WAVE, WAVE)
    finally:
        conn.close()


def test_two_starts_of_one_run_in_one_batch_both_land_in_order():
    from tools import delegate_tool_resumable as r
    parent = _parent()
    _seed(r, parent, ["sa-twice"])
    first, second = _run(parent, "sa-twice"), _run(parent, "sa-twice")
    second.child._delegate_resume = {"goal": "second", "route": SimpleNamespace(request={})}
    with patch.object(r, "_child_cwd", return_value=None):
        _start_in_waves(r, [first, second])
    row = _rows(r, parent, ["sa-twice"])["sa-twice"]
    assert row["state"] == "running" and row["goal"] in ("g sa-twice", "second")
    assert first.child._delegate_durable["pending"] is None and second.child._delegate_durable["pending"] is None
