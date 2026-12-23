"""The real accounting writer under a many-session backlog."""

import sqlite3
import threading
import time
from contextlib import closing

import pytest

from persistence.conversation.sessions import NewSession
from persistence.sqlite import _holder
from persistence.sqlite.conversation._store import usage


def _gate_writer(monkeypatch, holder):
    entered, release = threading.Event(), threading.Event()
    apply = holder._apply_token_batch

    def gate(batch):
        entered.set()
        assert release.wait(10)
        return apply(batch)

    monkeypatch.setattr(holder, "_apply_token_batch", gate)
    return entered, release


def test_interleaved_accounting_uses_bounded_transactions(backend, scope_a, monkeypatch):
    store = backend.open(scope_a)
    holder = store.holder()
    sessions = [f"child-{i}" for i in range(40)]
    for sid in sessions:
        store.sessions.create(NewSession(sid, "cli", model="before"))
    entered, release = _gate_writer(monkeypatch, holder)
    commits = []
    holder._conn.set_trace_callback(lambda sql: commits.append(sql) if sql == "COMMIT" else None)
    try:
        holder.queue_token_counts("guard", input_tokens=1)
        assert entered.wait(5)
        for turn in range(10):
            for sid in sessions:
                holder.queue_token_counts(sid, source="cli", model=f"m{turn % 2}", billing_provider="p",
                                          input_tokens=turn, api_call_count=1, prompt_cache_clock=str(turn),
                                          estimated_cost_usd=0.25, actual_cost_usd=0.125)
    finally:
        release.set()
    assert store.usage.flush_usage(10)
    holder._conn.set_trace_callback(None)
    for sid in sessions:
        row = store.sessions.get(sid)
        assert (row.model, row.input_tokens, row.api_call_count) == ("m0", 45, 10)
        assert (row.estimated_cost_usd, row.actual_cost_usd) == (2.5, 1.25)
        assert store.usage.prompt_cache_clock(sid).clock == "9"
        rows = holder._read_all("SELECT model, input_tokens, api_call_count FROM session_model_usage "
                                "WHERE session_id=? ORDER BY model", (sid,))
        assert list(map(tuple, rows)) == [("m0", 20, 5), ("m1", 25, 5)]
    assert 2 < len(commits) <= 26


def test_real_begin_lock_exhaustion_retries_without_overtaking(backend, scope_a, monkeypatch):
    store = backend.open(scope_a)
    holder = store.holder()
    holder._conn.execute("PRAGMA busy_timeout=5")
    monkeypatch.setattr(holder, "_WRITE_PATIENCE_S", 0.02)
    exhausted = threading.Event()
    monkeypatch.setattr(_holder, "log_write_lock_holders", lambda *args: exhausted.set())
    with closing(sqlite3.connect(holder.db_path)) as sibling:
        sibling.execute("BEGIN IMMEDIATE")
        holder.queue_token_counts("delayed", input_tokens=10, model="m1", source="cli", api_call_count=1)
        assert exhausted.wait(5)
        holder.queue_token_counts("delayed", input_tokens=2, model="m2", api_call_count=1)
        assert not store.usage.flush_usage(timeout=0)
        sibling.rollback()
    assert store.usage.flush_usage()
    row = store.sessions.get("delayed")
    assert (row.source, row.model, row.input_tokens, row.api_call_count) == ("cli", "m1", 12, 2)


@pytest.mark.parametrize("error", [sqlite3.OperationalError, _holder.WriterMutexTimeout, _holder._WriteLockTimeout])
def test_post_commit_lock_error_never_replays_usage(backend, scope_a, monkeypatch, error):
    store = backend.open(scope_a)
    holder = store.holder()
    monkeypatch.setattr(holder, "_CHECKPOINT_EVERY_N_WRITES", 1)
    attempts = []

    def checkpoint():
        attempts.append(1)
        if len(attempts) == 1:
            raise error("database is locked")

    monkeypatch.setattr(holder, "_try_wal_checkpoint", checkpoint)
    holder.queue_token_counts("ambiguous", input_tokens=5)
    ok = store.usage.flush_usage()
    assert store.sessions.get("ambiguous").input_tokens == 5
    assert len(attempts) == 1
    assert ok is False
    assert not store.usage.flush_usage(timeout=0)


@pytest.mark.parametrize("failure", ["constraint", "callback", "sql_expression"])
def test_rejected_delta_rolls_back_its_guard_without_losing_neighbors(backend, scope_a, monkeypatch, failure):
    store = backend.open(scope_a)
    holder = store.holder()
    if failure == "sql_expression":
        # A row-specific SQL expression may raise SQLITE_ERROR, not SQLITE_CONSTRAINT.
        holder._write_sql("""CREATE TRIGGER invalid_json BEFORE UPDATE OF input_tokens ON sessions
                             WHEN NEW.id='rejected' BEGIN SELECT json_extract(NEW.id, '$.model'); END""")
    elif failure == "constraint":
        holder._write_sql("""CREATE TRIGGER reject_counter BEFORE UPDATE OF input_tokens ON sessions
                             WHEN NEW.id='rejected' BEGIN SELECT RAISE(ABORT, 'refused'); END""")
    else:
        apply = usage._update_token_counts_in_transaction

        def reject(holder, conn, sid, **kwargs):
            apply(holder, conn, sid, **kwargs)
            if sid == "rejected":
                raise RuntimeError("refused")

        monkeypatch.setattr(usage, "_update_token_counts_in_transaction", reject)
    entered, release = _gate_writer(monkeypatch, holder)
    holder.queue_token_counts("gate", input_tokens=1)
    try:
        assert entered.wait(5)
        for sid in ("before", "rejected", "after"):
            holder.queue_token_counts(sid, input_tokens=3, api_call_count=1)
    finally:
        release.set()
    assert not store.usage.flush_usage()
    assert store.sessions.get("rejected") is None
    assert store.sessions.get("before").input_tokens == 3
    assert store.sessions.get("after").input_tokens == 3
    assert not store.usage.flush_usage(timeout=0)


def test_lock_retry_budget_parks_backlog_until_next_flush(backend, scope_a, monkeypatch):
    store = backend.open(scope_a)
    holder = store.holder()
    holder._conn.execute("PRAGMA busy_timeout=5")
    monkeypatch.setattr(holder, "_WRITE_PATIENCE_S", 0.02)
    refusals = []
    monkeypatch.setattr(_holder, "log_write_lock_holders", lambda *args: refusals.append(1))
    with closing(sqlite3.connect(holder.db_path)) as sibling:
        sibling.execute("BEGIN IMMEDIATE")
        holder.queue_token_counts("stuck", input_tokens=10)
        assert not store.usage.flush_usage(timeout=1)
        assert 1 < len(refusals) <= 3
        assert holder._token_queue and not holder._token_writer_busy
        assert not store.usage.flush_usage(timeout=0)
        sibling.rollback()

    def exhausted():
        raise RuntimeError("can't start new thread")

    with monkeypatch.context() as m:
        m.setattr(holder, "_start_token_writer_locked", exhausted)
        assert not store.usage.flush_usage()
    assert store.usage.flush_usage()
    assert store.sessions.get("stuck").input_tokens == 10


def test_unrelated_full_reads_and_same_child_metadata_skip_usage_backlog(backend, scope_a, monkeypatch):
    from tools.delegate_tool_sessions import stored_child_brief, stored_child_session

    store = backend.open(scope_a)
    holder = store.holder()
    store.sessions.create(NewSession("parent", "cli"))
    store.sessions.create(NewSession("child", "subagent", parent_session_id="parent", model_config={
        "_delegate_from": "parent", "_subagent_id": "sa-0-gated", "_delegate_goal": "task",
    }))
    entered, release = threading.Event(), threading.Event()
    apply = usage._update_token_counts_in_transaction

    def gate(*args, **kwargs):
        entered.set()
        assert release.wait(15)
        return apply(*args, **kwargs)

    monkeypatch.setattr(usage, "_update_token_counts_in_transaction", gate)
    holder.queue_token_counts("child", input_tokens=7)
    try:
        assert entered.wait(5)
        assert holder._lock.locked()
        for i in range(40):
            holder.queue_token_counts(f"busy-{i}", input_tokens=1)
        start = time.perf_counter()
        assert store.sessions.get("parent").session_id == "parent"
        assert time.perf_counter() - start < 1
        assert stored_child_session(store, "sa-0-gated", ["parent"]) == "child"
        assert stored_child_brief(store, "child") == ("task", None)
        assert time.perf_counter() - start < 1
        assert holder._lock.locked()
        assert not store.usage.flush_usage(timeout=0)
    finally:
        release.set()
    assert store.sessions.get("child").input_tokens == 7


def test_queue_capacity_refuses_excess_without_evicting_accepted_usage(backend, scope_a, monkeypatch):
    store = backend.open(scope_a)
    holder = store.holder()
    monkeypatch.setattr(holder, "_TOKEN_QUEUE_CAPACITY", 3)
    entered, release = _gate_writer(monkeypatch, holder)
    holder.queue_token_counts("a", input_tokens=1)
    try:
        assert entered.wait(5)
        holder.queue_token_counts("b", input_tokens=2)
        holder.queue_token_counts("a", input_tokens=3)
        with pytest.raises(sqlite3.OperationalError, match="accounting queue full"):
            holder.queue_token_counts("a", input_tokens=4)
    finally:
        release.set()
    assert store.usage.flush_usage()
    assert store.sessions.get("a").input_tokens == 4
    assert store.sessions.get("b").input_tokens == 2


def test_codex_producer_accounts_for_call_crossing_capacity(backend, scope_a, monkeypatch):
    from types import SimpleNamespace

    from agent.codex_runtime import _queue_token_counts

    store = backend.open(scope_a)
    holder = store.holder()
    agent = SimpleNamespace(_session_db=holder, persistence=store, _session_db_created=True,
                            session_id="charged", platform="cli")
    entered, release = _gate_writer(monkeypatch, holder)
    wait = holder._token_queue_cond.wait
    reached = threading.Event()

    def observe_wait(timeout):
        if threading.current_thread() is producer:
            reached.set()
        return wait(timeout)

    def submit():
        _queue_token_counts(agent, "accounting failed (%s): %s", counts=lambda: dict(
            input_tokens=3, api_call_count=1, model="paid", billing_provider="p", actual_cost_usd=0.25))
        reached.set()

    producer = threading.Thread(target=submit)
    monkeypatch.setattr(holder._token_queue_cond, "wait", observe_wait)
    holder.queue_token_counts("charged", input_tokens=1, api_call_count=1, model="initial", billing_provider="p")
    try:
        assert entered.wait(5)
        for _ in range(8191):
            holder.queue_token_counts("charged", input_tokens=1, api_call_count=1, model="initial", billing_provider="p")
        producer.start()
        assert reached.wait(5)
    finally:
        release.set()
    producer.join(5)
    assert not producer.is_alive()
    assert store.usage.flush_usage(20)
    row = store.sessions.get("charged")
    assert (row.input_tokens, row.api_call_count, row.actual_cost_usd) == (8195, 8193, 0.25)
    assert store.usage.recent_route("charged").route.model == "paid"


def test_stopped_caller_drain_persists_more_than_one_batch(backend, scope_a):
    store = backend.open(scope_a)
    holder = store.holder()
    holder._stop_token_writer()
    for i in range(40):
        holder._token_queue.append((f"left-{i}", {"input_tokens": i + 1}))
    assert store.usage.flush_usage()
    assert not holder._token_queue
    assert store.sessions.get("left-39").input_tokens == 40


def test_route_writes_never_overtake_unsettled_usage(backend, scope_a, monkeypatch):
    from persistence.sqlite.conversation._store.sessions import update_session_meta, update_session_model

    store = backend.open(scope_a)
    holder = store.holder()
    store.sessions.create(NewSession("owned", "cli", model="old"))
    store.sessions.create(NewSession("other", "cli", model="before"))
    entered, release = _gate_writer(monkeypatch, holder)
    flush = holder.flush_token_counts
    monkeypatch.setattr(holder, "flush_token_counts", lambda **kw: flush(timeout=0, **kw))
    holder.queue_token_counts("owned", input_tokens=7, model="initial", billing_provider="original", api_call_count=1)
    try:
        assert entered.wait(5)
        update_session_model(holder, "other", "changed")
        assert store.sessions.get("other").model == "changed"
        with pytest.raises(sqlite3.OperationalError, match="locked"):
            update_session_model(holder, "owned", "switch")
        with pytest.raises(sqlite3.OperationalError, match="locked"):
            update_session_meta(holder, "owned", "{}", model="switch")
        with pytest.raises(sqlite3.OperationalError, match="locked"):
            usage.update_session_billing_route(holder, "owned", provider="new", base_url="new")
    finally:
        release.set()
        monkeypatch.setattr(holder, "flush_token_counts", flush)
    assert store.sessions.get("owned").model == "initial"
    update_session_model(holder, "owned", "switch")
    assert store.sessions.get("owned").model == "switch"


def test_actual_only_delta_does_not_gain_model_attribution_in_a_run(backend, scope_a, monkeypatch):
    store = backend.open(scope_a)
    holder = store.holder()
    entered, release = _gate_writer(monkeypatch, holder)
    holder.queue_token_counts("gate", input_tokens=1)
    try:
        assert entered.wait(5)
        holder.queue_token_counts("charged", model="m", actual_cost_usd=2.5)
        holder.queue_token_counts("charged", model="m", input_tokens=3, actual_cost_usd=0.25)
    finally:
        release.set()
    assert store.usage.flush_usage()
    assert store.sessions.get("charged").actual_cost_usd == 2.75
    row = holder._read_one("SELECT actual_cost_usd FROM session_model_usage WHERE session_id=?", ("charged",))
    assert row[0] == 0.25


def test_rolled_back_partial_batch_replays_exactly_once(backend, scope_a, monkeypatch):
    store = backend.open(scope_a)
    holder = store.holder()
    entered, release = _gate_writer(monkeypatch, holder)
    apply = usage._update_token_counts_in_transaction
    failures = []

    def refuse_once(holder, conn, sid, **kw):
        apply(holder, conn, sid, **kw)
        if sid == "second" and not failures:
            failures.append(sid)
            raise sqlite3.OperationalError("database is locked")

    monkeypatch.setattr(usage, "_update_token_counts_in_transaction", refuse_once)
    monkeypatch.setattr(holder, "_WRITE_PATIENCE_S", 0)
    monkeypatch.setattr(_holder, "log_write_lock_holders", lambda *args: None)
    holder.queue_token_counts("gate", input_tokens=1)
    try:
        assert entered.wait(5)
        for sid in ("first", "second", "last"):
            holder.queue_token_counts(sid, input_tokens=3, api_call_count=1, source="cli")
        holder.queue_token_counts("first", absolute=True, input_tokens=100, api_call_count=5)
        holder.queue_token_counts("first", input_tokens=4, api_call_count=1)
    finally:
        release.set()
    assert store.usage.flush_usage()
    assert failures == ["second"]
    for sid, total, calls, attributed in [("first", 104, 6, 7), ("second", 3, 1, 3), ("last", 3, 1, 3)]:
        row = store.sessions.get(sid)
        assert (row.input_tokens, row.api_call_count) == (total, calls)
        assert holder._read_one("SELECT input_tokens FROM session_model_usage WHERE session_id=?", (sid,))[0] == attributed


def test_flush_waits_for_its_prefix_not_later_arrivals(backend, scope_a, monkeypatch):
    store = backend.open(scope_a)
    holder = store.holder()
    entered = [threading.Event(), threading.Event()]
    release = [threading.Event(), threading.Event()]
    apply = holder._apply_token_batch
    waiting = threading.Event()
    wait = holder._token_queue_cond.wait
    result = []

    def gate(batch):
        index = batch[0][1]["input_tokens"] - 1
        entered[index].set()
        assert release[index].wait(10)
        return apply(batch)

    def signal_wait(timeout):
        if threading.current_thread() is reader:
            waiting.set()
        return wait(timeout)

    reader = threading.Thread(target=lambda: result.append(store.usage.flush_usage()))
    monkeypatch.setattr(holder, "_apply_token_batch", gate)
    monkeypatch.setattr(holder._token_queue_cond, "wait", signal_wait)
    holder.queue_token_counts("active", input_tokens=1)
    try:
        assert entered[0].wait(5)
        reader.start()
        assert waiting.wait(5)
        holder.queue_token_counts("active", input_tokens=2)
        release[0].set()
        assert entered[1].wait(5)
        reader.join(1)
        assert result == [True]
        assert not store.usage.flush_usage(timeout=0)
        assert store.sessions.get("active", compact=True).input_tokens == 1
    finally:
        for event in release:
            event.set()
    assert store.sessions.get("active").input_tokens == 3
