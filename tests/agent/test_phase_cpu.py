import asyncio
from concurrent.futures import ThreadPoolExecutor
from threading import Barrier, Event, Thread
from time import thread_time_ns

import pytest

from tests.agent import test_codex_round_cpu

replay = test_codex_round_cpu.replay


def _burn(duration):
    until = thread_time_ns() + duration
    while thread_time_ns() < until:
        pass


def test_exclusive_totals_match_worker_cpu_and_retain_exited_threads():
    from agent import phase_cpu

    def work():
        start = thread_time_ns()
        with phase_cpu.phase("test.outer"):
            _burn(8_000_000)
            with phase_cpu.phase("test.inner"):
                _burn(13_000_000)
            _burn(4_000_000)
        return thread_time_ns() - start

    before = phase_cpu.snapshot()
    with ThreadPoolExecutor(max_workers=2) as workers:
        futures = [workers.submit(work) for _ in range(4)]
        measured = sum(f.result() for f in futures)
    after = phase_cpu.snapshot()
    assert not before.keys() & {"test.outer", "test.inner"}
    assert after["test.outer"]["count"] == after["test.inner"]["count"] == 4
    outer = after["test.outer"]["cpu_ns"]
    inner = after["test.inner"]["cpu_ns"]
    assert outer == pytest.approx(48_000_000, rel=0.05)
    assert inner == pytest.approx(52_000_000, rel=0.05)
    assert outer + inner == pytest.approx(measured, rel=0.05)


def test_live_read_is_coherent_during_retire_and_keeps_totals():
    from agent import phase_cpu

    sync = Barrier(3)

    def work():
        with phase_cpu.phase("test.concurrent"):
            _burn(500_000)
        sync.wait(timeout=3)
        for _ in range(99):
            with phase_cpu.phase("test.concurrent"):
                pass

    with ThreadPoolExecutor(max_workers=2) as workers:
        futures = [workers.submit(work) for _ in range(2)]
        sync.wait(timeout=3)
        previous = 2
        for _ in range(100):
            count = phase_cpu.snapshot()["test.concurrent"]["count"]
            assert previous <= count <= 200
            previous = count
        for future in futures:
            future.result(timeout=3)
    first = phase_cpu.snapshot()
    assert first["test.concurrent"]["count"] == 200
    first["test.concurrent"]["count"] = -1
    assert phase_cpu.snapshot()["test.concurrent"]["count"] == 200


def test_worker_gap_excludes_nested_work_and_retains_retirement_tail():
    from agent import phase_cpu

    label = "gateway.worker.pool.unscoped"

    def work():
        _burn(3_000_000)
        with phase_cpu.phase("test.gap.outer"):
            with phase_cpu.phase("test.gap.inner"):
                _burn(10_000_000)
        _burn(4_000_000)
        with phase_cpu.phase("test.gap.last"):
            _burn(5_000_000)
        _burn(3_000_000)

    before = phase_cpu.snapshot().get(label, {}).get("cpu_ns", 0)
    worker = Thread(target=work, name="ThreadPoolExecutor-42_private-lane")
    worker.start()
    worker.join(timeout=3)
    assert not worker.is_alive()
    after = phase_cpu.snapshot()
    assert "private-lane" not in repr(after)
    assert after[label]["cpu_ns"] - before == pytest.approx(10_000_000, abs=2_000_000)


def test_wait_is_wall_time_not_cpu_and_exception_is_counted():
    from agent import phase_cpu

    release = Event()

    def other_thread():
        assert release.wait(timeout=3)
        _burn(25_000_000)

    with ThreadPoolExecutor(max_workers=1) as workers:
        pending = workers.submit(other_thread)

        @phase_cpu.phase_function("test.wait")
        def fail(private):
            release.set()
            pending.result(timeout=3)
            raise ValueError(private)

        with pytest.raises(ValueError, match="synthetic-private-content"):
            fail("synthetic-private-content")
    result = phase_cpu.snapshot()
    assert "synthetic-private-content" not in repr(result)
    assert result["test.wait"]["count"] == 1
    assert result["test.wait"]["wall_ns"] >= 25_000_000
    assert result["test.wait"]["cpu_ns"] < 5_000_000


@pytest.mark.asyncio
async def test_async_phase_ignores_other_tasks_and_counts_handler_once():
    from agent import phase_cpu

    started = asyncio.Event()
    unblock = asyncio.Event()

    async def handler():
        _burn(4_000_000)
        started.set()
        await unblock.wait()
        with phase_cpu.phase("test.async_nested"):
            _burn(8_000_000)
        _burn(4_000_000)
        return 42

    task = asyncio.create_task(phase_cpu.async_phase("test.async", handler()))
    await started.wait()
    _burn(40_000_000)
    unblock.set()
    assert await task == 42
    result = phase_cpu.snapshot()
    assert result["test.async"]["count"] == 1
    assert result["test.async"]["cpu_ns"] == pytest.approx(8_000_000, abs=500_000)
    assert result["test.async"]["wall_ns"] >= 48_000_000
    assert result["test.async_nested"]["cpu_ns"] == pytest.approx(
        8_000_000, abs=500_000
    )


@pytest.mark.asyncio
async def test_async_phase_forwards_cancellation():
    from agent import phase_cpu

    started = asyncio.Event()
    unwound = asyncio.Event()

    async def handler():
        started.set()
        try:
            await asyncio.Future()
        finally:
            unwound.set()

    task = asyncio.create_task(phase_cpu.async_phase("test.cancel", handler()))
    await started.wait()
    task.cancel()
    with pytest.raises(asyncio.CancelledError):
        await task
    assert unwound.is_set()
    assert phase_cpu.snapshot()["test.cancel"]["count"] == 1


def test_retirement_is_not_delayed_by_a_retained_traceback():
    from agent import phase_cpu

    errors = []

    async def fail():
        raise ValueError("synthetic")

    def work():
        try:
            asyncio.run(phase_cpu.async_phase("test.retire_traceback", fail()))
        except ValueError as exc:
            errors.append(exc)

    thread = Thread(target=work)
    thread.start()
    thread.join(timeout=3)
    assert not thread.is_alive()
    assert len(errors) == 1 and errors[0].__traceback__ is not None
    assert phase_cpu.snapshot()["test.retire_traceback"]["count"] == 1
    with phase_cpu._REGISTRY_LOCK:
        assert not any("test.retire_traceback" in totals for totals in phase_cpu._LIVE.values())


def test_round_assembly_and_durable_append_charge_production_scopes(replay):
    from agent.phase_cpu import snapshot

    agent, _, _ = replay
    rows = test_codex_round_cpu.history()
    before = snapshot()
    payload, _, _ = test_codex_round_cpu.request(agent, rows)
    assert payload["input"]
    assert agent._flush_messages_to_session_db(rows) is not False
    after = snapshot()
    assert set(after) >= {"model.request_assembly", "turn.post.persistence"}
    for name, count in (("model.request_assembly", 2), ("turn.post.persistence", 1)):
        assert after[name]["count"] - before.get(name, {}).get("count", 0) == count
        assert after[name]["cpu_ns"] > before.get(name, {}).get("cpu_ns", 0)
    assert "Check the modules." not in repr(after)
    for suffix in ("prepare", "history", "instructions", "injection", "sanitize", "tool_schema",
                   "estimate", "usage_anchor", "kwargs", "preflight", "middleware"):
        label = "model.request_assembly." + suffix
        assert after[label]["cpu_ns"] > before.get(label, {}).get("cpu_ns", 0)


@pytest.mark.asyncio
async def test_loop_checkpoint_subtracts_nested_steps_before_a_request_completes():
    from agent import phase_cpu

    started = asyncio.Event()
    release = asyncio.Event()
    loop = asyncio.get_running_loop()
    label = 'gateway.loop.between_phases'

    async def handler():
        with phase_cpu.phase('test.loop.inner'):
            _burn(4_000_000)
        _burn(6_000_000)
        started.set()
        await release.wait()
        _burn(3_000_000)

    phase_cpu.loop_checkpoint(loop)
    before = phase_cpu.snapshot().get(label, {}).get('cpu_ns', 0)
    task = asyncio.create_task(phase_cpu.async_phase('test.loop.handler', handler()))
    try:
        await started.wait()
        _burn(5_000_000)
        phase_cpu.loop_checkpoint(loop)
        first = phase_cpu.snapshot()[label]['cpu_ns']
        assert first - before == pytest.approx(5_000_000, abs=1_500_000)
    finally:
        release.set()
        await task
    phase_cpu.loop_checkpoint(loop)
    after = phase_cpu.snapshot()
    assert 0 <= after[label]['cpu_ns'] - first < 1_500_000
    assert after['test.loop.handler']['cpu_ns'] == pytest.approx(9_000_000, abs=1_000_000)
    assert after['test.loop.inner']['cpu_ns'] == pytest.approx(4_000_000, abs=500_000)


def test_round_records_prefix_bypass_reasons(replay):
    from agent.phase_cpu import snapshot

    agent, _, _ = replay
    rows = test_codex_round_cpu.history()[:11]
    before = snapshot()
    test_codex_round_cpu.request(agent, rows[:3])
    rows[0]["content"] = [{"type": "image_url", "image_url": {"url": "data:image/png;base64,YQ=="}}]
    test_codex_round_cpu.request(agent, rows)
    agent._codex_round_cache = None
    test_codex_round_cpu.request(agent, rows)
    after = snapshot()
    for suffix in ("history.bypass_short", "history.bypass_disabled", "replay.bypass_parts"):
        key = "request_cache." + suffix
        assert after[key]["count"] - before.get(key, {}).get("count", 0) == 1
