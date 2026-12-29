"""The gateway loop's lag monitor: stalls are counted, and a stall over 1 s leaves a dump naming what blocked."""

import asyncio
import time

import pytest

from gateway import cpu_sampler, loop_lag


def blocking_function_for_the_loop(seconds):
    end = time.monotonic() + seconds
    x = 0
    while time.monotonic() < end:
        x += 1


def sleeping_function_for_the_loop(seconds):
    time.sleep(seconds)


@pytest.fixture
def fresh(monkeypatch):
    monkeypatch.setattr(cpu_sampler, "_thread", None)
    monkeypatch.setattr(loop_lag, "monitor", None)
    cpu_sampler._bursts.clear()
    cpu_sampler._stalls.clear()
    yield
    cpu_sampler.stop()
    cpu_sampler._stalls.clear()


async def _run_blocked(logs, blocker, seconds):
    assert cpu_sampler.start(logs, sample_s=0.05, report_s=3600)
    monitor = loop_lag.start(asyncio.get_running_loop())
    await asyncio.sleep(0.4)
    blocker(seconds)
    await asyncio.sleep(0.4)
    deadline = time.monotonic() + 5
    while time.monotonic() < deadline and not list((logs / "stalls").glob("cpu-burst-*.txt")):
        await asyncio.sleep(0.05)
    monitor.stop()
    return monitor


@pytest.mark.parametrize("blocker", [blocking_function_for_the_loop, sleeping_function_for_the_loop])
def test_a_blocked_loop_is_counted_and_dumped(tmp_path, fresh, blocker):
    monitor = asyncio.run(_run_blocked(tmp_path, blocker, 1.5))
    snap = monitor.snapshot()
    assert snap["stalls_over_1s"] == 1
    assert snap["stalls_over_250ms"] >= 1
    assert 1.3 < snap["max_seconds"] < 2.5
    dumps = list((tmp_path / "stalls").glob("cpu-burst-*.txt"))
    assert len(dumps) == 1
    text = dumps[0].read_text()
    assert "event loop stall" in text
    assert blocker.__name__ in text
    if blocker is blocking_function_for_the_loop:
        assert "MainThread" in text


def test_the_minute_window_reports_max_and_p99_and_logs_only_a_long_stall(tmp_path, caplog):
    monitor = loop_lag.LoopLagMonitor(window_s=60.0)
    for i in range(200):
        monitor.record(0.01, 100.0 + i * 0.1)
    monitor.record(0.4, 120.0)
    monitor.close_window(121.0)
    with caplog.at_level("WARNING", logger=loop_lag.logger.name):
        monitor.flush(tmp_path)
    assert "event loop stalled" not in caplog.text
    history = (tmp_path / "loop-lag-history.txt").read_text().splitlines()
    assert len(history) == 1 and "max=0.400s" in history[0] and "p99=0.010s" in history[0]
    assert "over_250ms=1 over_1s=0" in history[0]
    monitor.record(1.2, 130.0)
    monitor.close_window(131.0)
    with caplog.at_level("WARNING", logger=loop_lag.logger.name):
        monitor.flush(tmp_path)
    assert caplog.text.count("event loop stalled") == 1
    prom = (tmp_path / "loop-lag.txt").read_text()
    assert "gateway_loop_lag_stalls_over_1s_total 1\n" in prom
    assert "gateway_loop_lag_stalls_over_250ms_total 2\n" in prom


def test_dumps_are_rate_limited_to_one_per_burst_gap(tmp_path, fresh):
    async def scenario():
        assert cpu_sampler.start(tmp_path, sample_s=0.05, report_s=3600)
        monitor = loop_lag.start(asyncio.get_running_loop())
        await asyncio.sleep(0.3)
        for _ in range(2):
            blocking_function_for_the_loop(1.2)
            await asyncio.sleep(0.5)
        await asyncio.sleep(0.5)
        monitor.stop()
        return monitor

    monitor = asyncio.run(scenario())
    assert monitor.snapshot()["stalls_over_1s"] == 2
    assert len(list((tmp_path / "stalls").glob("cpu-burst-*.txt"))) == 1


def test_the_monitor_alone_costs_under_a_millisecond_of_cpu_per_second(fresh):
    """One ``call_later`` per 100 ms: charge the monitor's own callback and the loop's cost of an identical bare timer."""
    async def scenario():
        monitor = loop_lag.LoopLagMonitor()
        spent = [0.0]
        tick = monitor._tick

        def timed():
            before = time.thread_time()
            tick()
            spent[0] += time.thread_time() - before

        monitor._tick = timed
        monitor.begin(asyncio.get_running_loop())
        await asyncio.sleep(0.3)
        spent[0] = 0.0
        before = time.thread_time()
        start = time.monotonic()
        await asyncio.sleep(6.0)
        elapsed = time.monotonic() - start
        total = (time.thread_time() - before) / elapsed
        monitor.stop()
        return spent[0] / elapsed, total, monitor.total_ticks

    own, total, ticks = asyncio.run(scenario())
    assert ticks > 50
    assert own < 0.0005, f"callback {own * 1000:.3f} ms of CPU per second"
    assert total < 0.002, f"loop wakes included {total * 1000:.3f} ms of CPU per second"


def test_callback_probe_does_not_inspect_user_callable_properties():
    from types import MethodType

    class Target:
        def __call__(self, receiver):
            pass

        def __getattr__(self, name):
            raise AssertionError(name)

    assert loop_lag._callback_phase(MethodType(Target(), object())) is None


@pytest.mark.asyncio
async def test_callback_cpu_is_opt_in_exclusive_and_bounded(monkeypatch):
    import anyio
    from agent.phase_cpu import phase, snapshot

    loop = asyncio.get_running_loop()
    original = asyncio.Handle._run
    monitor = loop_lag.LoopLagMonitor(interval=0.01)
    monkeypatch.delenv("TALARIA_LOOP_CPU_CALLBACKS", raising=False)
    monitor.begin(loop)
    try:
        assert asyncio.Handle._run is original
    finally:
        monitor.stop()

    async def child():
        with phase("test.callback.nested"):
            blocking_function_for_the_loop(0.015)
        await asyncio.sleep(0.025)

    monkeypatch.setenv("TALARIA_LOOP_CPU_CALLBACKS", "1")
    before = snapshot()
    monitor.begin(loop)
    try:
        async with anyio.create_task_group() as group:
            group.start_soon(child, name="private-task-name")
        assert monitor.total_ticks
    finally:
        monitor.stop()
    assert asyncio.Handle._run is original
    after = snapshot()
    label = "gateway.loop.anyio"
    assert after.get(label, {}).get("count", 0) >= before.get(label, {}).get("count", 0) + 2
    assert after[label]["cpu_ns"] - before.get(label, {}).get("cpu_ns", 0) < 10_000_000
    assert after["test.callback.nested"]["cpu_ns"] > 0
    assert after["gateway.loop.between_phases"]["count"] > before.get("gateway.loop.between_phases", {}).get("count", 0)
    assert "private-task-name" not in repr(after)
