"""CPU a hub RPC's executor work uses is charged to its method, so a burst dump or the 5-minute profile line names
it even after the worker thread has gone back to idle; a burst dump also names who holds a SQLite writer mutex."""

import asyncio
import threading
import time

from gateway import cpu_sampler, rpc_latency
from persistence.sqlite._holder import StoreHolder


def _burn(seconds):
    end = time.thread_time() + seconds
    x = 0
    while time.thread_time() < end:
        x += 1
    return x


async def _rpc(method, seconds):
    with rpc_latency.observe(method, {"secret": "never shown"}):
        return await asyncio.to_thread(_burn, seconds)


def _run_rpcs(*calls):
    async def main():
        rpc_latency.install_executor(asyncio.get_running_loop())
        for method, seconds in calls:
            await _rpc(method, seconds)
    asyncio.run(main())


def test_an_rpc_handlers_executor_cpu_shows_in_the_profile_line(tmp_path):
    rpc_latency.drain_executor_cpu()
    sampler = cpu_sampler.CpuSampler()
    _run_rpcs(("fake.burn", 0.15), ("fake.burn", 0.05), ("fake.light", 0.01))
    sampler.sample()
    line = sampler.write_report(tmp_path / "cpu-profile.txt", window_s=300)
    assert "never shown" not in line
    assert "rpc_cpu=" in line
    entry = next(part for part in line.split() if part.startswith("fake.burn="))
    count, total, peak = entry.split("=", 1)[1].split("/")
    assert count == "2"
    assert 0.18 <= float(total.removesuffix("s")) < 0.5
    assert 0.14 <= float(peak.removesuffix("s")) < 0.4
    assert line.index("fake.burn=") < line.index("fake.light=")
    sampler.reset()
    assert "fake.burn" not in sampler.write_report(tmp_path / "cpu-profile.txt", window_s=300)


def test_an_rpc_handlers_executor_cpu_shows_in_a_burst_dump(tmp_path):
    rpc_latency.drain_executor_cpu()
    sampler = cpu_sampler.CpuSampler()
    since = time.monotonic()
    _run_rpcs(("fake.burst", 0.1))
    sampler.sample()
    summary = sampler.write_burst(tmp_path, "session.transcript", 2.0, since, time.monotonic())
    text = next(tmp_path.glob("cpu-burst-*.txt")).read_text()
    assert "fake.burst" in summary
    assert "rpc executor cpu" in text and "fake.burst" in text
    assert "never shown" not in text


def test_executor_work_outside_an_rpc_is_not_charged():
    rpc_latency.drain_executor_cpu()

    async def main():
        rpc_latency.install_executor(asyncio.get_running_loop())
        await asyncio.to_thread(_burn, 0.02)
    asyncio.run(main())
    assert rpc_latency.drain_executor_cpu() == {}


def test_the_method_table_is_bounded():
    rpc_latency.drain_executor_cpu()
    for i in range(rpc_latency.EXECUTOR_CPU_METHODS + 50):
        rpc_latency.charge_executor_cpu(f"m{i}", 1000)
    table = rpc_latency.drain_executor_cpu()
    assert len(table) == rpc_latency.EXECUTOR_CPU_METHODS + 1
    assert table["other"][0] == 50


def test_a_held_writer_lock_shows_its_owner_in_a_burst_dump(tmp_path):
    db = StoreHolder(tmp_path / "state.db")
    held, release = threading.Event(), threading.Event()

    def slow_write(conn):
        held.set()
        release.wait(5)

    t = threading.Thread(target=lambda: db._execute_write(slow_write), name="holder-turn_3", daemon=True)
    t.start()
    try:
        assert held.wait(5)
        time.sleep(0.05)
        sampler = cpu_sampler.CpuSampler()
        now = time.monotonic()
        sampler.write_burst(tmp_path / "stalls", "session.list", 2.0, now - 2, now)
        text = next((tmp_path / "stalls").glob("cpu-burst-*.txt")).read_text()
    finally:
        release.set()
        t.join(5)
        db.close()
    line = next(line for line in text.splitlines() if "holder-turn_3" in line)
    assert "state.db" in line and "slow_write" in line
    held_for = float(line.split("held ", 1)[1].split("s", 1)[0])
    assert 0.04 <= held_for < 5
