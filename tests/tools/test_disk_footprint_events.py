from __future__ import annotations

import os
import statistics
import subprocess
import threading
import time
from types import SimpleNamespace

import pytest

from tools import created_paths as cp
from tools import disk_footprint as df


@pytest.fixture
def lanes(tmp_path, monkeypatch):
    monkeypatch.setenv("HERMES_HOME", str(tmp_path / "state"))
    monkeypatch.setattr(df, "settings", df.Settings)
    df.reset()
    yield [SimpleNamespace(_inherited_conversation_id="fleet", _subagent_id=f"worker-{i}",
                           session_id=f"worker-{i}") for i in range(30)]
    df.join_lanes(5)
    df.reset()


@pytest.mark.parametrize("offline", [True, False])
def test_ledger_events_coalesce_across_lanes(lanes, monkeypatch, offline):
    cp.record(lanes[0], [{"path": f"/nonexistent/{'project-' * 10}/out-{i}"} for i in range(2100)], "terminal")
    probes = []
    workers = []
    start = threading.Thread.start

    def track(thread):
        if thread.name == "disk-footprint":
            workers.append(thread)
        start(thread)

    def run(script):
        probes.append((threading.get_ident(), len(script)))
        if offline:
            return 1, ""
        return 0, subprocess.check_output(["bash"], input=script, text=True)

    monkeypatch.setattr(threading.Thread, "start", track)
    monkeypatch.setattr(cp, "agent_run", lambda _: run)
    for step in range(90):
        agent = lanes[step % len(lanes)]
        cp.record(agent, [{"path": f"/nonexistent/more-{step}"}], "terminal")
        df.step_note(agent, now=1000.0 + step / 1.5)
        if workers:
            workers[-1].join(5)
            assert not workers[-1].is_alive()
    print("workers/min", len(workers), "max script", max(n for _, n in probes))
    assert all(ident != threading.get_ident() for ident, _ in probes)
    assert 1 <= len(workers) <= 5
    if offline:
        assert len(probes) == len(workers)
    else:
        assert len(workers) > 1
        assert len(df._CACHE["fleet"]["gone"]) >= 2160
    assert max(n for _, n in probes) < 128 * 1024

def test_delta_probes_only_changed_roots_and_finished_lane(lanes, tmp_path):
    first, second = lanes[:2]
    stable = tmp_path / "stable"
    stable.write_bytes(b"x")
    tree = tmp_path / "tree"
    nested = tree / "nested"
    nested.mkdir(parents=True)
    item = nested / "blob"
    item.write_bytes(b"initial")
    cp.record(first, [{"path": str(stable)}], "write_file")
    cp.record(second, [{"path": str(tree), "dir": True}], "terminal")
    scripts = []

    def run(script):
        scripts.append(script)
        return 0, subprocess.check_output(["bash"], input=script, text=True)

    def measure(now):
        scripts.clear()
        assert df.refresh(first, run, now=now)
        return df._CACHE["fleet"]["sizes"]

    def allocated(path):
        return int(subprocess.check_output(["du", "-sk", "--", path]).split()[0]) * 1024

    initial = measure(1)
    stamp = tree.stat().st_mtime_ns
    item.write_bytes(b"x" * 65536)
    cp.record(second, [{"path": str(item), "size": 65536}], "write_file")
    grown = measure(20)
    assert tree.stat().st_mtime_ns == stamp
    assert grown[str(tree)] == allocated(tree) > initial[str(tree)]
    assert not any(str(stable) in script for script in scripts)
    assert grown[str(stable)] == allocated(stable)
    cp.mark_finished(first)
    assert measure(40) == grown
    assert any(str(stable) in script for script in scripts)
    assert not any(str(tree) in script or "du -sk" in script for script in scripts)
    mtime = stable.stat().st_mtime_ns
    replacement = tmp_path / "replacement"
    replacement.write_bytes(b"y" * 32768)
    os.utime(replacement, ns=(mtime, mtime))
    replacement.replace(stable)
    cp.record(first, [{"path": str(stable), "size": 32768}], "write_file")
    replaced = measure(60)
    assert replaced[str(stable)] == allocated(stable) > initial[str(stable)]
    assert initial[str(stable)] == grown[str(stable)]
    stable.unlink()
    cp.record(first, [{"path": str(stable), "size": 32769}], "write_file")
    assert str(stable) not in measure(80)
    assert df._CACHE["fleet"]["gone"] == {str(stable)}


def test_append_costs_less_worker_cpu_than_full_probe(lanes, tmp_path):
    root = tmp_path / "live"
    root.mkdir()
    for i, agent in enumerate(lanes):
        p = root / str(i)
        p.write_bytes(b"x" * (i + 1))
        cp.record(agent, [{"path": str(p)}] + [
            {"path": f"/nonexistent/worker-{i}/build/output-{n}"} for n in range(70)
        ], "terminal")
    agent = lanes[0]
    calls = []

    def run(script):
        calls.append(len(script))
        return 0, subprocess.check_output(["bash"], input=script, text=True)

    def measure(now):
        calls.clear()
        start = time.thread_time_ns()
        assert df.refresh(agent, run, now=now)
        elapsed = (time.thread_time_ns() - start) / 1e6
        return elapsed, sum(calls), df._CACHE["fleet"]

    cold, delta = [], []
    for i in range(3):
        df.reset()
        initial, initial_bytes, cache = measure(100)
        cold.append(initial)
        path = f"/nonexistent/added-{i}"
        cp.record(agent, [{"path": path}], "terminal")
        elapsed, delta_bytes, updated = measure(120)
        delta.append(elapsed)
        assert updated["sizes"] == cache["sizes"] and len(cache["sizes"]) == len(lanes)
        assert updated["gone"] == cache["gone"] | {path}
        assert len(cache["gone"]) == 2100 + i
        assert updated["regen"] == cache["regen"] == {}
    print("thread CPU ms cold/delta", statistics.median(cold), statistics.median(delta),
          "script bytes", initial_bytes, delta_bytes)
    assert delta_bytes < initial_bytes / 10
    assert statistics.median(delta) < statistics.median(cold) * 0.75


def test_incomplete_batch_preserves_whole_previous_measurement(lanes, tmp_path):
    agent = lanes[0]
    path = tmp_path / "item"
    path.write_bytes(b"ok")
    cp.record(agent, [{"path": str(path)}], "terminal")

    def run(script):
        return 0, subprocess.check_output(["bash"], input=script, text=True)

    assert df.refresh(agent, run, now=1)
    old = df._CACHE["fleet"]
    cp.record(agent, [{"path": f"/nonexistent/{i}"} for i in range(300)], "terminal")
    calls = []

    def truncated(script):
        calls.append(script)
        code, output = run(script)
        if len(calls) > 1:
            return code, output[-5:]
        return code, output

    assert not df.refresh(agent, truncated, now=30)
    assert len(calls) >= 2
    assert df._CACHE["fleet"] is old
    assert df.refresh(agent, run, now=100)
    assert len(df._CACHE["fleet"]["gone"]) == 300


@pytest.mark.asyncio
async def test_idle_steps_do_not_poll_and_changed_inputs_run_off_loop(lanes, monkeypatch, tmp_path):
    agent = lanes[0]
    stable = tmp_path / "unchanged"
    stable.mkdir()
    cp.record(agent, [{"path": str(stable), "dir": True}], "terminal")
    touched = []
    scripts = []
    workers = []
    start = threading.Thread.start
    build = df._update_lanes

    def track(thread):
        if thread.name == "disk-footprint":
            workers.append(thread)
        start(thread)

    def record_build(*args):
        touched.append(threading.get_ident())
        return build(*args)

    def run(script):
        touched.append(threading.get_ident())
        scripts.append(script)
        return 0, subprocess.check_output(["bash"], input=script, text=True)

    def backend(_):
        touched.append(threading.get_ident())
        return run

    monkeypatch.setattr(threading.Thread, "start", track)
    monkeypatch.setattr(df, "_update_lanes", record_build)
    monkeypatch.setattr(cp, "agent_run", backend)

    def step(now):
        df.step_note(agent, now=now)
        workers[-1].join(5)
        assert not workers[-1].is_alive()
        df.join_lanes(5)

    step(1)
    step(1001)
    assert len(workers) == 1
    scripts.clear()
    cp.record(lanes[1], [{"path": str(tmp_path / "new")}], "write_file")
    step(1002)
    assert len(workers) == 2
    assert not any(str(stable) in script for script in scripts)
    assert touched and threading.get_ident() not in touched


def test_refresh_skips_cold_tombstones_and_reuses_unchanged_roots(lanes, monkeypatch):
    entries = cp.cold.compress([
        {"path": f"/work/{i}", "by": "worker-0", "exists": i % 2 == 0} for i in range(400)
    ], cp._may_ask)
    data = {"entries": entries}
    monkeypatch.setattr(cp, "_snapshot", lambda key: data)
    monkeypatch.setattr(cp, "_home", lambda run: "/home")
    probes = []

    def measure(run, paths, big, result):
        probes.extend(paths)
        result["sizes"].update(dict.fromkeys(paths, 4096))

    monkeypatch.setattr(df, "_measure", measure)
    assert df.refresh(lanes[0], object(), now=1)
    old = df._CACHE["fleet"]
    assert len(old["sizes"]) == 200
    probes.clear()
    reads, validations = [], []
    read, valid = cp.cold.read, cp._valid_path
    monkeypatch.setattr(cp.cold, "read", lambda row: reads.append(1) or read(row))
    monkeypatch.setattr(cp, "_valid_path", lambda path: validations.append(path) or valid(path))
    data = {**data, "names": {"worker-0": "renamed"}}
    assert df.refresh(lanes[0], object(), now=20)
    quiet = df._CACHE["fleet"]
    assert not probes and not reads and not validations
    assert quiet["sizes"] is old["sizes"] and quiet["fs"] is old["fs"]
    updated = cp.cold.copy_entries(entries)
    updated.append({"path": "/work/new"})
    data = {"entries": updated}
    assert df.refresh(lanes[0], object(), now=40)
    assert probes == validations == ["/work/new"]
    assert not reads
    assert df._CACHE["fleet"]["sizes"] == {**old["sizes"], "/work/new": 4096}
    assert len(old["sizes"]) == 200