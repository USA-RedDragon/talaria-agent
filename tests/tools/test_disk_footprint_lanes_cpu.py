"""Many subagents of one chat stepping while the chat's ledger grows: the lane sizes behind the disk footprint
note are shared by every agent of the chat and rebuilt off the step, at most once per interval."""

from __future__ import annotations

import statistics
import time
from types import SimpleNamespace

import pytest

from tools import created_paths as cp
from tools import disk_footprint as df

CHAT = "chat-big"
LANES = 60
ROWS = 20_000


def _agent(sub=None):
    return SimpleNamespace(session_id="S-" + CHAT, _inherited_conversation_id=CHAT, _subagent_id=sub,
                           _parent_subagent_id=None, _current_task_id="t-" + (sub or CHAT), _delegate_goal="")


def _ledger():
    tree = {f"sa-{i}": CHAT if i < 40 else f"sa-{i % 40}" for i in range(LANES)}
    entries = []
    for i in range(LANES):
        entries.append({"path": f"/work/sa-{i}", "dir": True, "by": f"sa-{i}", "size": 4096, "time": 1.0})
    n = 0
    while len(entries) < ROWS:
        sub = n % LANES
        nested = n % 3 == 0
        path = f"/work/sa-{sub}/f-{n}" if nested else f"/home/u/proj-{sub}/src/m{n}/file-{n}.rs"
        entries.append({"path": path, "by": f"sa-{sub}", "size": 1000 + n, "time": 2.0 + n})
        n += 1
    return {"chat": CHAT, "tree": tree, "names": {}, "entries": entries}


def _reference(data, me, cache):
    lane, totals = [], {}
    for entry in cp.uncovered_entries(data["entries"]):
        chain = cp._chain(data, entry, me)
        if me in chain:
            lane.append(entry)
        size = df._size(entry, cache)
        for owner in chain:
            totals[owner] = totals.get(owner, 0) + size
    return lane, totals


@pytest.fixture()
def chat(tmp_path, monkeypatch):
    monkeypatch.setenv("HERMES_HOME", str(tmp_path / "hermes"))
    monkeypatch.setattr(df, "settings", lambda: df.Settings(step_bytes=1 << 50, min_free_pct=0.0,
                                                            min_free_bytes=0, cache_s=10 ** 9))
    monkeypatch.setattr(cp, "agent_run", lambda agent: None)
    df.reset()
    box = {"data": _ledger()}
    monkeypatch.setattr(cp, "_snapshot", lambda key: box["data"])
    yield box
    df.join_lanes(10)
    df.reset()


def _grow(box, n):
    data = box["data"]
    sub = n % LANES
    row = {"path": f"/home/u/new-{sub}/out-{n}.bin", "by": f"sa-{sub}", "size": 7 * n, "time": 10 ** 6 + n}
    box["data"] = {**data, "entries": [*data["entries"], row]}


def test_sixty_streaming_lanes_share_one_rebuild_off_the_step(chat):
    agents = [_agent(f"sa-{i}") for i in range(LANES)] + [_agent()]
    for a in agents:
        df.step_note(a, now=0.0)
    df.join_lanes(10)
    minutes = 3
    steps = []
    cpu, t0 = time.process_time(), time.monotonic()
    n = 0
    for second in range(0, 60 * minutes, 10):
        for a in agents:
            _grow(chat, n)
            n += 1
            s = time.perf_counter()
            df.step_note(a, now=float(second))
            steps.append(time.perf_counter() - s)
    df.join_lanes(10)
    per_minute = (time.process_time() - cpu) / minutes
    print(f"cpu/min={per_minute:.3f}s steps={len(steps)} median={statistics.median(steps) * 1e3:.2f}ms "
          f"max={max(steps) * 1e3:.1f}ms wall={time.monotonic() - t0:.2f}s")
    assert per_minute <= 0.5, per_minute
    assert statistics.median(steps) <= 0.002, statistics.median(steps)

    df.step_note(agents[0], now=10 ** 6, kick=False)
    df.join_lanes(10)
    data, cache = chat["data"], df._CACHE.get(CHAT)
    for a in agents:
        me = cp.creator_id(a)
        lanes = df._lanes_of(CHAT, data, cache, now=10 ** 6)
        assert lanes.data is data
        ref_lane, ref_totals = _reference(data, me, cache)
        assert [e["path"] for e in lanes.lane(me)] == [e["path"] for e in ref_lane]
        assert lanes.total(me) == ref_totals.get(me, 0)
        for child, parent in data["tree"].items():
            if parent == me:
                assert lanes.total(child) == ref_totals.get(child, 0)


def test_a_stale_lane_summary_is_kept_until_the_interval_passes(chat):
    a = _agent("sa-1")
    df.step_note(a, now=0.0)
    df.join_lanes(10)
    first = df._SUMMARY[CHAT]
    _grow(chat, 1)
    df.step_note(a, now=1.0)
    df.join_lanes(10)
    assert df._SUMMARY[CHAT] is first
    df.step_note(a, now=1.0 + df.LANE_REBUILD_S)
    df.join_lanes(10)
    assert df._SUMMARY[CHAT] is not first and df._SUMMARY[CHAT].data is chat["data"]


def test_new_disk_sizes_rebuild_at_once(chat):
    a = _agent("sa-1")
    df.step_note(a, now=0.0)
    df.join_lanes(10)
    first = df._SUMMARY[CHAT]
    df._CACHE[CHAT] = {"at": 1.0, "sizes": {"/work/sa-1": 99 * 1024 ** 3}, "gone": set(), "fs": {}, "regen": {},
                       "home": ""}
    df.step_note(a, now=1.0)
    df.join_lanes(10)
    assert df._SUMMARY[CHAT] is not first and df._SUMMARY[CHAT].cache is df._CACHE[CHAT]