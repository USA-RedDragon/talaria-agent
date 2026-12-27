from __future__ import annotations

import re
import statistics
import threading
import time
from random import Random
from types import SimpleNamespace

from tools import created_paths as cp
from tools import disk_footprint as df


def _ledger():
    tree = {f"lane-{i}": "root" if i < 40 else f"lane-{i - 40}" for i in range(60)}
    entries = [{"path": f"/work/out-{i}", "dir": True, "by": f"lane-{i % 60}", "size": 500} for i in range(2000)]
    for i in range(18_000):
        root = f"/work/out-{i % 2000}" if i % 3 == 0 else f"/work/source-{i % 60}"
        entries.append({"path": f"{root}/link-{i}/f", "by": f"lane-{i % 60}", "size": 5})
    return {"chat": "root", "tree": tree, "entries": entries}


def _build(data, now, cache=None):
    df._lanes_of("root", data, cache, now)
    df.join_lanes(10)
    hit = df._SUMMARY["root"]
    assert hit.data is data and hit.cache is cache
    return hit


def _append(data, label):
    row = {"path": f"/other/{label}", "by": "lane-53", "size": 17}
    return {**data, "entries": [*data["entries"], row]}


def test_small_revision_on_dense_ledger_only_checks_changed_coverage():
    df.reset()
    data = _ledger()
    _build(data, 0)
    calls = 0

    def profile(frame, event, arg):
        nonlocal calls
        if event == "call" and frame.f_globals is vars(cp) and frame.f_code.co_name == "covered":
            calls += 1

    previous = threading.getprofile()
    threading.setprofile(profile)
    try:
        build = _build(_append(data, "profiled"), 60)
    finally:
        threading.setprofile(previous)
        df.reset()
    assert build.entries[-1]["path"] == "/other/profiled"
    print(f"coverage calls, append: {calls}")
    assert calls == 1


def test_small_revision_on_dense_ledger_costs_less_cpu_than_cold_build(monkeypatch):
    original = df._build
    times = []

    def timed(*args, **kwargs):
        start = time.thread_time_ns()
        result = original(*args, **kwargs)
        times.append(time.thread_time_ns() - start)
        return result

    monkeypatch.setattr(df, "_build", timed)
    try:
        for i in range(5):
            df.reset()
            data = _append(_ledger(), f"cold-{i}")
            _build(data, 0)
            _build(_append(data, f"delta-{i}"), 60)
        assert len(times) == 10
        cold_ns, delta_ns = statistics.median(times[::2]), statistics.median(times[1::2])
    finally:
        df.reset()
    print(f"threaded footprint build CPU: cold={cold_ns / 1e6:.3f} ms, append={delta_ns / 1e6:.3f} ms")
    assert delta_ns < cold_ns * 0.75


def test_new_measurement_does_not_rebuild_an_unchanged_ledger(monkeypatch):
    df.reset()
    data = _ledger()
    try:
        first = _build(data, 0)
        builds = []
        original = df._build

        def observe(*args, **kwargs):
            builds.append(True)
            return original(*args, **kwargs)

        monkeypatch.setattr(df, "_build", observe)
        assert _build(data, 120) is first
        cache = {"sizes": {"/work/out-0": 999, "/work/out-1": 700}, "gone": {"/work/out-1"}}
        second = _build(data, 121, cache)
        assert second.entries == first.entries
        assert second.total("root") == first.total("root") + 499 - 500
        assert not builds
    finally:
        df.reset()


def test_drop_from_persisted_revision_reveals_only_its_descendants(tmp_path, monkeypatch):
    monkeypatch.setenv("HERMES_HOME", str(tmp_path / "hermes"))
    df.reset()
    try:
        root = SimpleNamespace(session_id="root")
        author = SimpleNamespace(session_id="root", _subagent_id="child")
        directory = "/synthetic/dir"
        child, sibling = f"{directory}/file", f"{directory}-sibling/file"
        cp.record(root, [{"path": directory, "dir": True, "size": 100}], "write_file")
        cp.record(author, [{"path": child, "size": 7}, {"path": sibling, "size": 5}], "write_file")
        first = _build(cp._snapshot("root"), 0)
        assert [(e["path"], e["size"]) for e in first.entries] == [(directory, 100), (sibling, 5)]
        assert first.total("root") == 105 and first.total("child") == 5
        with cp._editing("root") as edit:
            edit.drops.add((directory, first.entries[0]["time"]))
        latest = _build(cp._snapshot("root"), 60)
        assert [(e["path"], e["size"]) for e in latest.entries] == [(child, 7), (sibling, 5)]
        assert latest.total("root") == latest.total("child") == 12
        assert first.total("root") == 105
    finally:
        df.reset()


def _reference(data, cache):
    live = [row for row in data["entries"] if isinstance(row, dict) and row.get("exists", True)]
    paths = [p if isinstance(p := row.get("path"), str) else None for row in live]
    parents = {}
    for path in paths:
        if path is not None:
            parents.setdefault(path.rstrip("/"), set()).add(path)

    def covered(path):
        if path is not None:
            for slash in re.finditer("/", path):
                matches = parents.get(path[:slash.start()])
                if matches and (len(matches) > 1 or path not in matches):
                    return True
        return False

    entries = [row for row, path in zip(live, paths) if not covered(path)]
    members, sums = {}, {}
    for i, row in enumerate(entries):
        size = df._size(row, cache)
        for owner in cp._chain(data, row, "root"):
            members.setdefault(owner, []).append(i)
            sums[owner] = sums.get(owner, 0) + size
    return entries, members, sums


def test_coverage_and_totals_match_legacy_across_random_revisions():
    paths = ["/base", "/base/", "/base///", "/base/a", "/base/a/", "/base/a/b", "/base-sibling",
             "/base-sibling/c", "/base/link -> sibling", "/base/link -> sibling/../../other", "/BASE/a",
             "/base/é", "/base/é/δ", "/base//a", "relative", "relative/x", "//base/a", "/", "///", "", None]
    df.reset()
    try:
        for seed in range(8):
            df.reset()
            rng = Random(seed)
            data = {"chat": "root", "tree": {"lane-1": "root", "lane-2": "lane-1"}, "entries": []}
            for revision in range(100):
                entries = list(data["entries"])
                if entries and rng.random() < 0.6:
                    i = rng.randrange(len(entries))
                    if rng.random() < 0.5:
                        entries.pop(i)
                    else:
                        entries[i] = {**entries[i], "exists": not entries[i].get("exists", True)}
                else:
                    entries.insert(rng.randrange(len(entries) + 1), {"path": rng.choice(paths),
                                   "by": rng.choice(["root", "lane-1", "lane-2"]), "size": rng.randrange(100)})
                data = {**data, "entries": entries}
                if revision % 9 == 0:
                    data["tree"] = {"lane-1": "root", "lane-2": rng.choice(["root", "lane-1"])}
                cache = {"sizes": {rng.choice(paths): rng.randrange(1000)}, "gone": {rng.choice(paths)}}
                expected, members, sums = _reference(data, cache)
                lanes = _build(data, revision * 61, cache)
                assert cp.uncovered_entries(entries) == expected
                assert list(lanes.entries) == expected
                assert lanes.members == members
                assert lanes.sums == sums
    finally:
        df.reset()
