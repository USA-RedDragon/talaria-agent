import asyncio
import random
import threading
import time

import pytest

import tools.created_paths as cp

HOME = "/home/u"


def _row(path, by, i, **extra):
    return {"by": by, "source": "trace", "exact": True, "exists": True, "time": i, "path": path, **extra}


def _ledger(size):
    entries, i = [], 0
    while len(entries) < size:
        root = f"{HOME}/work/p{i}"
        entries.append(_row(root, "sa-1", i, dir=True))
        for a in range(4):
            entries.append(_row(f"{root}/d{a}", "sa-1", i, dir=True))
            for b in range(8):
                extra = {"exists": False, "deleted_by": "sa-1"} if b == 7 else {}
                entries.append(_row(f"{root}/d{a}/f{b}.o", ("sa-1", "sa-2")[b % 2], i, **extra))
        i += 1
    return {"chat": "chat", "entries": entries, "tree": {"sa-1": "chat", "sa-2": "chat"}, "names": {}}


def _index(data):
    return {e.get("path"): e for e in cp._all_entries(data) if e.get("exists", True)}


def _reference(wanted, index, data, me, home):
    eligible = {root for root in wanted
                if home and not cp._within(home, root) and cp._valid_path(root) and not cp.is_pseudo_path(root)}
    bulk = set()
    for e in cp._all_entries(data):
        path = e.get("path")
        if not cp._valid_path(path):
            continue
        ancestors = eligible.intersection(cp._ancestors(path))
        if not ancestors:
            continue
        if path in index and cp.in_lane(data, e, me):
            bulk.update(ancestors)
            bulk.add(path)
        else:
            bulk.update(ancestors.intersection(index))
    return [p for p in wanted if p not in bulk] + sorted(bulk, key=lambda p: (-p.count("/"), p)), bulk


def test_bulk_plan_of_5000_paths_in_a_20k_ledger_is_fast_and_keeps_the_loop_running():
    data = _ledger(20_000)
    index = _index(data)
    wanted = [e["path"] for e in data["entries"] if e["by"] == "sa-1" and e["exists"]][:5000]
    wanted.append(f"{HOME}/work")
    lags, out = [], {}

    def work():
        start = time.thread_time()
        out["plan"] = cp._bulk_plan(wanted, index, data, "sa-1", HOME)
        out["cpu"] = time.thread_time() - start

    async def main():
        thread = threading.Thread(target=work)
        thread.start()
        while thread.is_alive():
            start = time.perf_counter()
            await asyncio.sleep(0)
            lags.append(time.perf_counter() - start)
        thread.join()

    asyncio.run(main())
    planned, bulk = out["plan"]
    assert len(bulk) > 5000 and f"{HOME}/work" in bulk and planned[-1] == f"{HOME}/work"
    assert out["cpu"] < 0.5
    assert max(lags) < 0.05


def test_cold_bulk_plan_only_sorts_unindexed_descendants_of_disjoint_roots(monkeypatch):
    me = "chat"
    wanted = ["/srv/work/a0", "/opt/work/b0"]
    index = {p: _row(p, me, 0, dir=True) for p in wanted}
    unindexed = [_row(f"{root}{i}/out", me, i, exists=False)
                 for i in range(10_000) for root in ("/srv/work/a", "/opt/work/b")]
    live_keys = sorted(index)
    live_view = live_keys, [index[p] for p in live_keys], unindexed
    data = {"chat": me, "entries": [*index.values(), *unindexed], "tree": {}}
    sorted_sizes = []
    sort_rows = cp._sorted_path_rows

    def observe_sort(*args):
        keys, rows = sort_rows(*args)
        sorted_sizes.append(len(keys))
        return keys, rows

    monkeypatch.setattr(cp, "_sorted_path_rows", observe_sort)
    assert cp._bulk_plan(wanted, index, data, me, HOME, live_view=live_view) == _reference(wanted, index, data, me, HOME)
    assert sorted_sizes == [2]


@pytest.mark.parametrize("seed", range(40))
def test_bulk_plan_matches_the_reference(seed, monkeypatch):
    rnd = random.Random(seed)
    table = "proc /proc proc rw 0 0\ntmpfs /run/user tmpfs rw 0 0\n"
    monkeypatch.setattr(cp, "_mount_table", lambda: table)
    lanes = ["chat", "sa-1", "sa-2", "sa-3", "sa-4"]
    tree = {"sa-1": "chat", "sa-2": "sa-1", "sa-3": "chat", "sa-4": "sa-3"}
    names = ["a", "b", "c", "x y", "d.o", "0", "!"]
    roots = [HOME, "/srv", "/run/user/1000", "/proc/1", "/opt"]

    def path():
        depth = rnd.randint(0, 4)
        return "/".join([rnd.choice(roots), *(rnd.choice(names) for _ in range(depth))])

    entries = []
    for i in range(rnd.randint(1, 120)):
        e = _row(path(), rnd.choice(lanes), i, dir=rnd.random() < 0.4)
        if rnd.random() < 0.2:
            e["exists"] = False
        if rnd.random() < 0.15:
            e["covered"] = [_row(path(), rnd.choice(lanes), i, exists=rnd.random() < 0.8)
                            for _ in range(rnd.randint(1, 3))]
        entries.append(e)
    edges = [
        _row("/srv/a", "sa-1", 1, dir=True),
        _row("/srv/a/b", "sa-2", 2, dir=True),
        _row("/srv/a/b/c", "sa-3", 3, exists=False),
        _row("/srv/a/b/c", "sa-4", 4),
        _row("/srv/a/b//legacy/", "sa-1", 5),
        _row("/srv/a/b/./raw", "sa-3", 6),
        _row("/srv/a/bad", "chat", 7),
        _row("/srv/a0/neighbor", "chat", 8),
        _row("/srv/a/b/invalid\n", "chat", 9),
        _row("//host/file", "sa-1", 10),
        _row("///host/file", "chat", 11),
    ]
    entries.extend(rnd.sample(edges, len(edges)))
    entries.append({"path": "relative/x", "by": "chat"})
    entries.append({"by": "chat"})
    data = {"chat": "chat", "entries": entries, "tree": tree, "names": {}}
    index = _index(data)
    known = [e.get("path") for e in cp._all_entries(data) if isinstance(e.get("path"), str)]
    pool = known + [path() for _ in range(20)] + ["/", "relative/x", "/etc", HOME + "/a"]
    wanted = list(dict.fromkeys(["//", "/srv/a", "/srv/a/b", *rnd.sample(pool, rnd.randint(1, len(pool)))]))
    live_paths = sorted(index, key=str)
    live_view = ([str(p) for p in live_paths], [index[p] for p in live_paths],
                 [e for e in cp._all_entries(data) if index.get(e.get("path")) is not e])
    for me in lanes:
        for home in (HOME, "", "relative-home"):
            expected = _reference(wanted, index, data, me, home)
            assert cp._bulk_plan(wanted, index, data, me, home) == expected
            assert cp._bulk_plan(wanted, index, data, me, home, live_view=live_view) == expected
