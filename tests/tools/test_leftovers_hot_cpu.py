import itertools
import json
import posixpath
import random
import threading
import time
from types import SimpleNamespace

import pytest

import tools.created_paths as cp
from tools.created_paths import cache_paths, command_text

CHAT = "chat"
HOME = "/home/u"
LANES = 60


@pytest.fixture
def store(tmp_path, monkeypatch):
    monkeypatch.setenv("HERMES_HOME", str(tmp_path / "hermes"))
    tick = itertools.count(10_000)
    monkeypatch.setattr(cp.time, "time", lambda: next(tick))
    monkeypatch.setattr(cp, "_running_subagents", set)
    for memo in (cp._LOADED, cp._FOLDS, cp._RETIRE_MEMO, cp._KNOWN_CACHE_ROOTS, cp._CACHED_ROWS, cp._FOREIGN):
        memo.clear()
    yield tmp_path
    for memo in (cp._LOADED, cp._FOLDS, cp._RETIRE_MEMO, cp._KNOWN_CACHE_ROOTS, cp._CACHED_ROWS, cp._FOREIGN):
        memo.clear()


def _lanes(rng, n=LANES):
    ids = [f"sa-{i}" for i in range(n)]
    tree = {}
    for i, sid in enumerate(ids):
        tree[sid] = CHAT if i < 6 else ids[rng.randrange(i)]
    tree.pop(ids[7], None)
    return ids, tree


def _seed(rng, n=20_000, chat=CHAT):
    ids, tree = _lanes(rng)
    owners = [CHAT, *ids, "ghost"]
    entries, i = [], 0
    while len(entries) < n:
        by = rng.choice(owners)
        kind = rng.random()
        base = {"by": by, "uid": 1000, "sudo": False, "exact": True, "exists": True, "time": i, "checked": i,
                "tool": "terminal", "source": "trace", "command": f"make -C {HOME}/w/{i} all && echo {i}"}
        if kind < 0.25:
            root = f"{HOME}/w/{by}/d{i}"
            entries.append({**base, "path": root, "dir": True, "size": 10})
            for j in range(rng.randrange(1, 4)):
                entries.append({**base, "path": f"{root}/f{j}", "dir": False, "size": j, "time": i + j / 10})
        elif kind < 0.35:
            entries.append({**base, "path": f"{HOME}/gc{i % 7}/obj{i}", "size": 2,
                            "command": f"GOCACHE={HOME}/gc{i % 7} go build ./... # {i}"})
        elif kind < 0.45:
            entries.append({**base, "path": f"{HOME}/gone/{i}", "size": 0, "exists": False, "deleted_by": by})
        elif kind < 0.55:
            entries.append({**base, "path": f"{HOME}/w/{by}/kept{i}", "size": 4, "source": "file_tool",
                            "tool": "write_file", "command": "",
                            "decision": {"action": "keep", "reason": "the work product", "by": by, "time": i}})
        else:
            entries.append({**base, "path": f"{HOME}/w/{by}/x{i}/out.bin", "size": 3,
                            "source": rng.choice(("trace", "file_tool", "command"))})
        i += 1
    data = {"chat": chat, "entries": entries, "tree": tree, "names": {s: f"lane {s}" for s in ids}, "home": HOME}
    path = cp._file(chat)
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(data), encoding="utf-8")
    return ids, tree


def _agent(by, tree=None):
    return SimpleNamespace(session_id=CHAT, _subagent_id=None if by == CHAT else by, _delegate_goal=by,
                           _parent_subagent_id=(tree or {}).get(by) if by != CHAT else None, _current_task_id=None)


class _Backend:
    def __init__(self, missing=()):
        self.missing = set(missing)
        self.stats = 0

    def stat(self, run, paths):
        self.stats += 1
        return {p: {"dir": False, "size": 1} for p in dict.fromkeys(paths) if cp._valid_path(p) and p not in self.missing}

    def run(self, script):
        if script.startswith('printf %s "$HOME"'):
            return 0, HOME
        return 0, "GONE\n"


@pytest.fixture
def backend(monkeypatch):
    b = _Backend()
    monkeypatch.setattr(cp, "agent_run", lambda agent: b.run)
    monkeypatch.setattr(cp, "stat_paths", b.stat)
    monkeypatch.setattr(cp, "backend_cache_env", lambda run: {"HOME": HOME})
    monkeypatch.setattr(cp, "discover_caches", lambda *a, **k: set())
    monkeypatch.setattr(cp, "_scan_inner", lambda run, folder: None)
    monkeypatch.setattr(cp, "_owned_roots", lambda agent, home: {})
    monkeypatch.setattr(cp, "_bulk_device_check", lambda session: None)
    monkeypatch.setattr(cp, "_delete_path", lambda run, session, path: (0, "GONE", "rm -rf"))
    monkeypatch.setattr(cp, "_bulk_unlink", lambda run, items: {p for p, _ in items})
    return b


def _count(monkeypatch, module, name):
    seen = []
    real = getattr(module, name)
    here = threading.get_ident()

    def wrapped(*a, **kw):
        if threading.get_ident() == here:
            seen.append(a)
        return real(*a, **kw)

    monkeypatch.setattr(module, name, wrapped)
    return seen


def _cpu(fn):
    start = time.thread_time()
    out = fn()
    return out, time.thread_time() - start


def _naive_lane(data, e, me):
    chain, seen, by = [], set(), str(e.get("by") or "")
    tree = data.get("tree") or {}
    while by and by not in seen:
        chain.append(by)
        seen.add(by)
        by = tree.get(by, "")
    if chain and me == str(data.get("chat") or "") and me not in chain:
        chain.append(me)
    return me in chain


def test_settle_gone_walks_each_creator_once_per_ledger(store, backend, monkeypatch):
    rng = random.Random(1)
    _seed(rng)
    data = cp._snapshot(CHAT)
    live = [e["path"] for e in cp._all_entries(data) if e.get("exists", True)]
    backend.missing = set(rng.sample(live, 300))
    walks = _count(monkeypatch, cp, "lineage")
    clones = _count(monkeypatch, cp, "_clone_json")
    _, spent = _cpu(lambda: cp.settle_gone(_agent(CHAT)))
    assert len(walks) <= 2 * (LANES + 2)
    assert len(clones) <= 10
    walks.clear()
    cp.settle_gone(_agent(CHAT))
    assert len(walks) <= LANES + 2
    assert spent < 1.0


def test_settlement_reuses_only_the_probe_not_its_answer(store, monkeypatch):
    entries = [{"path": f"{HOME}/a file's name {i}", "by": CHAT, "source": "file_tool"} for i in range(2200)]
    path = cp._file(CHAT)
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps({"entries": entries}), encoding="utf-8")
    calls = []
    paths = [e["path"] for e in entries]
    expected = "for p in " + " ".join(map(cp._q, paths)) + "; do " + cp._STAT_ONE + "done; echo DONE"

    def run(script):
        calls.append(script)
        present = paths if len(calls) == 1 else paths[1:]
        return 0, "".join(f"f\t1\t{p}\n" for p in present) + "DONE"

    agent = _agent(CHAT)
    assert cp.settle_gone(agent, run) == []
    quotes = _count(monkeypatch, cp, "_q")
    assert cp.settle_gone(agent, run) == paths[:1]
    assert calls == [expected, expected]
    assert not quotes
    assert cp.settle_gone(agent, run) == []
    assert calls[-1] != expected


def test_settle_gone_matches_a_per_row_lane_walk(store, backend):
    rng = random.Random(2)
    ids, tree = _seed(rng, n=4000)
    for me in (CHAT, *rng.sample(ids, 6)):
        data = cp._snapshot(CHAT)
        mine = [e for e in cp._all_entries(data) if e.get("exists", True) and cp._valid_path(e.get("path"))
                and _naive_lane(data, e, me)]
        backend.missing = {e["path"] for e in rng.sample(mine, min(40, len(mine)))} | {f"{HOME}/never"}
        expect = sorted(e["path"] for e in cp._all_entries(data) if e.get("path") in backend.missing
                        and e.get("exists", True) and _naive_lane(data, e, me))
        assert sorted(cp.settle_gone(_agent(me, tree))) == expect
        after = cp._snapshot(CHAT)
        assert all(not e.get("exists", True) for e in cp._all_entries(after) if e.get("path") in set(expect))


def test_listing_borrows_the_ledger_instead_of_copying_it(store, backend, monkeypatch):
    rng = random.Random(3)
    _seed(rng)
    cp.leftovers_tool("list", agent=_agent(CHAT))
    clones = _count(monkeypatch, cp, "_clone_json")
    before = json.dumps(cp._snapshot(CHAT), sort_keys=True)
    out, spent = _cpu(lambda: json.loads(cp.leftovers_tool("list", agent=_agent(CHAT))))
    assert out["ok"] and out["count"] > 0
    assert len(clones) <= 10
    assert json.dumps(cp._snapshot(CHAT), sort_keys=True) == before
    assert spent < 1.0


def test_warm_list_reuses_lane_projection_but_refreshes_age_and_existence(store, backend, monkeypatch):
    clock = [10_000]
    monkeypatch.setattr(cp, "time", SimpleNamespace(time=lambda: clock[0], monotonic=time.monotonic))
    ids, tree = _seed(random.Random(33), n=4000)
    agent = _agent(CHAT)
    before = json.loads(cp.leftovers_tool(agent=agent))
    assert before["count"] > 200
    child = _agent(ids[0], tree)
    restricted = json.loads(cp.leftovers_tool(agent=child))
    assert 0 < restricted["count"] < before["count"]
    coverage = _count(monkeypatch, cp, "uncovered_entries")
    ages = _count(monkeypatch, cp, "_age")
    clock[0] += 86400
    after = json.loads(cp.leftovers_tool(agent=agent))
    assert after["count"] == before["count"]
    assert after["total_size"] == before["total_size"]
    assert [e["path"] for e in after["entries"]] == [e["path"] for e in before["entries"]]
    assert after["entries"][0]["age"] != before["entries"][0]["age"]
    assert not coverage
    assert len(ages) <= 200
    missing = after["entries"][0]["path"]
    backend.missing.add(missing)
    fresh = json.loads(cp.leftovers_tool(agent=agent))
    assert missing not in {e["path"] for e in fresh["entries"]}
    assert backend.stats == 4


def test_retiring_cache_rows_recompacts_only_what_they_touch(store, backend, monkeypatch):
    rng = random.Random(4)
    _seed(rng)
    data = cp._snapshot(CHAT)
    full = sum(1 for _ in cp._all_entries(data))
    sizes = []
    real = cp._compact_entries
    monkeypatch.setattr(cp, "_compact_entries", lambda entries, covered: sizes.append(len(entries)) or real(entries, covered))
    out = json.loads(cp.leftovers_tool("list", agent=_agent(CHAT)))
    assert out["ok"]
    assert not any(e["path"].startswith(f"{HOME}/gc") for e in out["entries"])
    assert sum(sizes) < full // 4


def test_retired_ledger_equals_a_full_recompaction(store, backend):
    rng = random.Random(5)
    ids, tree = _seed(rng, n=6000)
    for me in (CHAT, *rng.sample(ids, 4)):
        data = cp._snapshot(CHAT)
        agent = _agent(me, tree)
        roots = {f"{HOME}/gc{k}" for k in range(7)}
        gone = {(e["path"], e.get("time")) for e in cp._all_entries(data) if e.get("source") == "trace"
                and e.get("exists", True) and _naive_lane(data, e, me) and cp._valid_path(e["path"])
                and any(cp._within(e["path"], r) for r in roots)}
        expect = cp._compact_entries([e for e in cp._all_entries(data) if (e.get("path"), e.get("time")) not in gone],
                                     cp._covered_by(data))
        got = cp._retire_caches(agent, data)
        assert json.dumps(got["entries"], sort_keys=True) == json.dumps(expect, sort_keys=True)
        cp._LOADED.clear()
        assert json.dumps(cp._snapshot(CHAT)["entries"], sort_keys=True) == json.dumps(expect, sort_keys=True)


def _old_bulk_plan(wanted, index, data, me, home):
    table = cp._mount_table()
    eligible = {root for root in wanted
                if home and not cp._within(home, root) and cp._valid_path(root) and not cp.is_pseudo_path(root, table)}
    bulk = set()
    for e in cp._all_entries(data):
        path = e.get("path")
        if not cp._valid_path(path):
            continue
        ancestors = eligible.intersection(cp._ancestors(path))
        if not ancestors:
            continue
        if path in index and _naive_lane(data, e, me):
            bulk.update(ancestors)
            bulk.add(path)
        else:
            bulk.update(p for p in ancestors if p in index)
    return [p for p in wanted if p not in bulk] + sorted(bulk, key=lambda p: (-p.count("/"), p)), bulk


def test_bulk_plan_matches_the_per_row_plan(store):
    rng = random.Random(6)
    ids, _ = _seed(rng, n=5000)
    data = cp._snapshot(CHAT)
    index = {e.get("path"): e for e in cp._all_entries(data) if e.get("exists", True)}
    paths = [e["path"] for e in cp._all_entries(data)]
    odd = [f"{HOME}//w/x", f"{HOME}/w/sa-1/", "relative/p", f"{HOME}/w/./sa-2", "/", HOME, f"{HOME}/w"]
    for _ in range(25):
        me = rng.choice((CHAT, *ids))
        wanted = list(dict.fromkeys(rng.sample(paths, 40) + [posixpath.dirname(p) for p in rng.sample(paths, 40)]
                                    + rng.sample(odd, 3)))
        assert cp._bulk_plan(wanted, index, data, me, HOME) == _old_bulk_plan(wanted, index, data, me, HOME)


def test_bulk_plan_uses_the_sorted_ledger_index_without_scanning_unrelated_rows(store, monkeypatch):
    _seed(random.Random(7))
    data = cp._snapshot(CHAT)
    rows = cp._Index(data)
    rows.under("/")
    assert rows.unique
    index = {p: e for p, e in rows.index.items() if e.get("exists", True)}
    wanted = [f"{HOME}/w/sa-3", f"{HOME}/w", f"{HOME}/unknown"]
    expected = _old_bulk_plan(wanted, index, data, CHAT, HOME)
    scans = _count(monkeypatch, cp, "_all_entries")
    assert cp._bulk_plan(wanted, index, data, CHAT, HOME, row_index=rows) == expected
    assert not scans


def test_a_5000_path_delete_stays_cheap(store, backend, monkeypatch):
    rng = random.Random(8)
    _seed(rng)
    data = cp._snapshot(CHAT)
    paths = [e["path"] for e in data["entries"] if e.get("exists", True) and e.get("by") != "ghost"][:5000]
    walks = _count(monkeypatch, cp, "lineage")
    out, spent = _cpu(lambda: cp.delete(_agent(CHAT), paths))
    assert len(out["deleted"]) + len(out["refused"]) + len(out["unknown"]) >= 4000
    assert len(walks) <= 5 * (LANES + 2)
    assert spent < 4.0


def test_delete_with_no_eligible_roots_skips_the_bulk_row_sort(store, backend, monkeypatch):
    rng = random.Random(22)
    _seed(rng)
    path = cp._file(CHAT)
    data = json.loads(path.read_text(encoding="utf-8"))
    for row in data["entries"][200:]:
        row["exists"] = False
    path.write_text(json.dumps(data), encoding="utf-8")
    sorts = _count(monkeypatch, cp, "_sorted_path_rows")
    out = cp.delete(_agent(CHAT), [HOME])
    assert out["deleted"] == []
    assert not sorts


@pytest.mark.parametrize("size", [100, 1000, 5000])
def test_bulk_delete_does_not_walk_each_ledger_paths_ancestors(size, store, backend, monkeypatch, record_property):
    rng = random.Random(21)
    lanes, _ = _seed(rng)
    for i in range(399):
        chat = f"other-{i}"
        rows = [{"path": f"{HOME}/other/{i}/{j}", "by": chat, "time": 1} for j in range(25)]
        cp._file(chat).write_text(json.dumps({"entries": rows}), encoding="utf-8")
    data = cp._snapshot(CHAT)
    monkeypatch.setattr(cp, "_running_subagents", lambda: set(lanes[27:]))
    monkeypatch.setattr(cp, "_fold_if_due", lambda *args: None)
    files = [e["path"] for e in cp._all_entries(data) if e.get("exists", True) and not e.get("dir")
             and e["by"] in (CHAT, *lanes[:27])]
    paths = [f"{HOME}/w/sa-0", *rng.sample(files, size - 1)]
    assert not cp._other_chat_paths(CHAT, set(paths))
    calls = _count(monkeypatch, cp, "_eligible_above")
    plan_cpu = []
    plan = cp._bulk_plan

    def timed_plan(*args):
        result, elapsed = _cpu(lambda: plan(*args))
        plan_cpu.append(elapsed)
        return result

    monkeypatch.setattr(cp, "_bulk_plan", timed_plan)
    out, spent = _cpu(lambda: cp.delete(_agent(CHAT), paths))
    record_property("delete_cpu_s", spent)
    record_property("plan_cpu_s", plan_cpu[0])
    record_property("eligible_above_calls", len(calls))
    assert len(out["deleted"]) >= size
    assert len(calls) <= 5, (len(calls), plan_cpu[0], spent)
    assert plan_cpu[0] < 0.075
    assert spent < 2


def test_delete_prunes_inner_items_once_for_all_successes(store, backend, monkeypatch):
    root = f"{HOME}/work"
    files = [f"{root}/out{i}" for i in range(50)]
    other = [f"{HOME}/other/{i}" for i in range(2000)]
    entries = [{"path": p, "by": CHAT, "source": "trace", "time": 1} for p in files + other]
    inner = {p: {"items": [{"path": p + "/build"}]} for p in other}
    items = [files[0], files[0] + "//child", files[0] + "0", files[1], files[1] + "/child"]
    inner[root] = {"items": [{"path": p} for p in items]}
    path = cp._file(CHAT)
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps({"entries": entries, "home": HOME, "inner": inner}), encoding="utf-8")
    before = cp._snapshot(CHAT)
    monkeypatch.setattr(cp, "_bulk_unlink", lambda run, batch: set(files[::2]))
    checks = _count(monkeypatch, cp, "_within")
    result = cp.delete(_agent(CHAT), [root])
    assert set(result["deleted"]) == set(files[::2])
    assert root in result["refused"]
    assert before["inner"] == inner
    inner[root]["items"] = [{"path": p} for p in items[2:]]
    assert cp._snapshot(CHAT)["inner"] == inner
    assert len(checks) < len(other) * 2


def test_command_cache_roots_reads_each_command_once(monkeypatch):
    commands = [f"cd /w/{i} && GOCACHE=/c/gc{i % 5} go build ./... && echo {i}" for i in range(20_000)]
    splits = _count(monkeypatch, cache_paths, "split_words")
    first = [cache_paths.command_cache_roots(c, "/home/a") for c in commands]
    second = [cache_paths.command_cache_roots(c, "/home/b") for c in commands]
    assert len(splits) <= len(commands)
    assert first[3] == _old_command_cache_roots(commands[3], "/home/a")
    assert second[3] == _old_command_cache_roots(commands[3], "/home/b")


def _old_command_cache_roots(command, home, cwd=""):
    roots = set()
    for words in command_text.split_words(command) or ():
        if words[0] == "cd" and len(words) == 2:
            cwd = cache_paths._path(words[1], home, cwd)
            continue
        env = {}
        for word in words[1:] if words[0] in ("env", "export") else words:
            match = cache_paths._ASSIGNMENT.fullmatch(word)
            if match is None:
                break
            key, value = match.groups()
            if key in cache_paths._ENV_DIRS:
                env[key] = value
        if env:
            roots.update(cache_paths.cache_roots(home, env, cwd))
    return roots


def test_command_cache_roots_match_the_uncached_reading():
    rng = random.Random(9)
    keys = sorted(cache_paths._ENV_DIRS)
    words = ["cd", "~/x", "/abs", "rel/dir", "&&", ";", "|", "env", "export", "go", "build", "'q w'", "\"$HOME/y\"",
             "../up", "(", ")", "'"]
    for _ in range(3000):
        parts = []
        for _ in range(rng.randrange(1, 9)):
            if rng.random() < 0.3:
                parts.append(f"{rng.choice(keys)}={rng.choice(['~/c', '/c', 'c', '$HOME/c', '.c', '/home'])}")
            else:
                parts.append(rng.choice(words))
        command = " ".join(parts)
        for home, cwd in (("/home/a", ""), ("/home/b", "/w"), ("", ""), ("/home/a", "rel")):
            assert cache_paths.command_cache_roots(command, home, cwd) == _old_command_cache_roots(command, home, cwd)


def test_sparse_settlement_uses_the_current_index_in_ledger_order(store, backend, monkeypatch):
    _seed(random.Random(7), n=4000)
    ledger = cp._ledger(CHAT)
    ledger.ix = ledger.take_index()
    assert ledger.ix.unique and ledger.ix.covered_by
    paths = [row["path"] for row in cp._all_entries(ledger.data) if row.get("exists", True)]
    covered = next(path for path in paths if path in ledger.ix.covered_by)
    backend.missing = {covered, paths[0], paths[-1]}
    expected = [path for path in paths if path in backend.missing]
    scan = cp._all_entries

    def checked(data):
        assert data is not ledger.data, "rescanned unrelated rows after probing missing paths"
        return scan(data)

    monkeypatch.setattr(cp, "_all_entries", checked)
    assert cp.settle_gone(_agent(CHAT)) == expected
    assert not set(cp._settle_candidates(cp._ledger(CHAT), CHAT)).intersection(expected)


def test_listing_uses_one_lane_walk_for_traces_and_settlement(store, backend, monkeypatch):
    ids, tree = _seed(random.Random(13), n=4000)
    agent = _agent(ids[0], tree)
    ledger = cp._ledger(CHAT)
    data = ledger.data
    monkeypatch.setattr(cp, "_cached_trace", lambda *args: False)
    mine = [e for e in cp._all_entries(data) if e.get("exists", True) and _naive_lane(data, e, ids[0])]
    expected = [e for e in mine if e.get("source") == "trace"]
    assert expected
    walks = _count(monkeypatch, cp.cold, "records")
    assert json.loads(cp.leftovers_tool(agent=agent))["ok"]
    assert cp._lane_traces(ledger, ids[0]) == expected
    assert list(cp._settle_candidates(ledger, ids[0])) == list(dict.fromkeys(e["path"] for e in mine))
    assert len(walks) == 1
