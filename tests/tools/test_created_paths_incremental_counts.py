import itertools
import json
import random
from pathlib import Path
from types import SimpleNamespace

import pytest

import tools.created_paths as cp

HOME = "/home/u"
CHAT = "chat"
LANES = 60
BIG = 20000
OTHERS = 1800


@pytest.fixture
def store(tmp_path, monkeypatch):
    monkeypatch.setenv("HERMES_HOME", str(tmp_path / "hermes"))
    tick = itertools.count(10 ** 6)
    monkeypatch.setattr(cp.time, "time", lambda: next(tick))
    cp._LOADED.clear()
    cp._FOREIGN.clear()
    cp._KNOWN_CACHE_ROOTS.clear()
    yield tmp_path
    cp._LOADED.clear()
    cp._FOREIGN.clear()
    cp._KNOWN_CACHE_ROOTS.clear()


def _row(path, by, i, **extra):
    return {"by": by, "source": "trace", "uid": 1000, "sudo": False, "exact": True, "exists": True, "time": i,
            "checked": i, "tool": "terminal", "command": f"make {i % 50}", "path": path, "size": 1, **extra}


def _write(chat, entries):
    data = {"chat": chat, "entries": entries, "tree": {f"sa-{i}": CHAT for i in range(LANES)}, "names": {},
            "home": HOME}
    path = cp._file(chat)
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(data), encoding="utf-8")


def _agent(chat, by=None):
    return SimpleNamespace(session_id=chat, _subagent_id=by, _delegate_goal=by or chat, _parent_subagent_id=None)


def _seed_big():
    _write(CHAT, [_row(f"{HOME}/p{i % LANES}/d{i // 600}/f{i}", f"sa-{i % LANES}", i) for i in range(BIG)])


def _count_visits(monkeypatch):
    seen = [0]
    real = cp._Foreign._count

    def counting(table, keys, chat, step):
        keys = list(keys)
        seen[0] += len(keys)
        return real(table, keys, chat, step)

    monkeypatch.setattr(cp._Foreign, "_count", staticmethod(counting))
    return seen


def test_cold_foreign_scan_keeps_ownership_without_loading_inactive_chats(store):
    active = f"{HOME}/active"
    cold = f"{HOME}/cold"
    _write("active", [_row(active, "active", 0)])
    _write("cold", [_row(f"{cold}/{i}", "cold", i) for i in range(1000)])
    warm = cp._ledger("active")
    assert cp._other_chat_paths("active", {active, cold}) == {cold}
    assert cp._LOADED.get("active") is warm
    assert "cold" not in cp._LOADED
    memo = cp._FOREIGN[cp.store_dir()]
    for table in (memo.exact, memo.stripped):
        assert len({id(owners) for owners in table.values()}) == 2
    shared = f"{cold}/1"
    _write("other", [_row(shared, "other", 0)])
    cp._note_change(cp._file("other"))
    assert cp._other_chat_paths("cold", {shared, f"{cold}/2"}) == {shared}
    assert cp._other_chat_paths("other", {shared, shared + "/child"}) == {shared, shared + "/child"}
    cp.user_mark("cold", [shared], deleted=True)
    assert cp._other_chat_paths("other", {shared}) == set()
    assert cp._other_chat_paths("cold", {shared}) == {shared}
    cp.user_mark("other", [shared], deleted=True)
    assert not cp._other_chat_paths("active", {shared})


def test_put_counts_only_the_changed_paths(store, monkeypatch):
    _seed_big()
    for n in range(OTHERS):
        _write(f"o{n}", [_row(f"{HOME}/o{n}/w{i}", "chat", i) for i in range(10)])
    cp.record(_agent("o0"), [{"path": f"{HOME}/o0/start", "size": 1}], "write_file")
    assert cp._other_chat_paths("o1", {f"{HOME}/o0/start"}) == {f"{HOME}/o0/start"}
    seen = _count_visits(monkeypatch)
    for lane in range(LANES):
        cp.record(_agent(CHAT, f"sa-{lane}"), [{"path": f"{HOME}/p{lane}/new/f", "size": 1}], "write_file")
    probe = {f"{HOME}/p3/new/f", f"{HOME}/p3", f"{HOME}/nothing"}
    assert cp._other_chat_paths("o1", probe) == {f"{HOME}/p3/new/f", f"{HOME}/p3"}
    print("count visits for", LANES, "puts:", seen[0])
    assert seen[0] <= 20 * LANES, seen[0]


def _tables(memo):
    return ({k: set(v) for k, v in memo.exact.items()}, {k: set(v) for k, v in memo.stripped.items()},
            {k: set(v) for k, v in memo.above.items()})


def _scratch():
    fresh = cp._Foreign(None, 0)
    for chat in cp.chats():
        fresh.put(chat, cp._settled_roots(chat))
    return fresh


def test_siblings_share_ancestor_updates():
    class Visits(dict):
        calls = 0

        def setdefault(self, key, default=None):
            self.calls += 1
            return super().setdefault(key, default)

    memo = cp._Foreign(None, 0)
    memo.above = Visits()
    parent = "/home/u/.cache/build/obj//src/pkg"
    paths = {f"{parent}/{i}" for i in range(2048)}

    def put(chat, paths):
        memo.put(chat, (frozenset(paths), frozenset(p.rstrip("/") for p in paths), sorted(paths)))

    put("a", paths)
    assert memo.held("b", "/home/u/.cache") and not memo.held("a", parent)
    assert memo.above.calls <= len(paths) + parent.count("/")
    put("b", {parent, parent + "/", parent + "/0"})
    put("a", {parent + "/0"})
    assert memo.held("b", parent)
    memo.drop("a")
    assert not memo.held("b", parent) and memo.held("a", "/home/u")
    put("b", {parent})
    assert memo.held("a", parent + "/") and memo.held("a", parent + "/0")
    memo.drop("b")
    assert not memo.above


def test_rotation_reconciles_missed_changes_without_rebuilding_unchanged_paths(store, monkeypatch):
    _seed_big()
    cp.record(_agent("changed"), [{"path": f"{HOME}/before"}], "write_file")
    cp.record(_agent("removed"), [{"path": f"{HOME}/removed"}], "write_file")
    probe = {f"{HOME}/{name}" for name in ("before", "after", "removed", "added", "p3")}
    assert cp._other_chat_paths("observer", probe) == {f"{HOME}/before", f"{HOME}/removed", f"{HOME}/p3"}
    cp.user_mark("changed", [f"{HOME}/before"], deleted=True)
    cp.record(_agent("changed"), [{"path": f"{HOME}/after"}], "write_file")
    cp._file("removed").unlink()
    monkeypatch.setattr(cp, "_CHANGES_ROTATE_BYTES", 1)
    cp.record(_agent("added"), [{"path": f"{HOME}/added"}], "write_file")
    seen = _count_visits(monkeypatch)
    assert cp._other_chat_paths("observer", probe) == {f"{HOME}/after", f"{HOME}/added", f"{HOME}/p3"}
    assert seen[0] < 100
    assert _tables(cp._FOREIGN[cp.store_dir()]) == _tables(_scratch())


def test_counts_match_a_scratch_recount(store, monkeypatch):
    monkeypatch.setattr(cp, "_CHANGES_ROTATE_BYTES", 300)
    rng = random.Random(11)
    names = [f"{HOME}/w{a}" + "".join(f"/d{b}" for b in range(rng.randrange(4))) for a in range(10)]
    names = sorted(set(names + [f"{p}/f{i}" for p in names[:5] for i in range(3)] + [f"{HOME}/w1x"]))
    chats = [CHAT, "c1", "c2", "c3", "c4"]
    for step in range(120):
        who = rng.choice(chats)
        some = rng.sample(names, rng.randrange(1, 4))
        roll = rng.random()
        if roll < .45:
            cp.record(_agent(who), [{"path": p, "dir": rng.random() < .5, "size": 1} for p in some], "write_file")
        elif roll < .6:
            cp.user_mark(who, some, deleted=True)
        elif roll < .67:
            cp.compact(who)
        elif roll < .72:
            cp._file(who).unlink(missing_ok=True)
        elif roll < .77:
            cp._LOADED.clear()
            cp._FOREIGN.clear()
        probe = set(rng.sample(names, 5))
        for key in chats:
            cp._other_chat_paths(key, probe)
        assert _tables(cp._FOREIGN[cp.store_dir()]) == _tables(_scratch()), step


def _cache_rows():
    rows = [_row(f"{HOME}/p{i % LANES}/d{i // 600}/f{i}", f"sa-{i % LANES}", i) for i in range(BIG)]
    rows += [_row(f"{HOME}/.cache/pip/x{i}", f"sa-{i % LANES}", BIG + i) for i in range(5)]
    rows += [_row(f"/opt/gocache/y{i}", "sa-3", BIG + 10 + i, command="export GOCACHE=/opt/gocache; go build")
             for i in range(3)]
    return rows


def _count_cache_checks(monkeypatch):
    seen = [0]
    real = cp._cached_trace

    def counting(entry, roots):
        seen[0] += 1
        return real(entry, roots)

    monkeypatch.setattr(cp, "_cached_trace", counting)
    return seen


def test_stop_gate_pending_rechecks_only_changed_rows(store, monkeypatch):
    _write(CHAT, [_row(f"{HOME}/p{i % LANES}/d{i // 600}/f{i}", f"sa-{i % LANES}", i) for i in range(BIG)])
    agents = [_agent(CHAT, f"sa-{i}") for i in range(LANES)]
    cp.record(_agent(CHAT), [{"path": f"{HOME}/top", "size": 1}], "write_file")
    first = cp.pending(agents[3], probe=False)
    assert len(first) == len(range(3, BIG, LANES))
    for agent in agents:
        cp.pending(agent, probe=False)
    seen = _count_cache_checks(monkeypatch)
    for agent in agents:
        assert len(cp.pending(agent, probe=False)) == len(range(int(agent._subagent_id[3:]), BIG, LANES))
    print("cache checks, unchanged ledger, all lanes:", seen[0])
    assert seen[0] <= LANES, seen[0]
    late = [f"{HOME}/p5/late", f"{HOME}/.cache/pip/late"]
    cp.record(agents[5], [{"path": p, "size": 1} for p in late], "terminal", source="trace")
    seen[0] = 0
    for agent in agents:
        out = {e["path"] for e in cp.pending(agent, probe=False)}
        assert (late[0] in out) == (agent is agents[5]) and late[1] not in out
    print("cache checks after one new row, all lanes:", seen[0])
    assert 0 < seen[0] <= 2 * LANES, seen[0]


def _run_sequence(home, monkeypatch, scratch):
    monkeypatch.setenv("HERMES_HOME", str(home))
    cp._LOADED.clear()
    cp._KNOWN_CACHE_ROOTS.clear()
    tick = itertools.count(10 ** 6)
    monkeypatch.setattr(cp.time, "time", lambda: next(tick))
    rng = random.Random(5)
    _write(CHAT, _cache_rows()[-400:])
    agents = [_agent(CHAT)] + [_agent(CHAT, f"sa-{i}") for i in range(6)]
    trace = []
    for step in range(90):
        agent = rng.choice(agents)
        roll = rng.random()
        if roll < .3:
            by = agent._subagent_id or CHAT
            where = rng.choice([f"{HOME}/.cache/pip/n{step}", f"{HOME}/w/n{step}", f"/opt/found/n{step}",
                                f"/opt/gocache/n{step}"])
            cmd = "export GOCACHE=/opt/gocache; go build" if rng.random() < .3 else f"make {step}"
            rows = cp.load(CHAT)["entries"] + [_row(where, by, 2 * 10 ** 6 + step, command=cmd)]
            _write(CHAT, rows)
        elif roll < .4:
            cp._KNOWN_CACHE_ROOTS[CHAT] = {"clean": set(), "checked": set(), "found": {"/opt/found"}}
        elif roll < .5:
            live = [e for e in cp.load(CHAT)["entries"] if e.get("exists", True)]
            seen = cp._KNOWN_CACHE_ROOTS.setdefault(CHAT, {"clean": set(), "checked": set(), "found": set()})
            seen["clean"].update((e["path"], e.get("time")) for e in rng.sample(live, min(5, len(live))))
        elif roll < .55:
            cp._KNOWN_CACHE_ROOTS.pop(CHAT, None)
        elif roll < .62:
            cp._LOADED.clear()
        elif roll < .7:
            cp.user_mark(CHAT, [rng.choice(cp.load(CHAT)["entries"])["path"]], kept=True)
        out = cp.pending(agent, cp.load(CHAT) if scratch else None, probe=False)
        trace.append(sorted((e["path"], e.get("time")) for e in out))
    trace.append(sorted((e["path"], e.get("time"), e.get("exists", True)) for e in cp._all_entries(cp.load(CHAT))))
    return trace


def test_stop_gate_pending_matches_a_scratch_pass(tmp_path, monkeypatch):
    try:
        kept = _run_sequence(tmp_path / "kept", monkeypatch, scratch=False)
        fresh = _run_sequence(tmp_path / "fresh", monkeypatch, scratch=True)
    finally:
        cp._LOADED.clear()
        cp._KNOWN_CACHE_ROOTS.clear()
    assert kept == fresh
    assert any(kept[i] != kept[i + 1] for i in range(len(kept) - 2))


def test_paths_under_a_root_stay_found_after_a_restart(store):
    _write("c1", [_row(f"{HOME}/a/b/c", "chat", 1)])
    cp.record(_agent("c2"), [{"path": f"{HOME}/z", "size": 1}], "write_file")
    assert cp._other_chat_paths(CHAT, {f"{HOME}/a", f"{HOME}/a/b/c/d", f"{HOME}/q"}) == {
        f"{HOME}/a", f"{HOME}/a/b/c/d"}
    cp._FOREIGN.clear()
    cp._LOADED.clear()
    cp.user_mark("c1", [f"{HOME}/a/b/c"], deleted=True)
    assert cp._other_chat_paths(CHAT, {f"{HOME}/a", f"{HOME}/a/b/c/d"}) == set()
    assert Path(cp.store_dir() / cp._CHANGES).exists()
