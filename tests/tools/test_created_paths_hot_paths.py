import dataclasses
import itertools
import json
import os
import subprocess
from types import SimpleNamespace

import random

import pytest

import tools.created_paths as cp

CHAT = "chat"


@pytest.fixture
def store(tmp_path, monkeypatch):
    monkeypatch.setenv("HERMES_HOME", str(tmp_path / "hermes"))
    tick = itertools.count(1000)
    monkeypatch.setattr(cp, "time", SimpleNamespace(time=lambda: next(tick), monotonic=cp.time.monotonic))
    cp._LOADED.clear()
    yield tmp_path
    cp._LOADED.clear()


def _seed(home, chat=CHAT, n=5000):
    entries = []
    for i in range(n):
        by = ("chat", "sa-1", "sa-2")[i % 3]
        base = {"by": by, "source": "trace", "uid": 1000, "sudo": False, "exact": True, "exists": True, "time": i,
                "checked": i, "tool": "terminal", "command": f"make {i}"}
        root = f"{home}/lane-{i}"
        entries.append({**base, "path": root, "dir": True, "size": 10})
        entries.append({**base, "path": f"{root}/inner", "dir": False, "size": 1})
        entries.append({**base, "path": f"{home}/proj-{i}/src/main.py", "dir": False, "size": 2})
        entries.append({**base, "path": f"{home}/gone-{i}", "dir": False, "size": 0, "exists": False,
                        "deleted_by": by})
    data = {"chat": chat, "entries": entries, "tree": {"sa-1": "chat", "sa-2": "sa-1"},
            "names": {"sa-1": "one", "sa-2": "two"}, "home": str(home)}
    path = cp._file(chat)
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(data), encoding="utf-8")


def _agent(by):
    return SimpleNamespace(session_id=CHAT, _subagent_id=None if by == CHAT else by, _delegate_goal=by,
                           _parent_subagent_id="sa-1" if by == "sa-2" else None)


def _commands(home):
    sub, root = _agent("sa-2"), _agent(CHAT)
    for i in range(0, 120, 3):
        yield sub, [{"path": f"{home}/lane-{i + 2}/inner", "size": 5, "uid": 1000}], "trace"
        yield sub, [{"path": f"{home}/lane-{i + 2}/inner", "size": 50, "uid": 1000}], "trace"
        yield sub, [{"path": f"{home}/lane-{i + 2}/obj-{i}.o", "size": 3, "uid": 1000}], "trace"
        yield root, [{"path": f"{home}/proj-{i}/src", "dir": True, "size": 4}], ""
        yield root, [{"path": f"{home}/proj-{i + 1}", "dir": True, "size": 4}], ""
        yield sub, [{"path": f"{home}/wt-{i}", "dir": True, "uid": 1000},
                    {"path": f"{home}/wt-{i}/README.md", "size": 7, "uid": 1000}], "trace"
        yield sub, [{"path": f"{home}/gone-{i + 2}", "size": 1, "uid": 1000}], "trace"
        yield sub, [{"path": f"{home}/.cache/pip/http/{i}", "size": 9, "uid": 1000}], "trace"
        yield root, [{"path": f"{home}/lane-{i}/inner", "size": 1}], ""


def _run(home, monkeypatch, *, full_fold):
    if full_fold:
        real = cp._ledger
        monkeypatch.setattr(cp, "_ledger", lambda key: dataclasses.replace(real(key), stamp=None))
    cp.record(_agent(CHAT), [{"path": f"{home}/first", "size": 1}], "write_file")
    writes = []
    write = cp._write_base
    monkeypatch.setattr(cp, "_write_base", lambda *a: writes.append(1) or write(*a))
    for agent, items, source in _commands(home):
        cp.record(agent, items, "terminal", "make", source=source)
    monkeypatch.undo()
    return len(writes)


def test_realistic_commands_on_a_large_ledger_only_append(store, monkeypatch):
    home = store / "home"
    _seed(home)
    assert _run(home, monkeypatch, full_fold=False) == 0


def test_realistic_commands_append_and_fold_to_the_same_ledger(store, monkeypatch):
    home = store / "home"
    _seed(home, n=300)
    monkeypatch.setenv("HERMES_HOME", str(store / "hermes"))
    folds = _run(home, monkeypatch, full_fold=False)
    monkeypatch.setenv("HERMES_HOME", str(store / "hermes"))
    live, listing = cp.load(CHAT), cp.load_listing(CHAT)
    cp._LOADED.clear()
    replayed = cp.load(CHAT)
    cp.compact(CHAT)
    cp._LOADED.clear()
    folded = cp.load(CHAT)

    monkeypatch.setenv("HERMES_HOME", str(store / "reference"))
    tick = itertools.count(1000)
    monkeypatch.setattr(cp, "time", SimpleNamespace(time=lambda: next(tick), monotonic=cp.time.monotonic))
    _seed(home, n=300)
    cp._LOADED.clear()
    _run(home, monkeypatch, full_fold=True)
    monkeypatch.setenv("HERMES_HOME", str(store / "reference"))
    reference = cp.load(CHAT)

    def body(d):
        return {k: v for k, v in d.items() if k != "log"}

    assert folds <= 2
    assert body(live) == body(replayed) == body(folded) == body(reference)
    assert listing == cp.load_listing(CHAT)


def _brute(key, paths):
    out = set()
    for other in cp.chats():
        if other == key:
            continue
        for e in cp.load(other)["entries"]:
            p = e.get("path")
            if cp._valid_path(p) and e.get("exists", True):
                out.update(q for q in paths if cp._within(p, q) or cp._within(q, p))
    return out


def test_other_chat_paths_uses_an_index(store, monkeypatch):
    home = store / "home"
    for n in range(4):
        _seed(home / f"c{n}", chat=f"other-{n}", n=500)
    paths = {f"{home}/c1/lane-3", f"{home}/c1/lane-3/inner/x", f"{home}/c2", f"{home}/c2/", f"{home}/c3/gone-1",
             f"{home}/c3/proj-4/src", f"{home}/c0/lane-30", f"{home}/c0/lane-3x", f"{home}/c9", "/",
             f"{home}/c1/lane-30.d", f"{home}/c1/lane-3/inne"}
    expected, theirs = _brute("mine", paths), _brute("other-1", paths)
    assert f"{home}/c0/lane-3x" not in expected and f"{home}/c3/proj-4/src" in expected
    calls = []
    within = cp._within
    monkeypatch.setattr(cp, "_within", lambda a, b: calls.append(1) or within(a, b))
    assert cp._other_chat_paths("mine", paths) == expected
    assert cp._other_chat_paths("other-1", paths) == theirs
    monkeypatch.undo()
    assert len(calls) < 200


def test_delete_checks_held_paths_without_scanning_the_ledger_per_path(store, monkeypatch):
    def run(script):
        proc = subprocess.run(["bash", "-c", script], capture_output=True, text=True, check=False,
                              env={**os.environ, "HOME": str(store)})
        return proc.returncode, proc.stdout

    monkeypatch.setattr(cp, "agent_run", lambda agent: run)
    home = store / "work"
    _seed(home, n=1500)
    home.mkdir()
    mine = []
    for i in range(30):
        f = home / f"made-{i}"
        f.write_text("x")
        mine.append(str(f))
    cp.record(_agent("sa-2"), [{"path": p, "size": 1} for p in mine], "write_file")
    held = home / "held"
    held.mkdir()
    cp.record(_agent("sa-2"), [{"path": str(held), "dir": True}], "write_file")
    cp.record(_agent("sa-1"), [{"path": f"{held}/theirs", "size": 1}], "write_file")
    calls = []
    within = cp._within
    monkeypatch.setattr(cp, "_within", lambda a, b: calls.append(1) or within(a, b))
    out = cp.delete(_agent("sa-2"), [*mine, str(held)])
    assert sorted(out["deleted"]) == sorted(mine)
    assert out["refused"] == {str(held): "it overlaps a tracked path outside your lane"}
    assert len(calls) < 5000


def _old_decided(data, agent, paths):
    me = cp.creator_id(agent)
    wanted = {cp.posixpath.normpath(p) for p in paths}
    directories = {p for p in wanted if cp._valid_path(p)}
    done, matched = [], set()
    for e in cp._all_entries(data):
        if not (isinstance(e.get("path"), str) and e.get("exists", True)):
            continue
        path = e["path"]
        matches = directories.intersection(cp._ancestors(path)) if cp.posixpath.isabs(path) else set()
        if path in wanted:
            matches.add(path)
        if matches and cp.in_lane(data, e, me):
            matched.update(matches)
            done.append(path)
    return {"ok": bool(done), "decided": done, "unknown": sorted(wanted - matched)}


class _CountingDict(dict):
    scans = 0

    def __iter__(self):
        _CountingDict.scans += 1
        return super().__iter__()


def test_decide_on_a_large_ledger_finds_rows_through_the_index(store, monkeypatch):
    home = store / "home"
    _seed(home)
    for i in (98, 99):
        cp.decide(_agent("sa-1"), [f"{home}/lane-{i}"], "keep", "the work product")
    calls = []
    ancestors = cp._ancestors
    monkeypatch.setattr(cp, "_ancestors", lambda p: calls.append(1) or ancestors(p))
    agent = _agent("sa-1")
    for i in range(6):
        paths = [f"{home}/lane-{i}", f"{home}/proj-{i}", f"{home}/proj-{i}/src/main.py", f"{home}/nope-{i}"]
        expected = _old_decided(cp._snapshot(CHAT), agent, paths)
        ix = cp._ledger(CHAT).ix
        if ix is not None:
            ix.pos = _CountingDict(ix.pos)
        _CountingDict.scans = 0
        calls.clear()
        assert cp.decide(agent, paths, "keep", "the work product") == expected
        assert len(calls) < 500 and _CountingDict.scans == 0, (len(calls), _CountingDict.scans)
    rows = {e["path"]: e for e in cp._all_entries(cp.load(CHAT))}
    assert rows[f"{home}/lane-1/inner"]["decision"]["action"] == "keep"
    assert "decision" not in rows[f"{home}/lane-0"]


@pytest.mark.parametrize("seed", range(4))
def test_decide_matches_a_full_scan(store, monkeypatch, seed):
    rng = random.Random(seed)
    home = "/home/u"
    subs = {"sa-1": "chat", "sa-2": "sa-1", "sa-3": "chat"}
    agents = {"chat": _agent(CHAT), **{s: SimpleNamespace(session_id=CHAT, _subagent_id=s, _delegate_goal=s,
                                                         _parent_subagent_id="" if p == "chat" else p)
                                       for s, p in subs.items()}}
    names = [f"{home}/w{a}" + "".join(f"/d{b}" for b in range(rng.randrange(4))) for a in range(10)]
    names = sorted(set(names + [f"{p}/f{i}" for p in names[:6] for i in range(3)]))
    odd = [f"{home}/w1//x", f"{home}/w2/", f"{home}/w3/./y", "relative/z", f"{home}/w1x"]
    for step in range(40):
        who = rng.choice(list(agents))
        some = rng.sample(names + odd, rng.randrange(1, 5))
        if rng.random() < .5:
            cp.record(agents[who], [{"path": p, "dir": rng.random() < .6, "size": rng.randrange(9)}
                                    for p in some if p.startswith("/")], "write_file")
            continue
        if rng.random() < .3:
            cp._LOADED.clear()
        expected = _old_decided(cp._snapshot(CHAT), agents[who], some)
        action = rng.choice(["keep", "hand_over"])
        assert cp.decide(agents[who], some, action, "the work product") == expected, step


def test_lane_flags_on_a_large_ledger_do_not_scan_its_rows(store, monkeypatch):
    home = store / "home"
    _seed(home)
    cp.compact(CHAT)
    rows = sum(1 for _ in cp._all_entries(cp._snapshot(CHAT)))
    assert rows == 20000
    checks, builds = [], []
    valid = cp._valid_path
    init = cp._Index.__init__
    sub = _agent("sa-2")
    with monkeypatch.context() as m:
        m.setattr(cp, "_valid_path", lambda p: checks.append(1) or valid(p))
        m.setattr(cp._Index, "__init__", lambda self, data: builds.append(1) or init(self, data))
        for step in (cp.mark_running, cp.mark_finished, cp.mark_handed_off, cp.mark_running, cp.mark_finished):
            checks.clear()
            builds.clear()
            step(sub)
            assert len(checks) < 50 and builds == [], (step.__name__, len(checks), len(builds))
    data = cp.load(CHAT)
    assert data["finished"] == ["sa-2"] and not data.get("handed_off")
    assert sum(1 for _ in cp._all_entries(data)) == rows
    cp._LOADED.clear()
    assert cp.load(CHAT)["finished"] == ["sa-2"]
    assert cp.decide(sub, [f"{home}/lane-2"], "keep", "the work product")["decided"] == [f"{home}/lane-2", f"{home}/lane-2/inner"]


def test_refresh_now_builds_no_backend_for_an_empty_ledger(store, monkeypatch):
    def boom(agent):
        raise AssertionError("backend built for an empty ledger")

    monkeypatch.setattr(cp, "agent_run", boom)
    assert cp.refresh_now(_agent("chat")) == []
