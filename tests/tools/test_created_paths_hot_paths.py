import dataclasses
import itertools
import json
import os
import subprocess
from types import SimpleNamespace

import pytest

import tools.created_paths as cp

CHAT = "chat"


@pytest.fixture
def store(tmp_path, monkeypatch):
    monkeypatch.setenv("HERMES_HOME", str(tmp_path / "hermes"))
    tick = itertools.count(1000)
    monkeypatch.setattr(cp.time, "time", lambda: next(tick))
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
    monkeypatch.setattr(cp.time, "time", lambda: next(tick))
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
