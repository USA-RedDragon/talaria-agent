import dataclasses
import itertools
import threading
import time
from types import SimpleNamespace

import pytest

import tools.created_paths as cp
from tests.tools.test_created_paths_hot_paths import CHAT, _seed
from tools import disk_footprint as df

GOAL = "Build and verify lane {n} of the very large multi-subagent job with a long descriptive goal line " * 2


@pytest.fixture
def store(tmp_path, monkeypatch):
    monkeypatch.setenv("HERMES_HOME", str(tmp_path / "hermes"))
    tick = itertools.count(1000)
    monkeypatch.setattr(cp, "time", SimpleNamespace(time=lambda: next(tick), monotonic=time.monotonic))
    monkeypatch.setattr(cp, "_running_subagents", set)
    cp._LOADED.clear()
    cp._FOLDS.clear()
    df.reset()
    yield tmp_path
    cp._LOADED.clear()
    cp._FOLDS.clear()
    df.reset()


def _sub(n):
    return SimpleNamespace(session_id=CHAT, _subagent_id=f"sa-{n}", _delegate_goal=GOAL.format(n=n),
                           _parent_subagent_id=None)


def _calls(home, n=100, subs=120):
    for i in range(n):
        agent = _sub(i % subs)
        if i % 2:
            yield agent, [{"path": f"{home}/w-{i}/notes.md", "size": 10 + i}], "write_file", ""
        else:
            yield agent, [{"path": f"{home}/t-{i}", "dir": True, "uid": 1000},
                          {"path": f"{home}/t-{i}/out.o", "size": 3, "uid": 1000}], "terminal", "trace"


def _counting(monkeypatch, name):
    seen = []
    real = getattr(cp, name)
    here = threading.get_ident()

    def wrapped(*a, **kw):
        if threading.get_ident() == here:
            seen.append(1)
        return real(*a, **kw)

    monkeypatch.setattr(cp, name, wrapped)
    return seen


def _warm_subagents(home, subs=120):
    for n in range(subs):
        cp.record(_sub(n), [{"path": f"{home}/warm-{n}", "size": 1}], "write_file")
    cp.compact(CHAT)


def test_a_hundred_records_by_many_subagents_do_not_rewrite_the_base(store, monkeypatch):
    home = store / "home"
    _seed(home, n=2000)
    _warm_subagents(home)
    writes = _counting(monkeypatch, "_write_base")
    for agent, items, tool, source in _calls(home):
        cp.record(agent, items, tool, "make", source=source)
    assert len(writes) == 0


def test_a_long_journal_folds_off_the_recording_thread_at_most_once_an_interval(store, monkeypatch):
    home = store / "home"
    _seed(home, n=50)
    cp.compact(CHAT)
    monkeypatch.setattr(cp, "_JOURNAL_MIN_BYTES", 2048)
    folds = []
    monkeypatch.setattr(cp, "_fold", lambda key, s: folds.append(threading.get_ident()))
    writes = _counting(monkeypatch, "_write_base")
    for agent, items, tool, source in _calls(home, n=200):
        cp.record(agent, items, tool, "make", source=source)
    assert len(writes) == 0
    assert len(folds) == 1
    cp._FOLDS[CHAT] = time.monotonic() - cp.FOLD_INTERVAL_S - 1
    cp.record(_sub(1), [{"path": f"{home}/late", "size": 1}], "write_file")
    assert len(folds) == 2 and threading.get_ident() not in folds


def test_step_notes_on_an_unchanged_ledger_never_reload_it(store, monkeypatch):
    home = store / "home"
    _seed(home, n=2000)
    agent = _sub(3)
    cp.record(agent, [{"path": f"{home}/mine", "size": 1}], "write_file")
    monkeypatch.setattr(df, "stale", lambda a, now: False)
    df.step_note(agent, now=1.0)
    loads = _counting(monkeypatch, "_load_uncached")
    for i in range(100):
        df.step_note(agent, now=2.0 + i)
    assert len(loads) == 0
    for i, (a, items, tool, source) in enumerate(_calls(home)):
        cp.record(a, items, tool, "make", source=source)
        df.step_note(agent, now=200.0 + i)
    assert len(loads) == 0


def _mixed(home):
    for agent, items, tool, source in _calls(home, n=150, subs=40):
        cp.record(agent, items, tool, "make", source=source)
    for n in range(0, 40, 3):
        cp.record(_sub(n), [{"path": f"{home}/t-{n * 2}/out.o", "size": 500, "uid": 0, "sudo": True}], "terminal",
                  "make", source="trace")
        cp.mark_finished(_sub(n))
    cp.remember_home(CHAT, str(home))
    cp.record(_sub(5), [{"path": f"{home}/w-1/notes.md", "gone": True}], "terminal", "rm")


def test_journalled_ledger_matches_a_full_fold_after_a_crash(store, monkeypatch):
    home = store / "home"
    _seed(home, n=300)
    _mixed(home)
    live, listing = cp.load(CHAT), cp.load_listing(CHAT)
    cp._LOADED.clear()
    reopened = cp.load(CHAT)
    cp.compact(CHAT)
    cp._LOADED.clear()
    folded = cp.load(CHAT)

    monkeypatch.setenv("HERMES_HOME", str(store / "reference"))
    _seed(home, n=300)
    cp._LOADED.clear()
    real = cp._ledger
    monkeypatch.setattr(cp, "_ledger", lambda key: dataclasses.replace(real(key), stamp=None))
    tick = itertools.count(1000)
    monkeypatch.setattr(cp, "time", SimpleNamespace(time=lambda: next(tick), monotonic=time.monotonic))
    _mixed(home)
    monkeypatch.setattr(cp, "_ledger", real)
    cp._LOADED.clear()
    reference = cp.load(CHAT)

    def body(d):
        return {k: v for k, v in d.items() if k != "log"}

    assert body(live) == body(reopened) == body(folded) == body(reference)
    monkeypatch.setenv("HERMES_HOME", str(store / "hermes"))
    cp._LOADED.clear()
    assert listing == cp.load_listing(CHAT)


def _threads(home, tag):
    errors = []

    def work(n):
        try:
            for j in range(3):
                cp.record(_sub(n), [{"path": f"{home}/{tag}-{n}-{j}", "size": j}], "write_file")
                cp._snapshot(CHAT)
        except Exception as e:
            errors.append(e)

    threads = [threading.Thread(target=work, args=(n,)) for n in range(40)]
    start = time.process_time()
    for t in threads:
        t.start()
    for t in threads:
        t.join()
    assert not errors
    return time.process_time() - start


def test_forty_recording_threads_on_a_20k_ledger_cost_far_less_than_rewriting(store, monkeypatch):
    home = store / "home"
    _seed(home, n=5000)
    _warm_subagents(home, subs=40)
    real = cp._ledger
    monkeypatch.setattr(cp, "_ledger", lambda key: dataclasses.replace(real(key), stamp=None))
    old = _threads(home, "old")
    monkeypatch.setattr(cp, "_ledger", real)
    cp.compact(CHAT)
    new = _threads(home, "new")
    assert new * 4 < old, (new, old)
