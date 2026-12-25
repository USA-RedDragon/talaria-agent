import itertools
import threading
from types import SimpleNamespace

import pytest

import tools.created_paths as cp
from tests.tools.test_created_paths_hot_paths import CHAT, _seed


@pytest.fixture
def store(tmp_path, monkeypatch):
    monkeypatch.setenv("HERMES_HOME", str(tmp_path / "hermes"))
    tick = itertools.count(100000)
    monkeypatch.setattr(cp.time, "time", lambda: next(tick))
    monkeypatch.setattr(cp, "_running_subagents", set)
    monkeypatch.setattr(cp, "_fold", lambda key, s: None)
    cp._LOADED.clear()
    cp._FOLDS.clear()
    yield tmp_path
    cp._LOADED.clear()
    cp._FOLDS.clear()


class _Row(dict):
    reads = 0

    def __getitem__(self, k):
        _Row.reads += 1
        return super().__getitem__(k)

    def get(self, k, default=None):
        _Row.reads += 1
        return super().get(k, default)


def _by(i):
    return SimpleNamespace(session_id=CHAT, _subagent_id=(None, "sa-1", "sa-2")[i % 3], _delegate_goal="g",
                           _parent_subagent_id="sa-1" if i % 3 == 2 else None)


def _hundred(home):
    for k in range(100):
        i = 37 * k + 11
        if k % 3 == 0:
            cp.record(_by(i), [{"path": f"{home}/proj-{i}/src", "dir": True, "size": 4, "uid": 1000}], "terminal",
                      "mkdir", source="trace")
        elif k % 3 == 1:
            cp.record(_by(i), [{"path": f"{home}/proj-{i}", "dir": True, "size": 4}], "terminal", "mkdir")
        else:
            cp.record(_by(i), [{"path": f"{home}/gone-{i}", "dir": True, "size": 1, "uid": 1000}], "terminal",
                      "mkdir", source="trace")


def _counted(ledger):
    ledger.data["entries"][:] = [_Row(e) for e in ledger.data["entries"]]
    ledger.ix = cp._Index(ledger.data)
    ledger.__dict__.pop("listing", None)
    return ledger


def _scans(monkeypatch):
    seen = {"index": 0, "all": 0, "compacted": 0}
    init, everything, compact = cp._Index.__init__, cp._all_entries, cp._compact_entries

    def index(self, data):
        seen["index"] += 1
        init(self, data)

    def all_entries(data):
        seen["all"] += 1
        return everything(data)

    def compacted(entries, covered_by):
        seen["compacted"] += len(entries)
        return compact(entries, covered_by)

    monkeypatch.setattr(cp._Index, "__init__", index)
    monkeypatch.setattr(cp, "_all_entries", all_entries)
    monkeypatch.setattr(cp, "_compact_entries", compacted)
    return seen


def _body(d):
    return {k: v for k, v in d.items() if k != "log"}


def test_folding_a_hundred_journal_rows_into_a_20k_ledger_touches_only_their_roots(store, monkeypatch):
    home = store / "home"
    _seed(home)
    cp.compact(CHAT)
    before = cp._ledger(CHAT)
    assert len(list(cp._all_entries(before.data))) == 20000
    _hundred(home)
    live, listing = cp.load(CHAT), cp.load_listing(CHAT)
    cp._LOADED[CHAT] = _counted(before)
    seen = _scans(monkeypatch)
    _Row.reads = 0
    folded = cp._ledger(CHAT)
    assert folded is not before and seen == {"index": 0, "all": 0, "compacted": seen["compacted"]}, seen
    assert seen["compacted"] < 1000 and _Row.reads < 2000, (seen, _Row.reads)
    assert _body(cp.load(CHAT)) == _body(live)
    assert cp.load_listing(CHAT) == listing
    monkeypatch.undo()
    monkeypatch.setenv("HERMES_HOME", str(store / "hermes"))
    cp._LOADED.clear()
    assert _body(cp.load(CHAT)) == _body(live)
    assert cp.load_listing(CHAT) == listing
    cp.compact(CHAT)
    cp._LOADED.clear()
    assert _body(cp.load(CHAT)) == _body(live)


def test_recording_a_hundred_rows_into_a_20k_ledger_never_rescans_it(store, monkeypatch):
    home = store / "home"
    _seed(home)
    cp.compact(CHAT)
    _counted(cp._ledger(CHAT))
    seen = _scans(monkeypatch)
    _Row.reads = 0
    _hundred(home)
    assert seen["index"] == 0 and seen["compacted"] < 1000, seen
    assert _Row.reads < 5000, _Row.reads


def test_a_reader_during_a_record_uses_the_published_snapshot_instead_of_folding_again(store, monkeypatch):
    home = store / "home"
    _seed(home, n=200)
    cp.compact(CHAT)
    published = cp._ledger(CHAT)
    inside, release = threading.Event(), threading.Event()
    applies = []
    real = cp._apply

    def slow(data, ix, op):
        applies.append(threading.current_thread().name)
        if threading.current_thread().name == "writer":
            inside.set()
            assert release.wait(10)
        return real(data, ix, op)

    monkeypatch.setattr(cp, "_apply", slow)
    writer = threading.Thread(target=cp.record, name="writer", args=(
        _by(0), [{"path": f"{home}/proj-3/src", "dir": True, "size": 4}], "terminal", "mkdir"))
    writer.start()
    assert inside.wait(10)
    got = []
    reader = threading.Thread(target=lambda: got.append(cp._snapshot(CHAT)), name="reader")
    reader.start()
    reader.join(5)
    alive = reader.is_alive()
    release.set()
    writer.join(10)
    reader.join(10)
    assert not alive and got == [published.data] and got[0] is published.data
    assert applies == ["writer"]
    rows = {e["path"] for e in cp._all_entries(cp._snapshot(CHAT))}
    assert f"{home}/proj-3/src" in rows
    assert applies == ["writer"]
