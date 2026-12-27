import json
import os
import stat
import subprocess
import sys
import time
from functools import partial
from statistics import median
from types import SimpleNamespace

import pytest

import tools.created_paths as cp

CHAT = "synthetic-fold"
LANES = 60


def _agent(lane=None):
    i = int(lane[3:]) if lane else 0
    parent = f"sa-{i - i % 5:02d}" if i % 5 else None
    return SimpleNamespace(session_id=CHAT, _subagent_id=lane, _parent_subagent_id=parent,
                           _delegate_goal=f"Build branch {lane} — π")


@pytest.fixture
def ledger(tmp_path, monkeypatch):
    monkeypatch.setenv("HERMES_HOME", str(tmp_path / "hermes"))
    cp._LOADED.clear()
    cp._FOLDS.clear()
    home = tmp_path / "workspace"
    lanes = [f"sa-{i:02d}" for i in range(LANES)]
    tree = {lane: CHAT if i % 5 == 0 else lanes[i - i % 5] for i, lane in enumerate(lanes)}
    names = {lane: f"Build branch {lane} — π" for lane in lanes}
    entries = []
    for i in range(4000):
        by = lanes[i % LANES]
        base = {"source": "trace", "by": by, "time": i, "checked": i, "size": 1024 + i, "uid": 1000,
                "sudo": i % 50 == 0, "exact": True, "exists": True, "tool": "terminal",
                "command": f"mkdir -p work-{i} && make -j4 output-{i} DESTDIR=artifact-{i}"}
        root = f"{home}/work-{i:04d}"
        entries.extend(({**base, "path": root, "dir": True},
                        {**base, "path": f"{root}/α", "dir": False},
                        {**base, "path": f"{root}/b", "dir": False},
                        {**base, "path": f"{home}/retained-{i:04d}", "dir": False,
                         "decision": {"action": "keep", "reason": "work product", "time": i, "by": by}},
                        {**base, "path": f"{home}/vanished-{i:04d}", "dir": False, "exists": False}))
    cp._save(CHAT, {"chat": CHAT, "entries": entries, "tree": tree, "names": names, "home": str(home)})
    assert sum(1 for _ in cp._all_entries(cp._snapshot(CHAT))) == 20_000
    yield home, lanes
    cp._LOADED.clear()
    cp._FOLDS.clear()


def _report(home, lanes, i):
    root = f"{home}/work-{i % 4000:04d}"
    return cp.record(
        _agent(lanes[i % LANES]),
        [{"path": f"{root}/built-{i:04d}-{j}", "uid": 1000, "sudo": i % 50 == 0, "size": i + j}
         for j in range(6)],
        "terminal", f"make -j4 stage-{i}", source="trace",
    )


def _readers(lanes):
    data = cp.load(CHAT)
    data.pop("log")
    root = _agent()
    return (
        data, cp.load_listing(CHAT), cp.load_names(CHAT), cp.count_since(CHAT, 3500), cp.device_home(root),
        cp.own_paths(root), cp.own_traced(root), cp._lane_flags(CHAT), cp._settled_roots(CHAT), cp.chats(),
        [(cp.lane_entries(agent), list(cp.lane_commands(agent)), cp.pending(agent, probe=False))
         for agent in [root, *map(_agent, lanes)]],
    )


def test_folds_amortize_the_base_against_an_hour_of_journal_writes(ledger, monkeypatch):
    home, lanes = ledger
    clock = SimpleNamespace(now=100_000.0)
    monkeypatch.setattr(cp, "time", SimpleNamespace(time=lambda: clock.now, monotonic=lambda: clock.now))
    queued = []
    monkeypatch.setattr(cp, "threading", SimpleNamespace(
        Thread=lambda *, target, args, **_: SimpleNamespace(start=lambda: queued.append(partial(target, *args))),
        get_ident=cp.threading.get_ident, RLock=cp.threading.RLock,
    ))
    base = cp._file(CHAT)
    journal = cp._journal(base)
    base_size, incoming, folds = base.stat().st_size, 0, []
    hourly_started = time.thread_time_ns()
    for i in range(3600):
        clock.now += 1
        before = journal.stat().st_size
        _report(home, lanes, i)
        after = journal.stat().st_size
        incoming += after - before
        for fold in queued:
            start = time.thread_time_ns()
            fold()
            cpu = time.thread_time_ns() - start
            if journal.stat().st_size < after:
                folds.append((after, base.stat().st_size, cpu))
        queued.clear()
    hourly_cpu = time.thread_time_ns() - hourly_started
    folded_bytes = sum(written for _, written, _ in folds)
    folded_cpu = sum(cpu for _, _, cpu in folds)
    print(f"initial base={base_size} journal bytes/hour={incoming} base bytes/hour={folded_bytes} "
          f"fold CPU ms/hour={folded_cpu / 1e6:.2f} writer+fold CPU ms/hour={hourly_cpu / 1e6:.2f} "
          f"median fold CPU ms={median([cpu for _, _, cpu in folds]) / 1e6:.2f} "
          f"folds (journal bytes, base bytes, CPU ns)={folds}")
    assert folds
    assert folded_bytes <= 2 * incoming
    assert all(written <= 2 * consumed for consumed, written, _ in folds)
    assert folded_cpu < 500_000_000
    assert sum(1 for _ in cp._all_entries(cp._snapshot(CHAT))) == 41_600


def test_fold_does_not_hand_one_large_batch_to_the_json_encoder(ledger, monkeypatch):
    home, lanes = ledger
    root = f"{home}/work-0000"
    with cp._editing(CHAT) as edit:
        edit.set["names"] = {**edit.data["names"], **{f"historical-{i}": f"Lane {i}" for i in range(10_000)}}
    cp.record(_agent(lanes[0]), [{"path": f"{root}/nested-{i}", "uid": 1000, "sudo": True}
                                  for i in range(1100)], "terminal", "touch outputs", source="trace")
    before = cp.load(CHAT)
    before.pop("log")
    assert len(before["entries"][0]["covered"]) == 1102
    sizes, lengths = [], []
    encode = json.dumps

    def row_count(value):
        if isinstance(value, list):
            return sum(map(row_count, value))
        if isinstance(value, dict):
            return ("path" in value) + sum(map(row_count, value.values()))
        return 0

    def observed(value, **kwargs):
        sizes.append(row_count(value))
        encoded = encode(value, **kwargs)
        lengths.append(len(encoded))
        return encoded

    monkeypatch.setattr(cp.json, "dumps", observed)
    cp.compact(CHAT)
    assert max(lengths) < 128 * 1024
    assert len(sizes) > 1 and 0 < max(sizes) <= 256
    assert sum(sizes) > 20_000
    cp._LOADED.clear()
    after = cp.load(CHAT)
    after.pop("log")
    assert after == before


def test_queued_fold_rechecks_the_new_journal_before_rewriting(ledger):
    home, lanes = ledger
    _report(home, lanes, 1)
    cp.compact(CHAT)
    _report(home, lanes, 2)
    path = cp._file(CHAT)
    base, journal = path.read_bytes(), cp._journal(path).read_bytes()
    cp._fold(CHAT, cp.store_dir())
    assert path.read_bytes() == base
    assert cp._journal(path).read_bytes() == journal


def test_fold_does_not_discard_a_journal_it_failed_to_read(ledger, monkeypatch):
    home, lanes = ledger
    _report(home, lanes, 0)
    expected = cp.load(CHAT)
    base = cp._file(CHAT)
    journal = cp._journal(base)
    original = base.read_bytes(), journal.read_bytes()
    cp._LOADED.clear()

    def fail_open(path, *args, **kwargs):
        if path == journal:
            raise OSError("journal read failed")
        return open(path, *args, **kwargs)

    with monkeypatch.context() as mp:
        mp.setattr(cp, "open", fail_open, raising=False)
        with pytest.raises(OSError, match="journal read failed"):
            cp.compact(CHAT)
    assert (base.read_bytes(), journal.read_bytes()) == original
    assert cp.load(CHAT) == expected


def test_fold_keeps_the_journal_if_the_replacement_directory_cannot_sync(ledger, monkeypatch):
    home, lanes = ledger
    _report(home, lanes, 0)
    expected = cp.load(CHAT)
    path = cp._file(CHAT)
    old_base = path.read_bytes()
    journal = cp._journal(path)
    before = journal.read_bytes()
    sync = os.fsync

    def failing_sync(fd):
        if stat.S_ISDIR(os.fstat(fd).st_mode):
            raise OSError("directory sync failed")
        sync(fd)

    monkeypatch.setattr(os, "fsync", failing_sync)
    with pytest.raises(OSError, match="directory sync failed"):
        cp.compact(CHAT)
    assert journal.read_bytes() == before
    cp._LOADED.clear()
    after = cp.load(CHAT)
    assert after["log"] != expected["log"]
    assert after == {**expected, "log": after["log"]}
    path.write_bytes(old_base)
    cp._LOADED.clear()
    assert cp.load(CHAT) == expected


_CRASH = """
import builtins
import os
import stat
import sys

import tools.created_paths as cp

key, cut = sys.argv[1:]

def stop_at(step):
    steps.append(step)
    assert steps == order[:len(steps)], steps
    if step == cut:
        os._exit(91)

steps = []
order = ['journal-sync', 'base-sync', 'replace', 'directory-sync', 'truncate', 'notify']
if cut == 'partial-base':
    order.insert(1, cut)

sync, replace, truncate = os.fsync, os.replace, os.ftruncate
open_file, note = builtins.open, cp._note_change

def fsync(fd):
    sync(fd)
    st = os.fstat(fd)
    journal = cp._journal(cp._file(key)).stat()
    if stat.S_ISDIR(st.st_mode):
        stop_at('directory-sync')
    elif (st.st_dev, st.st_ino) == (journal.st_dev, journal.st_ino):
        stop_at('journal-sync')
    else:
        stop_at('base-sync')

def rename(src, dst):
    replace(src, dst)
    if dst == cp._file(key):
        stop_at('replace')

def trim(fd, length):
    truncate(fd, length)
    stop_at('truncate')

def changed(path):
    note(path)
    stop_at('notify')

class PartialFile:
    def __init__(self, f):
        self.f = f

    def __enter__(self):
        return self

    def __exit__(self, *args):
        self.f.close()

    def writelines(self, chunks):
        self.f.write(next(iter(chunks))[:1])
        self.f.flush()
        stop_at('partial-base')


def open_with_fault(path, *args, **kwargs):
    f = open_file(path, *args, **kwargs)
    if cut == 'partial-base' and os.fspath(path).endswith('.tmp'):
        return PartialFile(f)
    return f

builtins.open = open_with_fault
os.fsync = fsync
os.replace = rename
os.ftruncate = trim
cp._note_change = changed
cp.compact(key)
assert steps == order
"""


@pytest.mark.parametrize("cut", ("journal-sync", "partial-base", "base-sync", "replace", "directory-sync",
                                 "truncate", "notify", "complete"))
def test_fold_crash_reopens_with_identical_readers(ledger, cut):
    home, lanes = ledger
    for i in range(LANES):
        assert _report(home, lanes, i)
    cp.mark_finished(_agent(lanes[1]))
    cp.mark_handed_off(_agent(lanes[2]))
    cp.remember_home(CHAT, f"{home}/device")
    sample_lanes = lanes if cut == "complete" else [lanes[0], lanes[1], lanes[2], lanes[-1]]
    expected = _readers(sample_lanes)
    result = subprocess.run([sys.executable, "-c", _CRASH, CHAT, cut], check=False, timeout=30)
    assert result.returncode == (0 if cut == "complete" else 91)
    cp._LOADED.clear()
    assert _readers(sample_lanes) == expected
    added = _report(home, lanes, LANES)
    assert len(added) == 6
    appended = cp.load(CHAT)
    cp._LOADED.clear()
    assert cp.load(CHAT) == appended
    assert {entry["path"] for entry in added} <= cp.own_traced(_agent())
