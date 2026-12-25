"""Loading a chat's record proves each entry (kernel mounts dropped, legacy entries given a source). A record
rewritten by a fold or another process must not prove its unchanged entries again, and the result must match
proving every entry from scratch."""

from __future__ import annotations

import copy
import json
import os
from types import SimpleNamespace

import pytest

import tools.created_paths as cp

HOME = "/home/u"
MOUNTS = (
    "proc /proc proc rw 0 0\nsysfs /sys sysfs rw 0 0\ndevtmpfs /dev devtmpfs rw 0 0\n"
    "tmpfs /run tmpfs rw 0 0\n/dev/nvme0n1p2 / ext4 rw 0 0\ntmpfs /home/u/scratch tmpfs rw 0 0\n"
)
SCRATCH_PROC = MOUNTS + "proc /home/u/scratch proc rw 0 0\n"


@pytest.fixture()
def store(tmp_path, monkeypatch):
    monkeypatch.setenv("HERMES_HOME", str(tmp_path / "hermes"))
    monkeypatch.setattr(cp, "_mount_table", lambda: MOUNTS)
    _cold()
    yield
    _cold()


def _cold():
    cp._LOADED.clear()
    getattr(cp, "_PROOFS", {}).clear()
    clear = getattr(getattr(cp, "_pseudo_path", None), "cache_clear", None)
    if clear is not None:
        clear()


def _write(key, entries):
    path = cp._file(key)
    path.parent.mkdir(parents=True, exist_ok=True)
    before = path.stat().st_mtime_ns if path.exists() else 0
    path.write_text(json.dumps({"chat": key, "entries": entries, "tree": {}, "names": {}, "home": HOME}),
                    encoding="utf-8")
    st = path.stat()
    if st.st_mtime_ns <= before:
        os.utime(path, ns=(st.st_atime_ns, before + 1000))


def _traced(n, start=0):
    return [{"path": f"{HOME}/w/lane-{i}", "exists": True, "exact": True, "by": "chat", "source": "trace",
             "time": i} for i in range(start, start + n)]


def _mixed(odd=True):
    rows = [
        *_traced(6),
        {"path": "/proc/self/fd/3", "source": "trace", "time": 100},
        {"path": "/run/user/1000/x", "source": "command", "time": 101},
        {"path": f"{HOME}/scratch/a", "source": "trace", "time": 102},
        {"path": f"{HOME}/w/made", "tool": "terminal", "command": f"mkdir {HOME}/w/made", "time": 103},
        {"path": f"{HOME}/w/seen", "tool": "terminal", "command": "echo hi", "time": 104},
        {"path": f"{HOME}/w/loose", "tool": "terminal", "command": f"touch {HOME}/w/loose", "exact": False,
         "time": 105},
        {"path": f"{HOME}/w/edit", "tool": "write_file", "time": 106},
        {"path": f"{HOME}/w/odd", "source": "guess", "tool": "patch", "time": 107},
    ]
    return rows + [{"path": ["not", "a", "path"], "source": "trace", "time": 108}, "junk"] if odd else rows


def _reference(entries, table):
    out, dropped = [], 0
    for e in copy.deepcopy(entries):
        if not isinstance(e, dict) or cp.is_pseudo_path(e.get("path"), table):
            dropped += 1
            continue
        if e.get("source") not in cp.SOURCES:
            source = cp._legacy_source(e)
            if not source:
                dropped += 1
                continue
            e["source"] = source
        out.append(e)
    return out, dropped


def _kept(key):
    return {str(e["path"]): e["source"] for e in cp._all_entries(cp.load(key))}


def _expected(entries, table):
    out, _ = _reference(entries, table)
    return {str(e["path"]): e["source"] for e in out}


def test_a_rewritten_record_proves_only_its_new_entries(store, monkeypatch):
    entries = _traced(20_000)
    _write("chat", entries)
    calls = []
    real = cp.is_pseudo_path
    monkeypatch.setattr(cp, "is_pseudo_path", lambda *a: calls.append(1) or real(*a))
    assert len(cp.load("chat")["entries"]) == 20_000
    first = len(calls)
    assert first >= 20_000
    calls.clear()
    _write("chat", entries + _traced(1, start=20_000))
    assert len(cp.load("chat")["entries"]) == 20_001
    assert len(calls) <= 5


def test_reloads_match_proving_from_scratch(store, monkeypatch):
    steps = []
    entries = _mixed()
    steps.append((entries, MOUNTS))
    entries = entries + _traced(3, start=50) + [
        {"path": f"{HOME}/w/made2", "tool": "terminal", "command": f"mkdir -p {HOME}/w/made2/x", "time": 200}]
    steps.append((entries, MOUNTS))
    changed = copy.deepcopy(entries)
    changed[0]["source"] = "guess"
    changed[1].update(source=None, tool="terminal", command=f"mkdir {changed[1]['path']}")
    changed[9]["command"] = "echo bye"
    changed[10]["command"] = f"mkdir {HOME}/w/seen"
    steps.append((changed, MOUNTS))
    steps.append((changed, SCRATCH_PROC))
    steps.append((_traced(4, start=900) + [{"path": "/sys/x", "source": "trace"}], SCRATCH_PROC))
    steps.append((_mixed(), MOUNTS))
    for raw, table in steps:
        monkeypatch.setattr(cp, "_mount_table", lambda t=table: t)
        _write("chat", raw)
        warm = _kept("chat")
        assert warm == _expected(raw, table)
        _cold()
        assert _kept("chat") == warm


def test_a_changed_mount_table_reproves_an_unchanged_record(store, monkeypatch):
    raw = _mixed()
    _write("chat", raw)
    assert f"{HOME}/scratch/a" in _kept("chat")
    monkeypatch.setattr(cp, "_mount_table", lambda: SCRATCH_PROC)
    _write("chat", raw)
    assert _kept("chat") == _expected(raw, SCRATCH_PROC)
    assert f"{HOME}/scratch/a" not in _kept("chat")


def test_journal_appends_and_folds_keep_parity(store, monkeypatch):
    _write("chat", _mixed(odd=False))
    _kept("chat")
    agent = SimpleNamespace(session_id="chat")
    cp.record(agent, [{"path": f"{HOME}/w/new-{i}"} for i in range(3)], "write_file")
    warm = _kept("chat")
    assert {f"{HOME}/w/new-{i}" for i in range(3)} <= set(warm)
    cp._LOADED.clear()
    assert _kept("chat") == warm
    cp.compact("chat")
    cp._LOADED.clear()
    assert _kept("chat") == warm
    _cold()
    assert _kept("chat") == warm


def test_proven_entries_without_a_chat_matches_the_reference(store, monkeypatch):
    for table in (MOUNTS, SCRATCH_PROC):
        raw = _mixed()
        mine = copy.deepcopy(raw)
        monkeypatch.setattr(cp, "_mount_table", lambda t=table: t)
        out, dropped = cp._proven_entries(mine)
        ref, ref_dropped = _reference(raw, table)
        assert out == ref and dropped == ref_dropped


@pytest.mark.parametrize("path", ["/home/u/scratch/a", "/home/u/scratch", "/home/u/scratch/../w/x",
                                  "/home/u//scratch/b", "/proc/1", "relative/proc", 7, None])
def test_pseudo_answers_follow_the_table_given(store, monkeypatch, path):
    for _ in range(2):
        plain = cp.is_pseudo_path(path, MOUNTS)
        proc = cp.is_pseudo_path(path, SCRATCH_PROC)
        monkeypatch.setattr(cp, "_mount_table", lambda: SCRATCH_PROC)
        assert cp.is_pseudo_path(path) is proc
        monkeypatch.setattr(cp, "_mount_table", lambda: MOUNTS)
        assert cp.is_pseudo_path(path) is plain
    norm = path if not isinstance(path, str) else os.path.normpath(path)
    expect_proc = isinstance(path, str) and path.startswith("/") and (
        norm.startswith("/proc") or norm == "/home/u/scratch" or norm.startswith("/home/u/scratch/"))
    assert proc is expect_proc
    assert plain is (isinstance(path, str) and path.startswith("/") and norm.startswith("/proc"))
