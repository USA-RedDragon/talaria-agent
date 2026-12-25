from __future__ import annotations

import json
import os

import pytest

from hermes_cli import goals

SID = "sid-files-since"


@pytest.fixture
def hermes_home(tmp_path, monkeypatch):
    home = tmp_path / ".hermes"
    home.mkdir()
    monkeypatch.setenv("HERMES_HOME", str(home))
    monkeypatch.setattr(goals, "_get_session_db", lambda: None)
    yield home


def _write(store, entries, token="t1"):
    (store / f"{SID}.json").write_text(json.dumps({"chat": SID, "log": token, "entries": entries}))


def _entry(path, time):
    return {"path": path, "time": time, "source": "file_tool", "tool": "write_file"}


def _append(store, rows, token="t1"):
    with open(store / f"{SID}.log", "a", encoding="utf-8") as f:
        f.write(json.dumps({"log": token, "put": rows}) + "\n")


def _baseline(key, since):
    from tools import created_paths
    return sum(1 for e in created_paths.load(key)["entries"]
               if isinstance(e, dict) and float(e.get("time") or 0.0) >= since)


def _check(since_values):
    for since in since_values:
        assert goals._chat_files_since(SID, since) == _baseline(SID, since)


def test_files_since_clones_no_ledger_rows(hermes_home, monkeypatch):
    from tools import created_paths

    store = hermes_home / "created_paths"
    store.mkdir()
    _write(store, [_entry(f"/w/f{n}", 100.0 + n) for n in range(200)])
    assert goals._chat_files_since(SID, 150.0) == 150
    cloned = []
    real = created_paths._clone_json

    def counted(value):
        cloned.append(1)
        return real(value)

    monkeypatch.setattr(created_paths, "_clone_json", counted)
    for since in (0.0, 150.0, 299.0, 400.0):
        goals._chat_files_since(SID, since)
    assert cloned == []


def test_files_since_matches_a_full_load_across_appends_and_rewrites(hermes_home):
    store = hermes_home / "created_paths"
    store.mkdir()
    sinces = (0.0, 100.0, 150.0, 250.0, 1000.0)
    _write(store, [_entry("/w/a", 100.0), _entry("/w/b", 200.0), {"path": "/w/c", "source": "file_tool",
                                                                    "tool": "write_file"}])
    _check(sinces)
    assert goals._chat_files_since(SID, 0.0) == 3
    _append(store, [_entry("/w/d", 300.0)])
    _check(sinces)
    assert goals._chat_files_since(SID, 250.0) == 1
    _append(store, [_entry("/w/e", 400.0), _entry("/w/f", 50.0)])
    _check(sinces)
    assert goals._chat_files_since(SID, 0.0) == 6
    _write(store, [_entry("/w/g", 500.0)], token="t2")
    st = (store / f"{SID}.json").stat()
    os.utime(store / f"{SID}.json", ns=(st.st_atime_ns, st.st_mtime_ns + 10_000_000))
    (store / f"{SID}.log").write_text("")
    _check(sinces)
    assert goals._chat_files_since(SID, 0.0) == 1
    (store / f"{SID}.json").unlink()
    _check(sinces)
    assert goals._chat_files_since(SID, 0.0) == 0


def test_files_since_counts_the_lineage_root_ledger_too(hermes_home, monkeypatch):
    import agent.prompt_cache_scope as scope

    store = hermes_home / "created_paths"
    store.mkdir()
    _write(store, [_entry("/w/a", 100.0)])
    (store / "root-sid.json").write_text(json.dumps({"chat": "root-sid", "entries": [
        _entry("/w/r1", 90.0), _entry("/w/r2", 200.0)]}))
    monkeypatch.setattr(goals, "_get_session_db", lambda: object())
    monkeypatch.setattr(scope, "_lineage_root", lambda sid, db, persistence=None: "root-sid")
    assert goals._chat_files_since(SID, 0.0) == 3
    assert goals._chat_files_since(SID, 95.0) == 2
    assert goals._chat_files_since(SID, 150.0) == 1
