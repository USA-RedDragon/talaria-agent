import json
from types import SimpleNamespace

import pytest

import tools.created_paths as cp


def _seed(home, n):
    entries = []
    for i in range(n):
        root = f"{home}/lane-{i}"
        base = {"by": "chat", "source": "trace", "uid": 1000, "exact": True, "exists": True, "time": i,
                "tool": "terminal", "command": f"GOCACHE={root}/go make {i}"}
        entries.append({**base, "path": root, "dir": True, "size": i})
        entries.append({**base, "path": f"{root}/inner", "dir": False, "size": 1})
    data = {"chat": "chat", "entries": entries, "tree": {"sa-1": "chat"}, "names": {"sa-1": "task"},
            "home": str(home)}
    path = cp._file("chat")
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(data), encoding="utf-8")


@pytest.fixture
def ledger(tmp_path, monkeypatch):
    monkeypatch.setenv("HERMES_HOME", str(tmp_path / "hermes"))
    home = tmp_path / "home"
    _seed(home, 300)
    cp._LOADED.clear()
    return home


def _counting(monkeypatch):
    counts = {"reads": 0, "writes": 0}
    load, save = cp._load_uncached, cp._save_compact
    write = getattr(cp, "_write_base", None)

    def counted_load(key, empty):
        counts["reads"] += 1
        return load(key, empty)

    def counted_save(key, data, entries, *rest):
        counts["writes"] += 1
        return (write or save)(key, data, entries, *rest)

    monkeypatch.setattr(cp, "_load_uncached", counted_load)
    monkeypatch.setattr(cp, "_write_base" if write else "_save_compact", counted_save)
    return counts


def _fresh():
    cp._LOADED.clear()
    return cp.load("chat")


def _body(data):
    return {k: v for k, v in data.items() if k != "log"}


def test_a_record_neither_reads_nor_rewrites_the_whole_ledger(ledger, monkeypatch):
    agent = SimpleNamespace(session_id="chat", _subagent_id="sa-2", _delegate_goal="build it")
    cp.record(agent, [{"path": f"{ledger}/first", "size": 1}], "write_file")
    cp.load("chat")
    counts = _counting(monkeypatch)
    for i in range(40):
        cp.record(agent, [{"path": f"{ledger}/lane-{i}/new-{i}", "dir": False, "size": 5000 + i, "uid": 1000,
                           "sudo": i % 2 == 0}], "terminal", f"make {i}", source="trace")
        cp.after_write("write_file", {}, {})
        cp.record(agent, [{"path": f"{ledger}/top-{i}", "dir": True, "size": 1}], "write_file")
        cp.load_listing("chat")
    assert counts == {"reads": 0, "writes": 0}


def test_journal_replays_to_the_same_ledger_as_a_full_rewrite(ledger):
    sub = SimpleNamespace(session_id="chat", _subagent_id="sa-2", _parent_subagent_id="sa-1", _delegate_goal="x")
    root = SimpleNamespace(session_id="chat")
    for i in range(30):
        cp.record(sub, [{"path": f"{ledger}/lane-{i}/n{i}", "size": 9999, "uid": 1000, "sudo": True}],
                  "terminal", "cmd", source="trace")
        cp.record(root, [{"path": f"{ledger}/lane-{i}", "size": 7}], "terminal", "cmd", source="trace")
        cp.record(sub, [{"path": f"{ledger}/gone-{i}", "gone": True, "uid": 1000}], "terminal", "c",
                  source="trace", trace_paths_omitted=1)
    live = cp.load("chat")
    listing = cp.load_listing("chat")
    replayed = _fresh()
    assert replayed == live
    assert cp.load_listing("chat") == listing
    cp.compact("chat")
    assert cp._journal(cp._file("chat")).stat().st_size == 0
    assert _body(_fresh()) == _body(live)
    cp._save("chat", cp.load("chat"))
    assert _body(_fresh()) == _body(live)
    assert live["tree"]["sa-2"] == "sa-1" and live["trace_paths_omitted"]["sa-2"] == 30
    assert cp.decide(sub, [f"{ledger}/lane-3/n3"], "keep", "the work product")["ok"]
    assert next(e for e in _fresh()["entries"] if e["path"] == f"{ledger}/lane-3/n3")["decision"]["action"] == "keep"


def test_another_process_sees_journal_appends_and_a_torn_line_is_ignored(ledger):
    agent = SimpleNamespace(session_id="chat")
    cp.load("chat")
    cp.record(agent, [{"path": f"{ledger}/a", "size": 1}], "write_file")
    cp._LOADED.clear()
    assert f"{ledger}/a" in {e["path"] for e in cp.load("chat")["entries"]}
    with open(cp._journal(cp._file("chat")), "a", encoding="utf-8") as f:
        f.write('{"log": "x", "put": [')
    cp._LOADED.clear()
    assert f"{ledger}/a" in {e["path"] for e in cp.load("chat")["entries"]}
    cp.record(agent, [{"path": f"{ledger}/b", "size": 1}], "write_file")
    cp._LOADED.clear()
    paths = {e["path"] for e in cp.load("chat")["entries"]}
    assert {f"{ledger}/a", f"{ledger}/b"} <= paths


def test_the_journal_is_folded_into_the_ledger_now_and_then(ledger, monkeypatch):
    agent = SimpleNamespace(session_id="chat")
    counts = _counting(monkeypatch)
    for i in range(400):
        cp.record(agent, [{"path": f"{ledger}/many/{i}", "size": 1}], "write_file")
    assert 1 <= counts["writes"] <= 8
    assert cp._journal(cp._file("chat")).stat().st_size < 200_000
    assert len(_fresh()["entries"]) == 300 + 400


def test_cache_roots_of_a_command_are_parsed_once(monkeypatch):
    calls = []
    from tools.created_paths import cache_paths
    real = cache_paths.split_words
    monkeypatch.setattr(cache_paths, "split_words", lambda c: calls.append(c) or real(c))
    cp._command_roots.cache_clear()
    cache_paths._command_plan.cache_clear()
    expected = frozenset(cache_paths.command_cache_roots("GOCACHE=/w/go make", "/home/u"))
    for _ in range(5):
        assert cp._command_roots("GOCACHE=/w/go make", "/home/u") == expected
        assert cp._command_roots("GOCACHE=/w/go make", "/home/v") == frozenset(
            cache_paths.command_cache_roots("GOCACHE=/w/go make", "/home/v"))
    assert len(calls) == 1

_WRITER = """
import sys
from types import SimpleNamespace
import tools.created_paths as cp
agent = SimpleNamespace(session_id="chat", _subagent_id=sys.argv[1], _delegate_goal=sys.argv[1])
for i in range(150):
    cp.record(agent, [{"path": f"{sys.argv[2]}/{sys.argv[1]}-{i}", "size": 1}], "write_file")
"""


def test_writers_in_other_processes_lose_nothing(ledger):
    import os
    import subprocess
    import sys
    env = {**os.environ, "PYTHONPATH": os.getcwd()}
    procs = [subprocess.Popen([sys.executable, "-c", _WRITER, f"sa-{n}", str(ledger)], env=env) for n in range(3)]
    assert [p.wait(120) for p in procs] == [0, 0, 0]
    data = _fresh()
    paths = {e["path"] for e in data["entries"]}
    assert all(f"{ledger}/sa-{n}-{i}" in paths for n in range(3) for i in range(150))
    assert {f"sa-{n}" for n in range(3)} <= set(data["tree"])
