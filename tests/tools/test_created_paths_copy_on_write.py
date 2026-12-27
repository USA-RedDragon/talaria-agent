import json
import time
from dataclasses import asdict
from hashlib import sha256
from types import SimpleNamespace

import pytest

import tools.created_paths as cp
from tools import approval_own_jobs

CHAT = "copy-on-write"
HOME = "/home/synthetic"
ROOT = f"{HOME}/item-00000"
LANE = SimpleNamespace(session_id=CHAT, _subagent_id="lane-00")
OWNER = SimpleNamespace(session_id=CHAT)
NOW = 10_000.0
COMMAND = f"git worktree add -b staging {ROOT}"
VOLUME = {"path": "docker-volume:local-data"}


def _seed():
    names = {f"lane-{i:02d}": f"Láne {i}" for i in range(60)}
    entries = [
        {"path": f"{HOME}/item-{i:05d}", "by": f"lane-{i % 60:02d}", "exists": True,
         "source": "file_tool", "size": i, "dir": False, "time": 42,
         "decision": {"action": "keep", "reason": "résultat", "time": NOW},
         "extra": {"tags": [{"values": ["original", i]}]}}
        for i in range(19_999)
    ]
    picked = entries[0]
    del picked["decision"]
    picked.update(dir=True, tool="terminal", command=COMMAND, source="command")
    picked["covered"] = [{**picked, "path": "file", "size": 3}]
    entries[1]["exists"] = False
    return {
        "chat": CHAT, "tree": dict.fromkeys(names, CHAT), "names": names, "entries": entries,
        "inner": {
            ROOT: {"checked": 1, "items": [{"path": f"{ROOT}/old-target", "size": cp.MIN_INNER_BYTES}]},
            f"{HOME}/other": {"checked": NOW, "items": []},
        },
        "home": HOME, "log": "base",
    }


@pytest.fixture
def warm_ledger(tmp_path, monkeypatch):
    monkeypatch.setenv("HERMES_HOME", str(tmp_path))
    monkeypatch.setattr(cp, "time", SimpleNamespace(time=lambda: NOW, monotonic=time.monotonic))
    monkeypatch.setattr(cp, "secrets", SimpleNamespace(token_hex=lambda _: "fixed-token"))
    monkeypatch.setattr(cp, "_running_subagents", set)
    monkeypatch.setattr(cp, "agent_run", lambda _: lambda _: (0, ""))
    monkeypatch.setattr(cp, "stat_paths", lambda _run, paths: {p: {"size": 9, "dir": True} for p in paths})
    monkeypatch.setattr(cp, "_scan_inner", lambda _run, folder: [{"path": f"{folder}/target", "size": cp.MIN_INNER_BYTES}])
    monkeypatch.setattr(approval_own_jobs, "_linked_worktree", lambda _: (ROOT, "staging"))
    path = cp._file(CHAT)
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(_seed(), ensure_ascii=False), encoding="utf-8")
    ledger = cp._ledger(CHAT)
    assert len(list(cp._all_entries(ledger.data))) == 20_000
    assert len(ledger.data["tree"]) == 60
    ledger.ix = ledger.take_index()
    return path, ledger.data


def _own_edit():
    job = approval_own_jobs.own_worktree_edit("write_file", {"path": f"{ROOT}/file"}, OWNER)
    return asdict(job) if job is not None else None


OPERATIONS = {
    "refresh": lambda: cp.refresh_now(LANE),
    "lane_entries": lambda: cp.lane_entries(LANE),
    "review": lambda: cp.review_request(CHAT),
    "volumes": lambda: cp._record_volumes(LANE, [VOLUME], "docker volume create local-data"),
    "own_edit": _own_edit,
}


@pytest.mark.parametrize("operation", OPERATIONS)
def test_warm_operation_only_copies_selected_rows(warm_ledger, monkeypatch, operation):
    max_calls = {"refresh": 30, "lane_entries": 2_800}.get(operation, 0)
    calls, clone_ns, depth = 0, 0, 0
    clone = cp._clone_json

    def measured(value):
        nonlocal calls, clone_ns, depth
        calls += 1
        outer = depth == 0
        if outer:
            start = time.thread_time_ns()
        depth += 1
        try:
            return clone(value)
        finally:
            depth -= 1
            if outer:
                clone_ns += time.thread_time_ns() - start

    monkeypatch.setattr(cp, "_clone_json", measured)
    start = time.thread_time_ns()
    OPERATIONS[operation]()
    cpu_ms = (time.thread_time_ns() - start) / 1_000_000
    clone_ms = clone_ns / 1_000_000
    print(f"calls={calls} clone={clone_ms:.3f}ms total={cpu_ms:.3f}ms (thread CPU, instrumented)")
    assert (calls <= max_calls, clone_ms < 10) == (True, True), (calls, clone_ms)


BASELINE_RESULT_SHA256 = {
    "refresh": "6486e714206198b612f8dee797b472a08d60d4a5ccff907e05b2e494e8aa1019",
    "lane_entries": "7e4e9197d7a14f279f5d1c80a38019dce599cd349b0f6f84f6135cce41082a00",
    "review": "5bbab6cdab7c87e9887e67e7671f50979d3accf59a9f9d9af048dc1a051eb18c",
    "volumes": "74234e98afe7498fb5daf1f36ac2d78acc339464f950703b8c019892f982b90b",
    "own_edit": "ffb4a5147891d157cf634f2a8bc5ab8e10d22d68e096a044aba12b83dc99cef7",
}


@pytest.mark.parametrize("operation", OPERATIONS)
def test_results_and_persisted_ledger_match_baseline_bytes(warm_ledger, operation):
    """Pin the exact outputs of 4fad1ccb46 with deterministic time and journal tokens."""
    path, _ = warm_ledger
    before = path.read_bytes()
    result = OPERATIONS[operation]()
    assert sha256(json.dumps(result, ensure_ascii=False).encode()).hexdigest() == BASELINE_RESULT_SHA256[operation]
    after = path.read_bytes()
    journal = cp._journal(path)
    journal_bytes = journal.read_bytes() if journal.exists() else b""
    if operation == "volumes":
        assert sha256(after).hexdigest() == "000026c71a82dfc90247fcbfe3da80b8ceb9fd1f7a4fca2658b8f01a4b105087"
    else:
        assert after == before
    if operation == "refresh":
        assert sha256(journal_bytes).hexdigest() == "4d0d8b969d80f4ac5ce971ba66c3d6e2bb3ef891ba52cb67cc3bcac520f419af"
    else:
        assert journal_bytes == b""


def test_returned_lane_and_refresh_rows_are_isolated(warm_ledger):
    _, prior = warm_ledger
    lane = cp.lane_entries(LANE)
    assert len(lane) == 334 and all(row["by"] == "lane-00" for row in lane)
    lane[0]["extra"]["tags"][0]["values"][0] = "private"
    lane[0]["covered"][0]["extra"]["tags"].clear()
    lane[1]["decision"]["reason"] = "private"
    row, = cp.refresh_now(LANE)
    assert row["path"] == ROOT and row["size"] == 9
    assert row["extra"]["tags"][0]["values"][0] == "original"
    row["covered"][0]["extra"]["tags"].clear()
    row["extra"]["tags"][0]["values"].clear()
    published = cp._snapshot(CHAT)
    assert prior["inner"][ROOT]["items"][0]["path"] == f"{ROOT}/old-target"
    assert published["inner"][ROOT]["items"][0]["path"] == f"{ROOT}/target"
    assert published["entries"][0]["extra"]["tags"][0]["values"] == ["original", 0]
    assert published["entries"][0]["covered"][0]["extra"]["tags"]
    assert published["entries"][60]["decision"]["reason"] == "résultat"
