from __future__ import annotations

import json
import os
import subprocess
from types import SimpleNamespace

import pytest

from tools import created_paths as cp


CHAT = "test-leftovers-compaction"
ROOT = "/w/lanes/first"


@pytest.fixture(autouse=True)
def isolated_store(tmp_path, monkeypatch):
    monkeypatch.setenv("HERMES_HOME", str(tmp_path / "hermes"))
    monkeypatch.setattr(cp, "agent_run", lambda agent: None)


@pytest.fixture()
def local_backend(tmp_path, monkeypatch):
    def run(script):
        proc = subprocess.run(["bash", "-c", script], capture_output=True, text=True, check=False,
                              env={**os.environ, "HOME": str(tmp_path)})
        return proc.returncode, proc.stdout

    monkeypatch.setattr(cp, "agent_run", lambda agent: run)


def agent(by=CHAT):
    return SimpleNamespace(session_id=CHAT, _inherited_conversation_id=CHAT,
                           _subagent_id=None if by == CHAT else by)


def entry(path, **fields):
    return {"path": path, "source": "file_tool", "by": CHAT, "size": 1, **fields}


def write_legacy(entries, **fields):
    target = cp._file(CHAT)
    target.parent.mkdir(parents=True)
    target.write_text(json.dumps({"entries": entries, **fields}), encoding="utf-8")
    return target


def test_record_beyond_the_old_cap_keeps_every_live_path(monkeypatch):
    paths = [f"/w/lanes/{i}" for i in range(2001)]
    monkeypatch.setattr(cp.time, "time", lambda: 1)
    cp.record(agent(), [{"path": paths[0]}], "write_file")
    monkeypatch.setattr(cp.time, "time", lambda: 2)
    cp.record(agent(), [{"path": path} for path in paths[1:]], "write_file")
    assert {e["path"] for e in cp.load(CHAT)["entries"]} == set(paths)


def test_record_folds_redundant_descendants_into_the_proven_directory():
    cp.record(agent(), [{"path": f"{ROOT}/out", "size": 30}], "write_file")
    cp.record(agent(), [{"path": ROOT, "dir": True, "size": 10}], "write_file")
    assert [(e["path"], e["by"], e["size"]) for e in cp.load(CHAT)["entries"]] == [(ROOT, CHAT, 30)]


def test_load_compacts_an_old_over_cap_record_without_losing_live_paths():
    paths = [f"/w/lanes/{i}" for i in range(2001)]
    children = [entry(f"{ROOT}/out/deep/build", size=3), entry(f"{ROOT}/out", dir=True, size=2)]
    target = write_legacy([*children, *[entry(path) for path in paths], entry(ROOT, dir=True)])
    data = cp.load(CHAT)
    assert {e["path"]: e["size"] for e in data["entries"]} == {**dict.fromkeys(paths, 1), ROOT: 3}
    assert len(json.loads(target.read_text())["entries"]) == 2004
    cp.record(agent(), [{"path": "/w/lanes/next"}], "write_file")
    assert len(json.loads(target.read_text())["entries"]) == 2003


def test_compaction_preserves_decision_exceptions_and_subagent_lanes():
    keep = {"action": "keep", "by": "child", "reason": "work product", "time": 100}
    hand_over = {**keep, "handed_over": True}
    records = [entry(ROOT, dir=True, by="child"), entry(f"{ROOT}/out", by="child"),
               entry(f"{ROOT}/kept", by="child", decision=keep),
               entry(f"{ROOT}/handed", by="child", decision=hand_over),
               entry(f"{ROOT}/user-kept", by="child", user="keep"),
               entry(f"{ROOT}/gone", by="child", exists=False, deleted_by="child"),
               entry(f"{ROOT}/sibling", by="sibling")]
    tree = {"child": "parent", "parent": CHAT, "sibling": CHAT}
    names = {"parent": "Parent", "child": "Builder", "sibling": "Check"}
    write_legacy(records, tree=tree, names=names)
    cp.record(agent(), [{"path": "/w/independent"}], "write_file")
    data = cp.load(CHAT)
    assert data["tree"] == tree and data["names"] == names
    assert [e["path"] for e in cp.lane_entries(agent("sibling"), data)] == [f"{ROOT}/sibling"]
    by_path = {e["path"]: e for e in cp.lane_entries(agent("parent"), data)}
    assert set(by_path) == {e["path"] for e in records if e["by"] == "child" and e["path"] != f"{ROOT}/out"}
    assert by_path[f"{ROOT}/kept"]["decision"] == keep
    assert by_path[f"{ROOT}/handed"]["decision"] == hand_over
    assert by_path[f"{ROOT}/user-kept"]["user"] == "keep"
    assert by_path[f"{ROOT}/gone"]["deleted_by"] == "child" and not by_path[f"{ROOT}/gone"]["exists"]


def test_list_totals_cover_live_paths_off_page_without_counting_descendants_twice():
    paths = [entry(f"/w/lanes/{i}", size=i + 1) for i in range(2001)]
    write_legacy([*paths, entry(ROOT, dir=True, size=10), entry(f"{ROOT}/out", size=5),
                  entry("/w/gone", exists=False, size=9)])
    listed = json.loads(cp.leftovers_tool(agent=agent()))
    assert len(listed["entries"]) < len(paths)
    assert listed["total_size"] == sum(e["size"] for e in paths) + 10


@pytest.mark.parametrize("parent_first", [False, True])
def test_compacted_directory_delete_removes_only_individually_tracked_paths(tmp_path, local_backend, parent_first):
    folder = tmp_path / "generated"
    folder.mkdir()
    tracked, untracked = folder / "tracked", folder / "untracked"
    tracked.touch()
    untracked.touch()

    items = [{"path": str(tracked)}, {"path": str(folder), "dir": True}]
    for item in reversed(items) if parent_first else items:
        cp.record(agent(), [item], "write_file")
    cp.compact(CHAT)
    stored = json.loads(cp._file(CHAT).read_text())["entries"]
    assert [e["path"] for e in stored] == [str(folder)]
    assert stored[0]["exact"] is False
    assert [e["path"] for e in stored[0]["covered"]] == [tracked.name]
    result = cp.delete(agent(), [str(folder)])
    assert result["deleted"] == [str(tracked)] and str(folder) in result["refused"]
    assert untracked.is_file()


def test_user_keep_on_a_compacted_parent_protects_the_child(tmp_path, local_backend):
    folder = tmp_path / "kept"
    folder.mkdir()
    child = folder / "child"
    child.touch()

    cp.record(agent(), [{"path": str(folder), "dir": True}, {"path": str(child)}], "write_file")
    assert cp.user_mark(CHAT, [str(folder)], kept=True) == [str(folder)]
    result = cp.delete(agent(), [str(child)])
    assert not result["deleted"] and str(child) in result["refused"]
    assert child.is_file()


def test_inner_path_does_not_inherit_ownership_through_another_lane(tmp_path, local_backend):
    folder = tmp_path / "generated"
    sibling = folder / "sibling"
    sibling.mkdir(parents=True)
    nested = sibling / "their-output"
    nested.touch()

    cp.record(agent("owner"), [{"path": str(folder), "dir": True}], "write_file")
    cp.record(agent("sibling"), [{"path": str(sibling), "dir": True}], "write_file")
    result = cp.delete(agent("owner"), [str(nested)])
    assert not result["deleted"] and result["unknown"] == [str(nested)]
    assert nested.is_file()


@pytest.mark.parametrize("foreign", [True, False])
def test_direct_delete_checks_the_tracked_ancestor_lane(tmp_path, local_backend, monkeypatch, foreign):
    folder = tmp_path / "generated"
    folder.mkdir()
    nested = folder / "output"
    nested.touch()

    monkeypatch.setattr(cp, "_running_subagents", lambda: {"builder"} if not foreign else set())
    cp.record(agent("builder"), [{"path": str(folder), "dir": True}], "write_file")
    caller = agent("sibling") if foreign else agent()
    cp.record(caller, [{"path": str(nested)}], "write_file")
    result = cp.delete(caller, [str(nested)])
    assert not result["deleted"] and str(nested) in result["refused"]
    assert nested.is_file()
    if not foreign:
        cp.mark_finished(agent("builder"))
        monkeypatch.setattr(cp, "_running_subagents", set)
        assert str(nested) in {e["path"] for e in cp.pending(caller)}


def test_recording_a_larger_size_for_an_already_compacted_child_updates_the_root():
    separate = f"{ROOT}/out"
    cp.record(agent(), [{"path": separate, "size": 4}], "write_file")
    cp.record(agent(), [{"path": ROOT, "dir": True, "size": 5}], "write_file")
    cp.record(agent(), [{"path": separate, "size": 50}], "write_file")
    assert [(e["path"], e["size"]) for e in cp.load(CHAT)["entries"]] == [(ROOT, 50)]


def test_one_directory_wide_decision_does_not_unfold_its_children():
    child = f"{ROOT}/out"
    cp.record(agent(), [{"path": ROOT, "dir": True}, {"path": child}], "write_file")
    assert set(cp.decide(agent(), [ROOT], "hand_over", "build results")["decided"]) == {ROOT, child}
    rows = cp.load(CHAT)["entries"]
    assert [e["path"] for e in rows] == [ROOT]
    assert rows[0]["decision"] == rows[0]["covered"][0]["decision"]
