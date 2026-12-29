import json
import os
import shlex
import shutil
import subprocess
import time
from types import SimpleNamespace

from tools import created_paths as cp


def test_sparse_list_replays_forty_lanes_without_rescanning_the_ledger(tmp_path, monkeypatch):
    chat = "sparse-replay"
    home = tmp_path / "device"
    home.mkdir()
    monkeypatch.setenv("HERMES_HOME", str(tmp_path / "hermes"))
    clock = [10_000.0]
    monkeypatch.setattr(cp, "time", SimpleNamespace(time=lambda: clock[0], monotonic=time.monotonic))
    lanes = [f"sa-{i:02d}" for i in range(40)]
    tree = {lane: chat if i % 2 == 0 else lanes[i - 1] for i, lane in enumerate(lanes)}
    tree.pop(lanes[-2])
    names = {lane: f"Banc d’essai {lane}" for lane in lanes}
    agents = {lane: SimpleNamespace(session_id=f"session-{lane}", _subagent_id=lane, _parent_subagent_id=tree.get(lane),
                                    _inherited_conversation_id=chat, _delegate_goal=names[lane]) for lane in lanes}
    roots, children, files = {}, {}, {}
    rows = [{"path": str(home / "unrelated" / str(i)), "by": chat, "source": "file_tool",
             "size": 1, "exists": i % 4 == 0, "time": 9000} for i in range(20_000)]
    for lane in reversed(lanes):
        roots[lane] = root = home / lane
        root.mkdir()
        children[lane] = child = root / "covered 'é'"
        files[lane] = lone = home / f"{lane} égal"
        child.write_text("covered", encoding="utf-8")
        lone.write_text("output", encoding="utf-8")
        fields = {"by": lane, "source": "trace", "tool": "terminal", "uid": 1000,
                  "sudo": lane == lanes[1], "command": "make all", "size": 64, "time": 9000}
        rows.extend(({**fields, "path": str(root), "dir": True},
                     {**fields, "path": str(lone), "dir": False},
                     {**fields, "path": str(child), "dir": False}))
    record = cp._file(chat)
    record.parent.mkdir(parents=True)
    record.write_text(json.dumps({"entries": rows, "tree": tree, "names": names, "home": str(home),
                                  "log": "sparse", "trace_paths_omitted": {lane: 2 for lane in lanes}}),
                      encoding="utf-8")
    cp._ledger(chat)
    walks = []
    real_records = cp.cold.records

    def counted_records(entries):
        walks.append(len(entries))
        return real_records(entries)

    monkeypatch.setattr(cp.cold, "records", counted_records)
    probes = []
    bin_dir = tmp_path / "bin"
    bin_dir.mkdir()
    for cmd in ("awk", "basename", "cut", "dirname", "du", "find", "git", "head", "sort", "tail", "timeout", "tr", "wc"):
        if executable := shutil.which(cmd):
            (bin_dir / cmd).symlink_to(executable)
    bash = shutil.which("bash")
    assert bash

    def shell(script):
        if script.startswith("for p in "):
            probes.append(shlex.split(script.partition("; do ")[0][len("for p in "):]))
        result = subprocess.run([bash, "-c", 'cd -- "$HOME" || exit 1\n' + script], check=False,
                                env={**os.environ, "HOME": str(home), "PATH": str(bin_dir)},
                                capture_output=True, text=True, timeout=10)
        return result.returncode, result.stdout

    monkeypatch.setattr(cp, "agent_run", lambda agent: shell)
    removed_lane = lanes[0]
    removed_child = children[removed_lane]
    for wave in range(2):
        if wave:
            removed_child.unlink()
            clock[0] += 86400
        for i, lane in enumerate(lanes):
            members = [lanes[i + 1], lane] if i % 2 == 0 else [lane]
            expected_paths = [str(path) for member in members for path in (roots[member], files[member])]
            expected_stat = [str(path) for member in members
                             for path in (roots[member], children[member], files[member])]
            before = len(probes)
            listed = json.loads(cp.leftovers_tool(agent=agents[lane]))
            assert probes[before:] == [expected_stat]
            assert listed["ok"] and listed["chat"] == chat
            assert listed["count"] == len(expected_paths)
            assert listed["total_size"] == 64 * len(expected_paths)
            assert listed["trace_paths_omitted"] == 2 * len(members)
            entries = listed["entries"]
            assert [e["path"] for e in entries] == expected_paths
            assert [e["by"] for e in entries] == [member for member in members for _ in range(2)]
            assert all(e["goal"] == names[e["by"]] and e["mine"] == (e["by"] == lane) for e in entries)
            assert all(e.get("sudo", False) == (e["by"] == lanes[1]) for e in entries)
    key = str(removed_child)
    assert cp._row_index(cp._ledger(chat))[key]["exists"] is False
    assert 0 < sum(walks) <= 4 * len(rows)


def test_listing_rechecks_lane_membership_after_metadata_only_replay(tmp_path, monkeypatch):
    chat, first, second, child = "moving-lane", "sa-first", "sa-second", "sa-child"
    path = str(tmp_path / "created")
    monkeypatch.setenv("HERMES_HOME", str(tmp_path / "hermes"))
    monkeypatch.setattr(cp, "agent_run", lambda agent: None)
    record = cp._file(chat)
    record.parent.mkdir(parents=True)
    data = {"entries": [{"path": path, "by": child, "source": "file_tool", "size": 3}],
            "tree": {first: chat, second: chat, child: first}, "names": {child: "old name"}, "log": "moving"}
    record.write_text(json.dumps(data), encoding="utf-8")

    def listed(lane):
        agent = SimpleNamespace(session_id=chat, _subagent_id=lane)
        return [(e["path"], e["goal"]) for e in json.loads(cp.leftovers_tool(agent=agent))["entries"]]

    assert listed(first) == [(path, "old name")]
    assert listed(second) == []

    def append(**metadata):
        with cp._locked(record) as fd:
            os.write(fd, json.dumps({"log": data["log"], **metadata}).encode() + b"\n")

    append(names={child: "new name"})
    assert listed(first) == [(path, "new name")]
    assert listed(second) == []
    append(tree={**data["tree"], child: second})
    assert listed(first) == []
    assert listed(second) == [(path, "new name")]
