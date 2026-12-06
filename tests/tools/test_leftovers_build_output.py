"""Inside a recorded folder (a lane's worktree, kept for its commits) the large regenerable subfolders show as
their own leftovers, so Tidy up can delete the build output and keep the source."""

from __future__ import annotations

import json
import subprocess
import time
import types

import pytest

from tools import created_paths as cp

CHAT = "chat-relift"


def _run(script):
    p = subprocess.run(["bash", "-c", script], capture_output=True, text=True, check=False)
    return p.returncode, p.stdout


@pytest.fixture()
def lane(tmp_path, monkeypatch):
    home = tmp_path / "home"
    lane = home / "spare" / "relift" / "lanes" / "gc"
    for d in ("target/debug", "runs/r1", "bins", "src", "gates/x86/ci-target-r12", "build-tracked", "dist"):
        (lane / d).mkdir(parents=True)
    (lane / "target/debug/big.rlib").write_bytes(b"x" * 300_000)
    (lane / "runs/r1/capture.rdc").write_bytes(b"x" * 200_000)
    (lane / "bins/a.bin").write_bytes(b"x" * 100_000)
    (lane / "gates/x86/ci-target-r12/o").write_bytes(b"x" * 50_000)
    (lane / "src/main.rs").write_text("fn main(){}")
    (lane / "build-tracked/build.rs").write_text("// tracked")
    (lane / "dist/out.js").write_bytes(b"x" * 80_000)
    (lane / ".gitignore").write_text("dist/\ntarget/\n")
    subprocess.run(["git", "-C", str(lane), "init", "-q"], check=True)
    subprocess.run(["git", "-C", str(lane), "add", "src", "build-tracked", ".gitignore"], check=True)
    hh = tmp_path / "hermes"
    hh.mkdir()
    monkeypatch.setenv("HOME", str(home))
    monkeypatch.setenv("HERMES_HOME", str(hh))
    monkeypatch.setattr(cp, "agent_run", lambda agent: _run)
    monkeypatch.setattr(cp, "_live_below", lambda agent, data, finished: set())
    monkeypatch.setattr(cp, "MIN_INNER_BYTES", 1)
    now = time.time()
    cp.store_dir().mkdir(parents=True, exist_ok=True)
    cp._file(CHAT).write_text(json.dumps({"chat": CHAT, "tree": {}, "names": {}, "entries": [{
        "path": str(lane), "by": CHAT, "tool": "terminal", "command": "git worktree add", "time": now, "size": 0,
        "dir": True, "exists": True, "checked": now, "exact": True, "source": "command",
        "decision": {"action": "keep", "reason": "unpushed commits", "by": CHAT, "time": now}}]}))
    return lane


def _agent():
    return types.SimpleNamespace(session_id=CHAT, _current_task_id="t1")


def test_listing_shows_build_output_inside_a_kept_folder_largest_first(lane):
    rows = json.loads(cp.leftovers_tool("list", agent=_agent()))["entries"]
    inner = [r for r in rows if r.get("inside") == str(lane)]
    paths = [r["path"] for r in inner]
    assert paths[:3] == [str(lane / "target"), str(lane / "runs"), str(lane / "bins")], paths
    assert str(lane / "gates/x86/ci-target-r12") in paths and str(lane / "dist") in paths  # by name; git-ignored
    assert str(lane / "src") not in paths and str(lane / "build-tracked") not in paths
    sizes = [r["size"] for r in inner]
    assert sizes == sorted(sizes, reverse=True)


def test_tidy_up_prompt_lists_the_build_output(lane):
    cp.leftovers_tool("list", agent=_agent())
    text = cp.review_request(CHAT)["text"]
    assert str(lane / "target") in text and "build output" in text


def test_build_output_deletes_and_the_source_stays(lane):
    out = cp.delete(_agent(), [str(lane / "target"), str(lane / "runs")])
    assert out["ok"], out
    assert not (lane / "target").exists() and (lane / "src/main.rs").exists() and (lane / ".git").exists()
    rows = json.loads(cp.leftovers_tool("list", agent=_agent()))["entries"]
    assert any(r["path"] == str(lane) for r in rows)
    assert str(lane / "target") not in [r["path"] for r in rows]


def test_rows_carry_the_regenerable_label_naming_the_parent(lane):
    rows = json.loads(cp.leftovers_tool("list", agent=_agent()))["entries"]
    row = next(r for r in rows if r["path"] == str(lane / "target"))
    assert f"regenerable build output inside {lane}" in row["note"]


def test_review_prompt_labels_each_item_and_says_keep_source(lane):
    cp.leftovers_tool("list", agent=_agent())
    text = cp.review_request(CHAT)["text"]
    assert f"regenerable build output inside {lane}" in text
    assert "keep" in text and "source" in text and "commits" in text


def test_end_of_task_notice_lists_the_build_output(lane):
    from tools.created_paths import notice_text
    agent = _agent()
    data = cp.load(CHAT)
    items = cp.pending(agent, data) or [e for e in data["entries"]]
    inner = cp.inner_items(agent, data, items, _run)
    text = notice_text(items, CHAT, inner=inner)
    assert str(lane / "target") in text and f"regenerable build output inside {lane}" in text
    assert "delete" in text and "source" in text


def test_untracked_large_dirs_in_a_worktree_are_listed(lane):
    (lane / "scratch").mkdir()
    (lane / "scratch/blob").write_bytes(b"x" * 60_000)
    rows = json.loads(cp.leftovers_tool("list", agent=_agent()))["entries"]
    assert str(lane / "scratch") in [r["path"] for r in rows]


def test_target_dash_star_and_dot_cache_match_by_name(lane):
    for d in ("target-x86", ".cache"):
        (lane / d).mkdir()
        (lane / d / "f").write_bytes(b"x" * 1000)
    paths = [r["path"] for r in json.loads(cp.leftovers_tool("list", agent=_agent()))["entries"]]
    assert str(lane / "target-x86") in paths and str(lane / ".cache") in paths


def test_sizing_stops_at_the_time_budget(lane, monkeypatch):
    calls = []

    def run(script):
        calls.append(script)
        return _run(script)

    clock = iter(range(0, 10_000, 100))
    monkeypatch.setattr(cp.time, "monotonic", lambda: next(clock))
    items = cp._scan_inner(run, str(lane), budget_s=150)
    assert items is not None and len(items) < 5  # out of time before every folder was sized


def test_sizes_are_cached_between_calls(lane):
    runs = []

    def run(script):
        runs.append(script)
        return _run(script)

    agent = _agent()
    data = cp.load(CHAT)
    entries = [e for e in data["entries"]]
    cp.inner_items(agent, data, entries, run)
    n = len(runs)
    cp.inner_items(agent, cp.load(CHAT), entries, run)
    assert n > 0 and len(runs) == n
