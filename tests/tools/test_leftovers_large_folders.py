"""Large folders inside a recorded folder surface on their own whatever they are called: relift's dumps/, game/,
cache/ and run/ folders hold hundreds of GB and match no build-output name."""

from __future__ import annotations

import json
import subprocess
import time
import types

import pytest

from tools import created_paths as cp

CHAT = "chat-relift-big"
MB = 1024 * 1024


def _run(script):
    p = subprocess.run(["bash", "-c", script], capture_output=True, text=True, check=False)
    return p.returncode, p.stdout


@pytest.fixture()
def tree(tmp_path, monkeypatch):
    home = tmp_path / "home"
    root = home / "spare" / "relift"
    for d in ("dumps/oot", "dumps/mkw", "dumps/small", "lanes/x/wt/src", "lanes/x/game/cache/proj", "lanes/x/game/keep"):
        (root / d).mkdir(parents=True)
    (root / "dumps/oot/a.bin").write_bytes(b"x" * (3 * MB))
    (root / "dumps/mkw/a.bin").write_bytes(b"x" * (2 * MB))
    (root / "dumps/small/a.bin").write_bytes(b"x" * 10_000)
    (root / "lanes/x/wt/src/big.rs").write_bytes(b"x" * (5 * MB))  # a worktree: source, never a candidate
    (root / "lanes/x/game/cache/proj/o.o").write_bytes(b"x" * (6 * MB))  # one deep folder holds nearly everything
    (root / "lanes/x/game/keep/f").write_bytes(b"x" * 20_000)
    subprocess.run(["git", "init", "-q", str(root / "lanes/x/wt")], check=True)
    hh = tmp_path / "hermes"
    hh.mkdir()
    monkeypatch.setenv("HOME", str(home))
    monkeypatch.setenv("HERMES_HOME", str(hh))
    monkeypatch.setattr(cp, "agent_run", lambda agent: _run)
    monkeypatch.setattr(cp, "_live_below", lambda agent, data, finished: set())
    monkeypatch.setattr(cp, "MIN_INNER_BYTES", 1)
    monkeypatch.setattr(cp, "BIG_INNER_BYTES", MB)
    now = time.time()
    cp.store_dir().mkdir(parents=True, exist_ok=True)
    entries = [{"path": str(root / p), "by": CHAT, "tool": "terminal", "command": "mkdir", "time": now, "size": 0,
                "dir": True, "exists": True, "checked": now, "exact": True, "source": "command"}
               for p in ("dumps", "lanes/x")]
    cp._file(CHAT).write_text(json.dumps({"chat": CHAT, "tree": {}, "names": {}, "entries": entries}))
    return root


def _rows(tree):
    agent = types.SimpleNamespace(session_id=CHAT, _current_task_id="t1")
    return json.loads(cp.leftovers_tool("list", agent=agent))["entries"]


def test_large_folders_with_any_name_are_listed_largest_first(tree):
    inner = [r for r in _rows(tree) if r.get("inside")]
    paths = [r["path"] for r in inner]
    assert str(tree / "dumps/oot") in paths and str(tree / "dumps/mkw") in paths, paths
    assert str(tree / "dumps/small") not in paths
    assert paths.index(str(tree / "dumps/oot")) < paths.index(str(tree / "dumps/mkw"))
    sizes = [r["size"] for r in inner]
    assert sizes == sorted(sizes, reverse=True)


def test_the_folder_that_holds_the_size_is_listed_not_its_parents(tree):
    paths = [r["path"] for r in _rows(tree) if r.get("inside")]
    assert str(tree / "lanes/x/game/cache/proj") in paths, paths
    assert str(tree / "lanes/x/game") not in paths and str(tree / "lanes/x/game/cache") not in paths


def test_a_checkout_and_the_folders_around_it_are_never_listed(tree):
    paths = [r["path"] for r in _rows(tree) if r.get("inside")]
    assert not any(p == str(tree / "lanes/x") or p.startswith(str(tree / "lanes/x/wt")) for p in paths), paths


def test_a_large_folder_row_says_it_is_not_known_build_output(tree):
    row = next(r for r in _rows(tree) if r["path"] == str(tree / "dumps/oot"))
    assert "not recognised as build output" in row["note"]
    assert "regenerable build output" not in row["note"]
