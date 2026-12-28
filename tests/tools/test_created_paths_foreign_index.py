import itertools
import json
import os
import random
import subprocess
import sys
from pathlib import Path
from types import SimpleNamespace

import pytest

import tools.created_paths as cp

CHAT = "chat"
OTHERS = 400
ROWS = 50
REPO = Path(__file__).resolve().parents[2]


@pytest.fixture
def store(tmp_path, monkeypatch):
    monkeypatch.setenv("HERMES_HOME", str(tmp_path / "hermes"))
    tick = itertools.count(1000)
    monkeypatch.setattr(cp.time, "time", lambda: next(tick))
    cp._LOADED.clear()
    yield tmp_path
    cp._LOADED.clear()


def _row(path, by, i, **extra):
    return {"by": by, "source": "trace", "uid": 1000, "sudo": False, "exact": True, "exists": True, "time": i,
            "checked": i, "tool": "terminal", "command": f"make {i}", "path": path, "size": 1, **extra}


def _write(chat, entries, home):
    data = {"chat": chat, "entries": entries, "tree": {"sa-1": chat}, "names": {"sa-1": "one"}, "home": str(home)}
    path = cp._file(chat)
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(data), encoding="utf-8")


def _seed_store(home):
    mine = []
    for i in range(10):
        root = f"{home}/mine/lane-{i}"
        mine += [_row(root, "chat", i, dir=True), _row(f"{root}/inner", "sa-1", i),
                 _row(f"{home}/mine/proj-{i}/src/main.py", "chat", i),
                 _row(f"{home}/mine/gone-{i}", "chat", i, exists=False, deleted_by="chat")]
    _write(CHAT, mine, home)
    for n in range(OTHERS):
        _write(f"other-{n}", [_row(f"{home}/o{n}/w{i}", "chat", n) for i in range(ROWS)], home)


def _agent(by):
    return SimpleNamespace(session_id=CHAT, _subagent_id=None if by == CHAT else by, _delegate_goal=by,
                           _parent_subagent_id=None)


def _brute(key, paths):
    out = set()
    for other in cp.chats():
        if other == key:
            continue
        for e in cp.load(other)["entries"]:
            p = e.get("path")
            if cp._valid_path(p) and e.get("exists", True):
                out.update(q for q in paths if cp._within(p, q) or cp._within(q, p))
    return out


def _count_store_stats(monkeypatch, store_dir):
    calls = []
    prefix = str(store_dir)
    real_stat = os.stat

    def stat(path, *a, **kw):
        if str(path).startswith(prefix):
            calls.append(str(path))
        return real_stat(path, *a, **kw)

    monkeypatch.setattr(os, "stat", stat)
    return calls


def _make(home, names):
    out = []
    for name in names:
        f = home / "mine" / name
        f.parent.mkdir(parents=True, exist_ok=True)
        f.write_text("x")
        out.append(str(f))
    return out


def test_cold_foreign_scan_reads_one_mount_snapshot_per_pass(store, monkeypatch):
    home = Path("/home/u")
    reads = []
    table = "proc /home/u/kernel proc rw 0 0\n"

    def mounts():
        reads.append(table)
        return table

    monkeypatch.setattr(cp, "_mount_table", mounts)
    for i in range(80):
        chat = f"other-{i}"
        _write(chat, [_row(f"{home}/kernel/{i}", chat, i), _row(f"{home}/work/{i}", chat, i)], home)
    paths = {f"{home}/kernel", f"{home}/work"}
    assert cp._other_chat_paths(CHAT, paths) == {f"{home}/work"}
    assert reads == [table]
    reads.clear()
    assert cp._other_chat_paths(CHAT, paths) == {f"{home}/work"}
    assert not reads
    table = ""
    _write("added", [_row(f"{home}/kernel/new", "added", 0)], home)
    cp._note_change(cp._file("added"))
    assert cp._other_chat_paths(CHAT, paths) == paths
    assert reads == [table]


def test_delete_does_not_stat_every_other_chat(store, monkeypatch):
    def run(script):
        proc = subprocess.run(["bash", "-c", script], capture_output=True, text=True, check=False,
                              env={**os.environ, "HOME": str(store)})
        return proc.returncode, proc.stdout

    monkeypatch.setattr(cp, "agent_run", lambda agent: run)
    home = store / "work"
    _seed_store(home)
    agent = _agent("sa-1")
    stats = []
    for round_ in range(3):
        made = _make(home, [f"made-{round_}/f{i}" for i in range(10)])
        folder = str(home / "mine" / f"made-{round_}")
        cp.record(agent, [{"path": folder, "dir": True}], "write_file")
        cp.record(agent, [{"path": p, "size": 1} for p in made], "write_file")
        with monkeypatch.context() as m:
            calls = _count_store_stats(m, cp.store_dir())
            out = cp.delete(agent, [folder])
        assert folder in out["deleted"] and not os.path.exists(folder), out
        stats.append(len(calls))
    print("store stats per delete", stats)
    assert stats[1] <= 40 and stats[2] <= 40, stats


def test_foreign_paths_match_a_full_scan_as_chats_change(store, monkeypatch):
    home = Path("/home/u")
    rng = random.Random(7)
    names = [f"{home}/w{a}" + "".join(f"/d{b}" for b in range(rng.randrange(4))) for a in range(12)]
    names = sorted(set(names + [f"{p}/f{i}" for p in names[:6] for i in range(3)] + ["/", f"{home}/w1x"]))
    chats = [CHAT, "c1", "c2", "c3"]
    for step in range(80):
        who = rng.choice(chats)
        agent = SimpleNamespace(session_id=who, _subagent_id=None, _delegate_goal=who, _parent_subagent_id=None)
        some = rng.sample(names, rng.randrange(1, 4))
        roll = rng.random()
        if roll < .45:
            cp.record(agent, [{"path": p, "dir": rng.random() < .5, "size": 1} for p in some if p != "/"],
                      "write_file")
        elif roll < .6:
            cp.user_mark(who, some, deleted=True)
        elif roll < .65:
            cp.compact(who)
        elif roll < .7:
            cp._LOADED.clear()
        probe = set(rng.sample(names + [f"{home}/w3/", f"{home}/zz"], 6))
        for key in chats:
            assert cp._other_chat_paths(key, probe) == _brute(key, probe), (step, key)


def test_a_change_from_another_process_is_seen(store, monkeypatch):
    home = Path("/home/u")
    agent = SimpleNamespace(session_id="c1", _subagent_id=None, _delegate_goal="c1", _parent_subagent_id=None)
    cp.record(agent, [{"path": f"{home}/a", "size": 1}], "write_file")
    probe = {f"{home}/a", f"{home}/b", f"{home}/new/x"}
    assert cp._other_chat_paths(CHAT, probe) == {f"{home}/a"}
    script = ("import sys, types\n"
              "import tools.created_paths as cp\n"
              "def rec(chat, path):\n"
              "    a = types.SimpleNamespace(session_id=chat, _subagent_id=None, _delegate_goal=chat,"
              " _parent_subagent_id=None)\n"
              "    cp.record(a, [{'path': path, 'size': 1}], 'write_file')\n"
              "rec(sys.argv[1], sys.argv[2])\n")
    env = {**os.environ, "HERMES_HOME": os.environ["HERMES_HOME"], "PYTHONPATH": str(REPO)}
    for chat, path in (("c1", f"{home}/b"), ("c9", f"{home}/new")):
        subprocess.run([sys.executable, "-c", script, chat, path], check=True, cwd=str(REPO), env=env, timeout=120)
    assert cp._other_chat_paths(CHAT, probe) == _brute(CHAT, probe) == probe
    cp._file("c9").unlink()
    assert cp._other_chat_paths(CHAT, probe) == _brute(CHAT, probe) == {f"{home}/a", f"{home}/b"}
