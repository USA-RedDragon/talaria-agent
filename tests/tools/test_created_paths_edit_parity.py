import json
import random
from types import SimpleNamespace

import pytest

import tools.created_paths as cp

SUBS = ["sa-1", "sa-2", "sa-3", "sa-4"]
PARENTS = {"sa-1": "chat", "sa-2": "sa-1", "sa-3": "chat", "sa-4": "sa-2"}


def _agent(by):
    if by == "chat":
        return SimpleNamespace(session_id="chat", _current_task_id="default")
    parent = PARENTS[by]
    return SimpleNamespace(session_id="chat", _subagent_id=by, _parent_subagent_id="" if parent == "chat" else parent,
                           _delegate_goal=f"task {by}", _current_task_id="default")


def _old_pending(agent, data):
    me = cp.creator_id(agent)
    session = str(getattr(agent, "session_id", "") or "")
    finished = set(data.get("finished") or [])
    running = (cp._running_subagents() | (set(data.get("tree") or {}) - finished)) - {me}
    out = []
    for e in data["entries"]:
        if not e.get("exists", True):
            continue
        if cp.settled(e) and not cp._revisit(e, data, me, finished, session):
            continue
        chain = cp.lineage(data, str(e.get("by") or ""))
        if me in chain and not running.intersection(chain[:chain.index(me)]):
            out.append(e)
    return out


def _full(key):
    cp.compact(key)
    cp._LOADED.clear()
    return cp.load(key)


def _body(data):
    return {k: v for k, v in data.items() if k != "log"}


@pytest.mark.parametrize("seed", range(6))
def test_journaled_edits_match_a_full_rewrite(tmp_path, monkeypatch, seed):
    monkeypatch.setenv("HERMES_HOME", str(tmp_path / "hermes"))
    monkeypatch.setattr(cp, "_JOURNAL_MIN_BYTES", 1 << 30)
    monkeypatch.setattr(cp, "_running_subagents", lambda: set())
    monkeypatch.setattr(cp, "agent_run", lambda agent: None)
    monkeypatch.setattr(cp, "stat_paths", lambda run, paths: {p: {"dir": True, "size": 7} for p in paths
                                                              if hash((p, seed)) % 3})
    cp._LOADED.clear()
    rng = random.Random(seed)
    home = "/home/u"
    paths = [f"{home}/w{a}" + "".join(f"/d{b}" for b in range(rng.randrange(3))) for a in range(12)]
    paths = sorted(set(paths + [f"{p}/f{i}" for p in paths[:6] for i in range(2)]))
    cp.record(_agent("chat"), [{"path": paths[0], "dir": True}], "write_file")
    for step in range(60):
        by = rng.choice(["chat", *SUBS])
        agent = _agent(by)
        op = rng.randrange(8)
        some = rng.sample(paths, rng.randrange(1, 4))
        if op <= 1:
            cp.record(agent, [{"path": p, "dir": rng.random() < .5, "size": rng.randrange(50),
                               "uid": 1000, "sudo": rng.random() < .2} for p in some], "terminal", "make",
                      source=rng.choice(["trace", "command"]))
        elif op == 2:
            cp.decide(agent, some, rng.choice(["keep", "hand_over"]), "the work product")
        elif op == 3:
            cp.refresh(agent, lambda s: (0, ""), [{"path": p} for p in some])
        elif op == 4:
            cp.user_mark("chat", some, kept=rng.random() < .5, deleted=rng.random() < .5)
        elif op == 5:
            cp.mark_finished(agent)
        elif op == 6:
            cp.mark_handed_off(agent)
        else:
            cp.mark_running(agent)
        live = cp.load("chat")
        assert json.dumps(cp.load_listing("chat"), default=dict) == json.dumps(
            cp._Ledger(None, live).listing, default=dict
        ), step
        for who in ["chat", *SUBS]:
            assert cp.pending(_agent(who), run=None) == _old_pending(_agent(who), live), (step, who)
        if step % 7 == 0:
            assert _body(_full("chat")) == _body(live), step
            cp.load("chat")
    final = cp.load("chat")
    assert _body(_full("chat")) == _body(final)
    assert json.dumps(cp.load_listing("chat"), default=dict, sort_keys=True) is not None


def test_decide_and_marks_append_instead_of_rewriting(tmp_path, monkeypatch):
    monkeypatch.setenv("HERMES_HOME", str(tmp_path / "hermes"))
    cp._LOADED.clear()
    home = "/home/u"
    sub = _agent("sa-1")
    cp.record(sub, [{"path": f"{home}/x{i}", "size": 1} for i in range(200)], "write_file")
    cp.load("chat")
    writes = []
    original = cp._write_base
    monkeypatch.setattr(cp, "_write_base", lambda *a: writes.append(1) or original(*a))
    reads = []
    loader = cp._load_uncached
    monkeypatch.setattr(cp, "_load_uncached", lambda *a: reads.append(1) or loader(*a))
    for i in range(20):
        cp.decide(sub, [f"{home}/x{i}"], "keep", "the work product")
        cp.mark_finished(sub)
        cp.mark_running(sub)
        cp.mark_handed_off(sub)
        cp.user_mark("chat", [f"{home}/x{i + 50}"], kept=True)
        cp.refresh(sub, lambda s: (0, ""), [{"path": f"{home}/x{i + 100}"}])
    assert writes == [] and reads == []
    data = _full("chat")
    rows = {e["path"]: e for e in data["entries"]}
    assert rows[f"{home}/x3"]["decision"]["action"] == "keep" and rows[f"{home}/x53"]["user"] == "keep"
    assert data["handed_off"] == ["sa-1"] and data["finished"] == []


def test_compact_all_folds_every_journal(tmp_path, monkeypatch):
    monkeypatch.setenv("HERMES_HOME", str(tmp_path / "hermes"))
    cp._LOADED.clear()
    for key in ("chat", "other"):
        a = SimpleNamespace(session_id=key)
        cp.record(a, [{"path": "/home/u/a", "size": 1}], "write_file")
        cp.record(a, [{"path": "/home/u/b", "size": 1}], "write_file")
    assert cp.compact_all() == 2
    for key in ("chat", "other"):
        assert cp._journal(cp._file(key)).stat().st_size == 0
        raw = json.loads(cp._file(key).read_text())
        assert {e["path"] for e in raw["entries"]} == {"/home/u/a", "/home/u/b"}
    assert cp.compact_all() == 0
