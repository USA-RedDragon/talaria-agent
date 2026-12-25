"""The leftovers stop gate on a large ledger answers from the ledger's indexes, and when it is slow it never holds
the turn: its notice comes at the next turn end."""

from __future__ import annotations

import json
import threading
import time
from types import SimpleNamespace

import pytest

import agent.turn_stop_gates as gates
from tools import created_paths as cp

CHAT = "chat-big"
HOME = "/home/u"


def _seed(n=20_000, open_rows=20):
    entries = []
    for i in range(n):
        by = ("chat-big", "sa-1", "sa-2")[i % 3]
        e = {"path": f"{HOME}/w{i % 97}/f{i}", "by": by, "source": "trace", "uid": 1000,
             "sudo": False, "exact": True, "time": i, "checked": i, "tool": "terminal", "command": f"make {i}",
             "size": 3, "dir": False}
        if i < open_rows:
            pass
        elif i % 4 == 0:
            e["exists"], e["deleted_by"] = False, by
        else:
            e["decision"] = {"action": "keep", "reason": "the report", "by": by, "time": time.time(),
                             "handed_over": True}
        entries.append(e)
    data = {"chat": CHAT, "entries": entries, "tree": {"sa-1": CHAT, "sa-2": "sa-1"},
            "names": {"sa-1": "one", "sa-2": "two"}, "home": HOME, "finished": ["sa-1", "sa-2"], "log": "0123abcd"}
    path = cp._file(CHAT)
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(data), encoding="utf-8")


@pytest.fixture()
def big(tmp_path, monkeypatch):
    monkeypatch.setenv("HERMES_HOME", str(tmp_path / "hermes"))
    monkeypatch.setenv("HERMES_LEFTOVERS_ON_STOP", "1")
    monkeypatch.setattr(cp, "_running_subagents", set)
    monkeypatch.setattr(cp, "pending_work", lambda _agent: [])
    monkeypatch.setattr(cp, "refresh_soon", lambda _agent: None)
    monkeypatch.setattr(cp, "agent_run", lambda _agent: None)
    cp._LOADED.clear()
    _seed()
    yield
    cp._LOADED.clear()


def _agent(turn=1):
    return SimpleNamespace(session_id=CHAT, _subagent_id=None, _delegate_goal=CHAT, _parent_subagent_id=None,
                           _current_turn_id=turn)


def _timed(fn, *args):
    best = None
    for _ in range(3):
        vars(args[0]).pop("_leftovers_asked", None)
        start = time.perf_counter()
        out = fn(*args)
        took = time.perf_counter() - start
        best = took if best is None else min(best, took)
    return best, out


def test_the_gate_on_a_20k_ledger_takes_under_50ms_after_new_rows(big, monkeypatch):
    agent = _agent()
    assert len(cp.pending(agent, probe=False)) == 20
    loads: list = []
    real = cp._load_uncached
    monkeypatch.setattr(cp, "_load_uncached", lambda *a: loads.append(1) or real(*a))
    for turn in range(2, 5):
        cp.record(agent, [{"path": f"{HOME}/new-{turn}", "size": 1}], "write_file")
        agent._current_turn_id = turn
        took, notice = _timed(gates._leftovers_notice, agent)
        assert notice and f"{HOME}/new-{turn}" in notice
        assert took < 0.05, took
    assert loads == []


def test_a_journal_fold_keeps_the_ledger_loaded(big, monkeypatch):
    agent = _agent()
    cp.pending(agent, probe=False)
    loads: list = []
    real = cp._load_uncached
    monkeypatch.setattr(cp, "_load_uncached", lambda *a: loads.append(1) or real(*a))
    for i in range(3):
        cp.record(agent, [{"path": f"{HOME}/fold-{i}", "size": 1}], "write_file")
    cp.compact(CHAT)
    cp.record(agent, [{"path": f"{HOME}/fold-3", "size": 1}], "write_file")
    items = cp.pending(agent, probe=False)
    assert {f"{HOME}/fold-{i}" for i in range(4)} <= {e["path"] for e in items}
    assert loads == []
    cp._LOADED.clear()
    assert sorted(e["path"] for e in cp.pending(agent, probe=False)) == sorted(e["path"] for e in items)


def test_a_slow_gate_does_not_hold_the_turn_and_speaks_next_turn(monkeypatch):
    release = threading.Event()
    calls: list = []

    def slow(agent):
        calls.append(1)
        release.wait(10)
        return "Leftovers: /home/u/x"

    monkeypatch.setattr(gates, "_leftovers_notice", slow)
    agent = SimpleNamespace()
    start = time.monotonic()
    assert gates._leftovers_gate(time.monotonic() + 0.2, agent) is None
    assert time.monotonic() - start < 1.0
    assert gates._leftovers_gate(time.monotonic() + gates.STOP_GATE_BUDGET_S, agent) is None
    assert len(calls) == 1
    release.set()
    deadline = time.monotonic() + 5
    while agent._leftovers_job.is_alive() and time.monotonic() < deadline:
        agent._leftovers_job.join(0.05)
    again = threading.Event()
    monkeypatch.setattr(gates, "_leftovers_notice", lambda agent: again.wait(10) and None)
    assert gates._leftovers_gate(time.monotonic() + 0.2, agent) == "Leftovers: /home/u/x"
    again.set()
    agent._leftovers_job.join(5)
    monkeypatch.setattr(gates, "_leftovers_notice", lambda agent: None)
    assert gates._leftovers_gate(time.monotonic() + gates.STOP_GATE_BUDGET_S, agent) is None


def test_a_fast_gate_answers_in_the_same_turn(monkeypatch):
    monkeypatch.setattr(gates, "_leftovers_notice", lambda agent: "Leftovers: /home/u/y")
    agent = SimpleNamespace()
    assert gates._leftovers_gate(time.monotonic() + gates.STOP_GATE_BUDGET_S, agent) == "Leftovers: /home/u/y"
    assert gates._leftovers_gate(time.monotonic() + gates.STOP_GATE_BUDGET_S, agent) == "Leftovers: /home/u/y"
