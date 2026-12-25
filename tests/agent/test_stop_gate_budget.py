"""A turn's final reply never waits on the device: the leftovers gate reads only the ledger, and the whole
stop-gate phase has a hard budget after which the reply is stored and the turn ends."""

from __future__ import annotations

import threading
import time
from types import SimpleNamespace

import pytest

import agent.turn_stop_gates as gates
from agent.turn_stop_gates import apply_stop_gates
from tests.agent import test_empty_response_recovery_persistence as _recovery
from tests.fixtures.storage_read import conversation
from tools import created_paths as cp

real_loop = _recovery.real_loop
_response = _recovery._response
ANSWER = "All done."


@pytest.fixture()
def blocked_device(tmp_path, monkeypatch):
    monkeypatch.setenv("HERMES_HOME", str(tmp_path / "hermes"))
    monkeypatch.setenv("HERMES_VERIFY_ON_STOP", "0")
    monkeypatch.setenv("HERMES_LEFTOVERS_ON_STOP", "1")
    monkeypatch.setattr(cp, "_running_subagents", set)
    release = threading.Event()
    calls: list[str] = []

    def run(script, *_a, **_k):
        calls.append(script)
        release.wait(30)
        return 1, ""

    monkeypatch.setattr(cp, "agent_run", lambda _agent: run)
    yield SimpleNamespace(calls=calls, release=release)
    release.set()


def _stored_final(loop):
    rows = conversation(loop.db, loop.sid)
    return [m for m in rows if m.get("role") == "assistant" and not m.get("tool_calls")][-1]["content"]


def _agent():
    return SimpleNamespace(
        session_id="S-1", _inherited_conversation_id="chat-1", _subagent_id=None, _parent_subagent_id=None,
        _current_task_id="t-left", _current_turn_id="turn-1",
        _interim_content_was_streamed=lambda _text: False, _emit_interim_assistant_message=lambda _msg: None,
        _flush_messages_to_session_db=lambda *_a: None)


def _stop(agent, messages):
    return apply_stop_gates(agent, {"role": "assistant", "content": "done"}, final_response="done",
                            messages=messages, conversation_history=[], pending_verification_response=None,
                            pending_verification_response_previewed=False)


def test_pending_work_is_checked_before_the_ledger(monkeypatch):
    monkeypatch.setenv("HERMES_LEFTOVERS_ON_STOP", "1")
    monkeypatch.setattr(cp, "pending_work", lambda _agent: ["subagent sa-1"])

    calls: list = []
    monkeypatch.setattr(cp, "pending", lambda *a, **k: calls.append(a) or [{"path": "/x"}])
    assert gates._leftovers_notice(_agent()) is None
    assert calls == []


def test_discovery_stops_at_its_total_deadline(monkeypatch):
    from tools.created_paths import cache_paths

    calls: list[str] = []
    clock = iter(range(0, 1000, 5))
    monkeypatch.setattr(cache_paths.time, "monotonic", lambda: float(next(clock)))

    def run(script):
        calls.append(script)
        return 0, ""

    dirs = [f"/home/u/w/d{i}/x{j}" for i in range(200) for j in range(2)]
    cache_paths.discover_caches(run, dirs, "/home/u", set(), set(), budget=8.0)
    assert len(calls) == 1
