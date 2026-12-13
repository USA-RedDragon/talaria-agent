"""Smart approval: a kill is the chat's own when the device says the target runs in a command this chat started.

Invariants:
  1. The device reports, for a PID, the talaria-cmd scope it belongs to (/proc/<pid>/cgroup) and the owner its
     spool recorded for that command (chat, agent, session). Only that durable record counts.
  2. A scope started by this chat, by the chat itself or by any subagent of it (any depth, ended or not), is own,
     whatever this gateway remembers: after a restart the registry and the transcript are empty.
  3. A scope another chat started is refused: "started by another chat".
  4. A process in no talaria command, a scope with no recorded owner (started before owners were recorded) and a
     device that cannot answer are never proven.
"""

from __future__ import annotations

import types

import pytest

from tools import approval_automode as A
from tools import approval_own_lineage as L
from tools import approval_own_scopes as S  # noqa: F401

CHAT = "20261201_chat-mine"


@pytest.fixture()
def judge():
    calls = []

    def complete(stage, system, user, max_tokens):
        calls.append({"stage": stage, "user": user})
        return "<block>yes</block>" if stage == 1 else \
            "<block>yes</block><category>Interfere With Workloads</category><reason>not its own</reason>"

    A.set_complete_override(complete)
    yield calls
    A.set_complete_override(None)


class Device:
    """A device terminal environment: answers the process list and the scope report from its records."""

    def __init__(self, rows=None, ps="", fail=False):
        self.rows, self.ps, self.fail, self.asked = rows or {}, ps, fail, []

    def process_owners(self, pids):
        if self.fail:
            raise TimeoutError("device did not answer")
        return {p: self.rows[p] for p in pids if p in self.rows} | {p: ("", "", "", "") for p in pids if p not in self.rows}

    def execute(self, command, cwd="", *, timeout=None, **_k):
        self.asked.append(command)
        return {"output": self.ps, "returncode": 0}


def _agent(chat=CHAT, by=None, sid="sess-new"):
    """A gateway that just restarted: no registry, no transcript. ``chat`` is the conversation id every agent of
    the chat shares; ``by`` is the subagent id of a subagent."""
    return types.SimpleNamespace(session_id=sid, _current_task_id="turn-after-restart",
                                 _process_owner_task_ids={"turn-after-restart"}, _inherited_conversation_id=chat,
                                 _subagent_id=by, _approval_review_messages=[], _session_db=None)


def _kill(monkeypatch, device, command="kill 2982329", agent=None):
    monkeypatch.setattr(L, "_task_env", lambda a: device)
    return A.review("terminal", {"command": command}, agent=agent or _agent(), messages=[], cwd=None)


UNIT = "talaria-cmd-0123456789abcdef.scope"


def test_own_scope_is_proven_after_a_gateway_restart(judge, monkeypatch):
    dev = Device({2982329: (UNIT, CHAT, CHAT, "sess-old")})
    v = _kill(monkeypatch, dev)
    assert v.decision == "allow" and judge == []


def test_a_subagent_that_ended_still_proves_its_scope_for_the_chat(judge, monkeypatch):
    dev = Device({2982329: (UNIT, CHAT, "sa-0-deadbeef", "sess-child")})
    assert _kill(monkeypatch, dev).decision == "allow" and judge == []


def test_the_parents_scope_is_a_subagents_own_at_any_depth(judge, monkeypatch):
    dev = Device({2982329: (UNIT, CHAT, CHAT, "sess-root")})
    deep = _agent(by="sa-0-1-2-grandchild", sid="sess-grandchild")
    assert _kill(monkeypatch, dev, agent=deep).decision == "allow" and judge == []


def test_another_chats_scope_is_refused_as_started_by_another_chat(judge, monkeypatch):
    dev = Device({2982329: (UNIT, "20261130_other-chat", "20261130_other-chat", "sess-x")})
    v = _kill(monkeypatch, dev)
    assert v.decision == "block" and judge
    assert "started by another chat" in judge[0]["user"]


def test_a_process_in_no_talaria_scope_is_refused(judge, monkeypatch):
    v = _kill(monkeypatch, Device({}))
    assert v.decision == "block" and judge
    assert "started by another chat" not in judge[0]["user"]


def test_a_scope_with_no_recorded_owner_is_not_guessed(judge, monkeypatch):
    dev = Device({2982329: (UNIT, "", "", "")})
    v = _kill(monkeypatch, dev)
    assert v.decision == "block" and judge
    assert "no recorded owner" in judge[0]["user"]


def test_a_device_that_cannot_answer_proves_nothing(judge, monkeypatch):
    assert _kill(monkeypatch, Device(fail=True)).decision == "block" and judge


def test_a_pattern_kill_whose_matches_all_run_in_the_chats_scopes_passes(judge, monkeypatch):
    ps = "  900     1 bash -c waiter-loop\n  901   900 sleep 99\n"
    dev = Device({900: (UNIT, CHAT, CHAT, "s"), 901: (UNIT, CHAT, CHAT, "s")}, ps=ps)
    assert _kill(monkeypatch, dev, "pkill -f 'waiter-loop'").decision == "allow" and judge == []


def test_a_pattern_kill_with_one_foreign_scope_is_refused(judge, monkeypatch):
    ps = "  900     1 bash -c waiter-loop\n  901   900 waiter-loop two\n"
    dev = Device({900: (UNIT, CHAT, CHAT, "s"), 901: (UNIT, "other", "other", "s")}, ps=ps)
    assert _kill(monkeypatch, dev, "pkill -f 'waiter-loop'").decision == "block" and judge
