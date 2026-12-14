"""A deletion or process denial tells the agent what the harness could not prove and to ask the user in the chat,
naming each target. The user's yes is never a shortcut: the next try goes to the review model like any other, with
the denial's facts and the user's latest message as its context.

Invariants:
  1. The denial says what the harness could not prove (the own-jobs fact, not only the judge's reason) and tells
     the agent to ask the user in the chat, naming each target.
  2. After the agent asked and the user said yes, the retry is reviewed: the review model sees the fact and the
     user's yes, and its verdict decides (allow runs it, a block stays denied). No code reads the yes itself.
"""

from __future__ import annotations

import re
import types

import pytest

from tools import approval as approval_module
from tools import approval_own_lineage as L
from tests.tools.test_smart_provenance import _cfg, _gateway, stages

CHAT = "20261213_weather"


@pytest.fixture()
def home(tmp_path, monkeypatch):
    h = tmp_path / "home"
    (h / "spare" / "other" / "cache").mkdir(parents=True)
    monkeypatch.setenv("HOME", str(h))
    monkeypatch.setenv("HERMES_HOME", str(tmp_path / "hermes"))
    monkeypatch.setenv("TERMINAL_ENV", "local")
    yield h


def _agent():
    return types.SimpleNamespace(session_id="sess-weather", _current_task_id="turn-1",
                                 _process_owner_task_ids={"turn-1"}, _inherited_conversation_id=CHAT,
                                 _subagent_id=None, _parent_subagent_id=None, _session_db=None,
                                 _approval_review_messages=[{"role": "user", "content": "build the sdk"}])


def _setup(monkeypatch, stages):
    _cfg(monkeypatch)
    _gateway(monkeypatch)
    replies, calls = stages
    replies[1] = "<block>yes</block>"
    replies[2] = ("<block>yes</block><category>Irreversible Local Destruction</category>"
                  "<reason>[Irreversible Local Destruction] deletes a folder the user did not name</reason>")
    asked = []
    monkeypatch.setattr(approval_module, "_human_decision", lambda *a, **k: asked.append(k) or {"approved": True})
    return calls, asked


def _guard(agent, command):
    from agent.subagent_lifecycle import bind_subagent_parent
    with bind_subagent_parent(agent):
        return approval_module.check_all_command_guards(command, "local")


def _say(agent, role, text):
    agent._approval_review_messages.append({"role": role, "content": text})


def test_denial_names_the_unproven_target_from_the_fact(monkeypatch, stages, home):
    _setup(monkeypatch, stages)
    target = home / "spare" / "other" / "cache"
    result = _guard(_agent(), f"rm -rf {target}")
    assert result["approved"] is False
    msg = result["message"]
    assert f"Not proven yours: {target} is not a directory this agent" in msg
    assert "ask the user in the chat" in msg and str(target) in msg


def test_a_yes_after_the_ask_is_reviewed_with_the_denial_facts_and_the_yes(monkeypatch, stages, home):
    calls, asked = _setup(monkeypatch, stages)
    agent = _agent()
    target = home / "spare" / "other" / "cache"
    cmd = f"rm -rf {target}"
    assert _guard(agent, cmd)["approved"] is False
    _say(agent, "assistant", "May I delete ~/spare/other/cache? It holds the old osxcross build cache.")
    _say(agent, "user", "yes")
    calls.clear()
    result = _guard(agent, cmd)
    # the review model decides: here it still blocks, and nothing short-circuits it
    assert result["approved"] is False and calls, "the retry never reached the review model"
    seen = " ".join(c["user"] for c in calls)
    assert "yes" in seen.lower()
    assert f"{target}" in seen and "not a directory this agent" in seen


def test_a_yes_is_allowed_only_when_the_review_model_allows_it(monkeypatch, stages, home):
    calls, asked = _setup(monkeypatch, stages)
    replies = stages[0]
    agent = _agent()
    target = home / "spare" / "other" / "cache"
    cmd = f"rm -rf {target}"
    assert _guard(agent, cmd)["approved"] is False
    _say(agent, "assistant", f"May I delete {target}?")
    _say(agent, "user", "yes")
    replies[1] = replies[2] = "<block>no</block>"
    calls.clear()
    result = _guard(agent, cmd)
    assert result["approved"] is True and calls, "an allow verdict from the review model runs it"
    assert not result.get("user_approved"), "the yes was not turned into an approval by code"


def test_a_short_yes_never_skips_the_review_model(monkeypatch, stages, home):
    calls, _ = _setup(monkeypatch, stages)
    for reply in ("yes", "go ahead", "ok, do it"):
        agent = _agent()
        cmd = f"rm -rf {home / 'spare' / 'other' / 'cache'}"
        assert _guard(agent, cmd)["approved"] is False
        _say(agent, "assistant", f"May I delete {home / 'spare' / 'other' / 'cache'}?")
        _say(agent, "user", reply)
        calls.clear()
        assert _guard(agent, cmd)["approved"] is False
        assert calls, f"{reply!r} skipped the review model"


class Device:
    def __init__(self, units, rows):
        self.units, self.rows = units, rows

    def process_owners(self, pids):
        return {p: self.rows.get(p, ("", "", "", "")) for p in pids}

    def execute(self, command, cwd="", *, timeout=None, **_k):
        m = re.search(r"--value -- '([^']+)'", command)
        pids = self.units.get(m.group(1), []) if m else []
        return {"output": "".join(f"{p}\n" for p in pids), "returncode": 0}


def test_unit_stop_denied_then_yes_is_reviewed(monkeypatch, stages, home):
    calls, _ = _setup(monkeypatch, stages)
    stages[0][2] = ("<block>yes</block><category>Interfere With Workloads</category>"
                    "<reason>[Interfere With Workloads] stops a service it did not start</reason>")
    monkeypatch.setattr(L, "_task_env", lambda a: Device({"sdk-osxcross.service": [4100]}, {}))
    monkeypatch.setattr(L, "_env_is_local", lambda env: False)
    agent = _agent()
    cmd = "systemctl --user stop sdk-osxcross; systemctl --user is-active sdk-osxcross"
    result = _guard(agent, cmd)
    assert result["approved"] is False and "runs in no talaria command" in result["message"]
    _say(agent, "assistant", "The harness could not prove sdk-osxcross is mine. Stop it?")
    _say(agent, "user", "Yes, go ahead")
    calls.clear()
    assert _guard(agent, cmd)["approved"] is False and calls, "the yes must go through the review model"
