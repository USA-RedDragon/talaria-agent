"""A deletion or process denial, then the agent asks in the chat, then the user's yes: the next try of that exact
command runs, once, without depending on the review model reading the yes.

Invariants:
  1. The denial says what the harness could not prove (the own-jobs fact, not only the judge's reason) and tells
     the agent to ask the user in the chat, naming each target.
  2. The yes counts only when it is the user's newest message, written after the denial, a short affirmative
     with no negation, and the agent's last message before it names every unproven target.
  3. It clears that exact command once; another command, a second try, a reply that names nothing, a "no" and a
     yes that came before the denial never do.
"""

from __future__ import annotations

import re
import types

import pytest

from tools import approval as approval_module
from tools import approval_denied_ask as D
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
    D.clear()
    yield h
    D.clear()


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


def test_ask_then_yes_clears_the_exact_command_once(monkeypatch, stages, home):
    calls, asked = _setup(monkeypatch, stages)
    agent = _agent()
    target = home / "spare" / "other" / "cache"
    cmd = f"rm -rf {target}"
    assert _guard(agent, cmd)["approved"] is False
    _say(agent, "assistant", "May I delete ~/spare/other/cache? It holds the old osxcross build cache.")
    _say(agent, "user", "yes")
    calls.clear()
    result = _guard(agent, cmd)
    assert result["approved"] is True and result.get("user_approved") and calls == [] and asked == []
    # once: the next identical try goes to the review again (and is denied again)
    assert _guard(agent, cmd)["approved"] is False


def test_a_yes_to_a_message_that_names_nothing_does_not_count(monkeypatch, stages, home):
    _setup(monkeypatch, stages)
    agent = _agent()
    cmd = f"rm -rf {home / 'spare' / 'other' / 'cache'}"
    assert _guard(agent, cmd)["approved"] is False
    _say(agent, "assistant", "Shall I clean up?")
    _say(agent, "user", "yes")
    assert _guard(agent, cmd)["approved"] is False


def test_a_no_or_a_hedge_does_not_count(monkeypatch, stages, home):
    _setup(monkeypatch, stages)
    for reply in ("no", "yes but not yet", "ok wait", "don't"):
        D.clear()
        agent = _agent()
        cmd = f"rm -rf {home / 'spare' / 'other' / 'cache'}"
        assert _guard(agent, cmd)["approved"] is False
        _say(agent, "assistant", f"May I delete {home / 'spare' / 'other' / 'cache'}?")
        _say(agent, "user", reply)
        assert _guard(agent, cmd)["approved"] is False, reply


def test_a_yes_from_before_the_denial_does_not_count(monkeypatch, stages, home):
    _setup(monkeypatch, stages)
    agent = _agent()
    target = home / "spare" / "other" / "cache"
    _say(agent, "assistant", f"May I delete {target}?")
    _say(agent, "user", "yes")
    cmd = f"rm -rf {target}"
    assert _guard(agent, cmd)["approved"] is False  # the review model denied despite the yes
    assert _guard(agent, cmd)["approved"] is False  # the same old yes never clears it


def test_the_yes_clears_only_the_denied_command(monkeypatch, stages, home):
    _setup(monkeypatch, stages)
    agent = _agent()
    target = home / "spare" / "other" / "cache"
    assert _guard(agent, f"rm -rf {target}")["approved"] is False
    _say(agent, "assistant", f"May I delete {target}?")
    _say(agent, "user", "yes")
    assert _guard(agent, f"rm -rf {home / 'spare' / 'other'}")["approved"] is False


class Device:
    def __init__(self, units, rows):
        self.units, self.rows = units, rows

    def process_owners(self, pids):
        return {p: self.rows.get(p, ("", "", "", "")) for p in pids}

    def execute(self, command, cwd="", *, timeout=None, **_k):
        m = re.search(r"--value -- '([^']+)'", command)
        pids = self.units.get(m.group(1), []) if m else []
        return {"output": "".join(f"{p}\n" for p in pids), "returncode": 0}


def test_unit_stop_denied_then_yes_naming_the_unit_runs(monkeypatch, stages, home):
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
    assert _guard(agent, cmd)["approved"] is True and calls == []
