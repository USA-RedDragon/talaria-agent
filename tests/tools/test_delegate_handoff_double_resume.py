"""A child handed over in a restart has two resume paths: the new gateway's relay (``resume_handed_off_delegations``)
and the boot auto-resume scheduler (its row is ``resumable``/``on_boot``/``gateway_shutdown``). Exactly one may run it.

The unit's ledger row is the relay's claim: ``handed_off`` (not adopted yet) or ``running`` under a live owner (adopted)
defers the boot scan; once the unit ended without the relay having started the child (its row is still the old
gateway's resumable one) the boot scan resumes it, once.
"""
import json
import os
import sqlite3
import subprocess
import sys
import time
from unittest.mock import patch

from tests.tools.test_delegate_auto_resume import _AlwaysLimited, _enable, _repo, _settled
from tests.tools.test_delegate_continue import _parent
from tests.tools.test_delegate_resumable import _db_rows


def _dead_pid() -> int:
    proc = subprocess.Popen([sys.executable, "-c", "pass"])
    proc.wait()
    return proc.pid


def _store():
    from persistence_assembly import profile_scope, store_location
    return sqlite3.connect(store_location(profile_scope()))  # health: allow HX015 -- test edits a temp-home store


def _handed_over_child(tmp_path):
    """A child the old gateway's restart handoff stopped: its row is resumable/AUTO_ON_BOOT/gateway_shutdown, owned by a
    dead process, and its unit is ``handed_off`` in the ledger."""
    from tools.delegate_tool import delegate_task
    from tools.terminal_tool import record_session_cwd
    _enable()
    parent = _parent()
    parent._current_task_id = "parent-task"
    record_session_cwd("parent-task", str(_repo(tmp_path, "repo")))
    with patch("run_agent.AIAgent", side_effect=_AlwaysLimited()):
        out = json.loads(delegate_task(tasks=[{"goal": "write the parser"}], background=True, parent_agent=parent))
        _settled(out["delegation_id"])
    sid, unit = out["subagent_ids"][0], out["delegation_id"]
    dead = _dead_pid()
    state, _pinned, record = _db_rows(parent)[sid]
    assert state == "resumable"
    record.pop("stop_cause", None)
    record.update(resume_mode="AUTO_ON_BOOT", next_attempt_at=None, auto_promised=True, owner_pid=dead,
                  owner_started_at=None, unit_id=unit)
    conn = _store()
    with conn:
        conn.execute("UPDATE resumable_subagents SET record_json=?, stop_cause='gateway_shutdown', owner_pid=?, "
                     "owner_started_at=NULL WHERE subagent_id=?", (json.dumps(record), dead, sid))
    conn.close()
    _unit_state("handed_off", None)(unit)
    return parent, sid, unit


def _unit_state(state, owner_pid):
    def put(unit):
        conn = _store()
        with conn:
            conn.execute("UPDATE async_delegations SET state=?, owner_pid=?, owner_started_at=NULL WHERE "
                         "delegation_id=?", (state, owner_pid, unit))
        conn.close()
    return put


def _tick():
    from tools.delegate_tool_auto_resume import tick
    started = []

    def start(record, unit, message):
        started.append(record["subagent_id"])
        return None
    tick(start, capacity=3)
    return started


def test_boot_scan_leaves_a_handed_off_unit_to_the_relay(tmp_path):
    _parent_agent, _sid, _unit = _handed_over_child(tmp_path)
    assert _tick() == []  # the unit is handed_off: the relay adopts it, the scan must not also resume the child


def test_boot_scan_leaves_an_adopted_unit_to_the_relay_while_its_owner_lives(tmp_path):
    _p, _sid, unit = _handed_over_child(tmp_path)
    _unit_state("running", os.getpid())(unit)  # the relay adopted it (this process owns it)
    assert _tick() == []


def test_a_relay_that_finished_the_child_means_no_boot_resume(tmp_path):
    parent, sid, unit = _handed_over_child(tmp_path)
    conn = _store()  # the relay's run started and finished the child: its row is completed, the unit done
    with conn:
        conn.execute("UPDATE resumable_subagents SET state='completed', pinned=0 WHERE subagent_id=?", (sid,))
    conn.close()
    _unit_state("completed", os.getpid())(unit)
    assert _tick() == []


def test_a_relay_that_died_before_starting_the_child_resumes_it_on_boot_exactly_once(tmp_path):
    parent, sid, unit = _handed_over_child(tmp_path)
    _unit_state("running", _dead_pid())(unit)  # adopted by a gateway that has since died
    first = _tick()
    assert first == [sid]
    assert _tick() == []  # the row is claimed now: a second pass cannot start it again


def test_a_failed_relay_unit_that_ended_resumes_the_child_once(tmp_path):
    _p, sid, unit = _handed_over_child(tmp_path)
    _unit_state("error", os.getpid())(unit)  # the relay could not resume the unit and finalized it
    assert _tick() == [sid]
    assert _tick() == []
