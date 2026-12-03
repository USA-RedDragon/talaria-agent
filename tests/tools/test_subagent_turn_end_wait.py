"""A subagent that ends its turn while a background job of its own still runs waits for it; it never finishes.

A relift lane started a run, wrote "I'm waiting on the run, and I'll end my turn here" and ended its turn without
``process_manage(action='handoff', resume_on_exit=true)``. Hermes marked it completed, moved the still-running job to
the parent (``delegation.keep_child_processes``), and the parent took the lane for stopped and started another. Ending a
turn with a live job is now the same as handing it off with ``resume_on_exit``: the subagent shows as waiting, goes on
waiting across a restart handoff, and is woken with the exit, for a local job and for a job on a device alike.
"""

import json
import time

import pytest

from tests.tools.test_delegate_child_wait import (
    _Parent, _call, _clean_state, _completions, _fake_child, _row, _sid, seams,
)
from tests.tools.test_process_stall_device import ShellDevice
from tests.waiting import wait_until
from tools import async_delegation as ad
from tools import delegate_tool_handoff as handoff
from tools import delegate_tool_wait as wait
from tools.delegate_tool_registry import _active_subagents, _active_subagents_lock
from tools.process_registry import process_registry

pytestmark = pytest.mark.platforms("linux")


def _waiting() -> bool:
    return any(r.get("status") == "waiting" for r in _active_subagents.values())


def _ending_child(start, *, rounds=None):
    """First round starts a job with ``start(owner)`` and ends its turn normally, saying it waits. Later rounds record
    their input and end with the texts in ``rounds`` (the last one repeats)."""
    child = _fake_child()
    seen = {"rounds": list(rounds or ["Run finished: done"])}

    def converse(**kwargs):
        child.conversations.append(kwargs)
        if len(child.conversations) == 1:
            seen["session"] = start(_sid())
            return {"final_response": "I'm waiting on the run, and I'll end my turn here.", "completed": True,
                    "interrupted": False, "api_calls": 1,
                    "messages": [{"role": "user", "content": "go"},
                                 {"role": "assistant", "content": "I'm waiting on the run."}]}
        texts = seen["rounds"]
        return {"final_response": texts.pop(0) if len(texts) > 1 else texts[0], "completed": True,
                "interrupted": False, "api_calls": 1, "messages": []}

    child.run_conversation.side_effect = converse
    child.seen = seen
    return child


def _local(command, **kw):
    return lambda owner: process_registry.spawn_local(command, task_id=owner, owner_task_id=owner, **kw)


def _stop(child):
    session = child.seen.get("session")
    if session is not None and not session.exited:
        process_registry.kill_process(session.id)


@pytest.fixture
def keep_child_processes(monkeypatch):
    """Production sets ``delegation.keep_child_processes``: a finished child's running jobs go to its parent."""
    monkeypatch.setattr("tools.delegate_tool_config._get_keep_child_processes", lambda: True)


def test_child_that_ends_its_turn_with_a_job_running_waits_and_is_woken_on_exit(seams, keep_child_processes):
    child = _ending_child(_local("sleep 3; echo run-output"))
    seams(child)
    run_id = _call(_Parent(), "go")["delegation_id"]
    try:
        wait_until(_waiting, what="the child waiting on its job")
        assert len(child.conversations) == 1 and not child.seen["session"].exited
        time.sleep(0.8)
        assert _completions(run_id) == [], "the child was finished while its job still ran"
        assert child.seen["session"].owner_task_id != "parent-sid"  # not handed to the parent

        wait_until(lambda: len(child.conversations) == 2, timeout=20, what="the wake-up round")
        message = child.conversations[1]["user_message"]
        assert "exited with code 0" in message and "run-output" in message
        event = wait_until(lambda: _completions(run_id), timeout=20, what="the child's real result")[0]
        assert [r["summary"] for r in event["results"]] == ["Run finished: done"]
        assert not _waiting()
    finally:
        _stop(child)


def test_job_whose_wait_limit_passed_is_not_waited_on_again(seams, monkeypatch):
    monkeypatch.setattr("tools.delegate_tool_config._get_max_wait_hours", lambda: 0.0)
    child = _ending_child(_local("sleep 60"), rounds=["Still running; reporting it."])
    seams(child)
    run_id = _call(_Parent(), "go")["delegation_id"]
    try:
        event = wait_until(lambda: _completions(run_id), timeout=20, what="completion after the wait limit")[0]
        assert len(child.conversations) == 2
        assert "Wait limit reached" in child.conversations[1]["user_message"]
        assert event["results"][0]["status"] == "completed"
    finally:
        _stop(child)


def test_job_on_a_device_is_waited_on_too(seams, tmp_path, monkeypatch):
    monkeypatch.setattr("tools.process_registry.ENV_POLL_INTERVAL_SECONDS", 0.2)
    device = ShellDevice(tmp_path)
    child = _ending_child(lambda owner: process_registry.spawn_via_env(
        device, "sleep 2; echo device-output", task_id=owner, owner_task_id=owner, backend="device"))
    seams(child)
    run_id = _call(_Parent(), "go")["delegation_id"]
    try:
        wait_until(_waiting, what="the child waiting on its device job")
        assert _completions(run_id) == []
        wait_until(lambda: len(child.conversations) == 2, timeout=30, what="the wake-up round")
        assert "device-output" in child.conversations[1]["user_message"]
        wait_until(lambda: _completions(run_id), timeout=20, what="completion")
    finally:
        _stop(child)


def test_device_job_that_was_lost_wakes_the_child_with_a_clear_note():
    child = _fake_child()
    session = process_registry.spawn_local("sleep 30", task_id="sa-x", owner_task_id="sa-x")
    try:
        wait.watch(child, session, "x", 24)
        process_registry._finish_exited(session, -1, reason="lost", source="backend_lost")
        message = wait.await_exit(child, None, lambda: False)
        assert "lost contact" in message and "unknown" in message, message
    finally:
        process_registry.kill_process(session.id)


def test_waiting_child_goes_on_waiting_across_a_restart_handoff(seams):
    child = _ending_child(_local("sleep 8; echo carried-output"))
    seams(child)
    run_id = _call(_Parent(), "go")["delegation_id"]
    wait_until(_waiting, what="waiting")

    from hermes_constants import get_hermes_home
    from persistence_assembly import open_persistence, profile_scope
    from tests.fixtures.storage_seed import seed_messages, seed_session
    with open_persistence(profile_scope(home=get_hermes_home())) as store:
        seed_session(store, "child-0", "subagent")
        seed_messages(store, "child-0", {"role": "user", "content": "go"},
                      {"role": "assistant", "content": "I'm waiting on the run."})
    try:
        assert ad.hand_off_for_restart(2.0, 8.0) == 1
        assert _completions(run_id) == []
        waits = json.loads(_row(run_id))["children"]["0"]["waits"]
        assert len(waits) == 1 and "sleep 8" in waits[0]["command"]
        assert not child.seen["session"].exited

        ad._reset_for_tests()
        with _active_subagents_lock:
            _active_subagents.clear()
        second = _fake_child()
        seams(second)
        assert ad.adopt_handed_off_delegations(handoff._resume_unit) == 1
        wait_until(_waiting, what="the adopted child waiting again")
        event = wait_until(lambda: _completions(run_id), timeout=30, what="the carried child's result")[0]
        assert len(second.conversations) == 1  # one round only: the wake-up with the result
        assert "carried-output" in second.conversations[0]["user_message"]
        assert event["status"] == "completed"
    finally:
        _stop(child)
