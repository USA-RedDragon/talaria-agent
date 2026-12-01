"""A background job that shows no output and no CPU wakes its owner once (patch 0213).

Real processes, real registry, fake child agents (the seams of test_delegate_wait_wake).
"""

import json
import os
import queue
import time

import pytest

from tests.tools.test_delegate_child_wait import (  # noqa: F401  (fixtures)
    _clean_state, _completions, _sid, seams,
)
from tests.tools.test_delegate_wait_wake import _finish, _start
from tests.waiting import wait_until
from tools import process_registry_stall as stall
from tools.delegate_tool_registry import _active_subagents
from tools.process_registry import _handle_process, process_registry

THRESHOLD = 2.0


@pytest.fixture(autouse=True)
def short_windows(monkeypatch):
    monkeypatch.setattr(stall, "stall_threshold_seconds", lambda: THRESHOLD)
    monkeypatch.setattr(stall, "SAMPLE_SECONDS", 0.2)
    monkeypatch.setattr(stall, "CPU_WINDOW_SECONDS", 1.0)
    monkeypatch.setattr(stall, "TICK_SECONDS", 0.3)


def _stall_wakes(child):
    return [c["user_message"] for c in child.conversations[1:] if "idle" in c["user_message"]]


def test_waited_files_are_parsed_from_until_and_while_loops():
    parse = stall.waited_files
    assert parse("bash -lc 'until [ -f ~/.cache/lrrp/logs/loc1.rc ]; do sleep 2; done; echo x'") == [
        "~/.cache/lrrp/logs/loc1.rc"]
    assert parse("while ! test -e /run/ready.flag; do sleep 1; done") == ["/run/ready.flag"]
    assert parse('until [[ -f "$HOME/a b.rc" ]]; do sleep 1; done') == ["$HOME/a b.rc"]
    assert parse("while [ ! -f /x/y ]; do sleep 1; done") == ["/x/y"]
    assert parse("until test -f /a && [ -f /b ]; do sleep 1; done") == ["/a"]
    assert parse("make -j8 all") == []


def test_a_sleep_loop_waiting_on_a_missing_file_wakes_its_owner_once(seams, tmp_path):
    missing = tmp_path / "loc1.rc"
    child, run_id = _start(seams, f"bash -c 'until [ -f {missing} ]; do sleep 0.2; done'")
    try:
        wait_until(lambda: _stall_wakes(child), timeout=20, what="the stall wake-up")
        message = _stall_wakes(child)[0]
        assert str(missing) in message and "missing" in message
        assert "until [ -f" in message and "idle" in message and "has run for" in message
        assert "kill" in message
        assert "still running" in message  # the job and its watch stay
        time.sleep(THRESHOLD + 1.5)
        assert len(_stall_wakes(child)) == 1  # once per stall
        assert not child.seen["session"].exited
        assert _completions(run_id) == []
    finally:
        _finish(child)
        wait_until(lambda: _completions(run_id), timeout=30, what="completion")


def test_a_stall_that_resumes_and_stalls_again_wakes_again(seams, tmp_path):
    flag = tmp_path / "go"
    script = f"until [ -f {flag} ]; do sleep 0.2; done; echo resumed; sleep 60"
    child, run_id = _start(seams, f"bash -c '{script}'")
    try:
        wait_until(lambda: len(_stall_wakes(child)) == 1, timeout=20, what="first stall wake")
        flag.write_text("x")  # the job prints, then idles again
        wait_until(lambda: len(_stall_wakes(child)) == 2, timeout=30, what="second stall wake")
    finally:
        _finish(child)
        wait_until(lambda: _completions(run_id), timeout=30, what="completion")


def test_a_job_that_prints_steadily_never_wakes_its_owner(seams):
    child, run_id = _start(seams, "bash -c 'while true; do echo tick; sleep 0.3; done'")
    try:
        time.sleep(THRESHOLD * 2.5)
        assert _stall_wakes(child) == [] and len(child.conversations) == 1
    finally:
        _finish(child)
        wait_until(lambda: _completions(run_id), timeout=30, what="completion")


def test_a_busy_job_with_no_output_does_not_wake_its_owner(seams):
    child, run_id = _start(seams, "bash -c 'while :; do :; done'")
    try:
        time.sleep(THRESHOLD * 2.5)
        assert _stall_wakes(child) == [] and len(child.conversations) == 1
    finally:
        _finish(child)
        wait_until(lambda: _completions(run_id), timeout=30, what="completion")


def test_poll_and_list_warn_about_an_idle_job(seams, tmp_path):
    child, run_id = _start(seams, f"bash -c 'until [ -f {tmp_path}/never ]; do sleep 0.2; done'")
    try:
        session = child.seen["session"]
        wait_until(lambda: _stall_wakes(child), timeout=20, what="the stall wake-up")
        polled = json.loads(_handle_process({"action": "poll", "session_id": session.id}, task_id=_sid()))
        assert "idle" in polled["stall_warning"] and str(tmp_path / "never") in polled["stall_warning"]
        listed = json.loads(_handle_process({"action": "list"}, task_id=_sid()))["processes"]
        assert "idle" in next(p for p in listed if p["session_id"] == session.id)["stall_warning"]
    finally:
        _finish(child)
        wait_until(lambda: _completions(run_id), timeout=30, what="completion")


def test_a_fresh_job_has_no_stall_warning():
    session = process_registry.spawn_local("sleep 30", task_id="t-fresh", owner_task_id="t-fresh")
    try:
        assert "stall_warning" not in process_registry.poll(session.id)
    finally:
        process_registry.kill_process(session.id)


def test_a_job_handed_to_the_parent_queues_one_stall_event(tmp_path):
    while True:
        try:
            process_registry.completion_queue.get_nowait()
        except queue.Empty:
            break
    session = process_registry.spawn_local(f"bash -c 'until [ -f {tmp_path}/never ]; do sleep 0.2; done'",
                                           task_id="t-parent", owner_task_id="t-parent")
    session.handoff_note = "wait for the producer"
    try:
        def events():
            found = []
            while True:
                try:
                    evt = process_registry.completion_queue.get_nowait()
                except queue.Empty:
                    return found
                found.append(evt)
        seen = []
        wait_until(lambda: seen.extend(events()) or [e for e in seen if e.get("type") == "watch_stalled"],
                   timeout=20, what="the stall event")
        time.sleep(THRESHOLD + 1.0)
        seen.extend(events())
        stalled = [e for e in seen if e.get("type") == "watch_stalled" and e["session_id"] == session.id]
        assert len(stalled) == 1
        from tools.process_registry_notifications import format_process_notification
        text = format_process_notification(stalled[0])
        assert "idle" in text and str(tmp_path / "never") in text
    finally:
        process_registry.kill_process(session.id)
