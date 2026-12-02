"""A quiet job on a device (or any non-local backend) wakes its owner, and so does a long-quiet job of any kind (patch 0221).

The first stall check read CPU time from the pod's ``/proc``, so a job the pod does not run could never be called
stalled, and a polling loop with no deadline (a CI watcher printing nothing) kept its subagent "waiting" for hours.
Now a job whose CPU cannot be read is judged by its output alone, and any watched or handed-off job that prints nothing
for ``terminal.stall_quiet_wake_minutes`` (default 120) wakes its owner whatever its CPU.

Real processes and registry; ``ShellDevice`` runs each command in a fresh bash as a device does (``spawn_via_env``).
"""

import json
import queue
import subprocess
import tempfile
import time

import pytest

try:
    from tests.tools.test_delegate_child_wait import (
        _clean_state, _completions, _fake_child, _Parent, _call, _sid, seams,
    )

    def _dispatch():
        return _call(_Parent(), "go")["delegation_id"]
except ImportError:  # the Hermes this patch also builds on keeps these seams in test_delegate_resume_action
    from tests.tools.test_delegate_resume_action import (
        SID, _Parent, _call, _clean_state, _completions, _db, _fake_child, _finished_child, seams,
    )

    def _sid():
        return SID

    def _dispatch():
        db = _db()
        _finished_child(db)
        return _call(_Parent(db), subagent_id=SID, message="go")["run_id"]
from tests.waiting import wait_until
from tools import process_registry_stall as stall
from tools.delegate_tool_registry import _active_subagents
from tools.process_registry import _handle_process, process_registry

THRESHOLD = 2.0


class ShellDevice:
    def __init__(self, tmp):
        self.tmp = str(tmp)

    def get_temp_dir(self):
        return self.tmp

    def execute(self, command, cwd="", timeout=10, **_kwargs):
        with tempfile.TemporaryFile(mode="w+") as out:
            code = subprocess.run(["bash", "-c", command], check=False, cwd=cwd or self.tmp, stdout=out,
                                  stderr=subprocess.STDOUT, stdin=subprocess.DEVNULL, timeout=timeout,
                                  start_new_session=True).returncode
            out.seek(0)
            return {"output": out.read(), "returncode": code}


@pytest.fixture(autouse=True)
def short_windows(monkeypatch):
    monkeypatch.setattr(stall, "stall_threshold_seconds", lambda: THRESHOLD)
    monkeypatch.setattr(stall, "SAMPLE_SECONDS", 0.2)
    monkeypatch.setattr(stall, "CPU_WINDOW_SECONDS", 1.0)
    monkeypatch.setattr(stall, "TICK_SECONDS", 0.3)
    monkeypatch.setattr("tools.process_registry.ENV_POLL_INTERVAL_SECONDS", 0.2)


@pytest.fixture
def device(tmp_path):
    return ShellDevice(tmp_path)


def _device_job(device, command, owner):
    return process_registry.spawn_via_env(device, command, task_id=owner, owner_task_id=owner, backend="device")


def _waiting_child(start):
    """First round starts the job with ``start(owner)`` and hands it off with resume_on_exit; every later round only
    records its input."""
    child = _fake_child()
    child._interrupt_requested = False
    child.interrupt.side_effect = lambda *a, **k: setattr(child, "_interrupt_requested", True)
    seen = {}

    def converse(**kwargs):
        child.conversations.append(kwargs)
        if len(child.conversations) == 1:
            sid = _sid()
            session = seen["session"] = start(sid)
            json.loads(_handle_process({"action": "handoff", "session_id": session.id, "data": "job",
                                        "resume_on_exit": True}, task_id=sid))
        return {"final_response": "waiting", "completed": True, "interrupted": False, "api_calls": 1, "messages": []}

    child.run_conversation.side_effect = converse
    child.seen = seen
    return child


def _start(seams, start):
    child = _waiting_child(start)
    seams(child)
    run_id = _dispatch()
    wait_until(lambda: any(r.get("status") == "waiting" for r in _active_subagents.values()), what="waiting")
    return child, run_id


def _finish(child):
    session = child.seen["session"]
    if not session.exited:
        process_registry.kill_process(session.id)


def _stall_wakes(child):
    return [c["user_message"] for c in child.conversations[1:] if "idle" in c["user_message"]
            or "printed nothing" in c["user_message"]]


def test_a_quiet_device_job_wakes_the_subagent_that_watches_it(seams, device):
    child, run_id = _start(seams, lambda owner: _device_job(device, "sleep 600", owner))
    try:
        session = child.seen["session"]
        assert session.env_ref is device and session.pid_scope == "sandbox"
        wait_until(lambda: _stall_wakes(child), timeout=20, what="the stall wake-up of a device job")
        message = _stall_wakes(child)[0]
        assert "sleep 600" in message and "idle" in message and "has run for" in message
        assert "no output" in message and "CPU" in message  # why it was judged without CPU
        assert "still running" in message
        time.sleep(THRESHOLD + 1.5)
        assert len(_stall_wakes(child)) == 1  # once per stall
        assert not session.exited and _completions(run_id) == []
    finally:
        _finish(child)
        wait_until(lambda: _completions(run_id), timeout=30, what="completion")


def test_a_device_job_that_prints_steadily_never_wakes_its_owner(seams, device):
    child, run_id = _start(seams, lambda owner: _device_job(device, "while true; do echo tick; sleep 0.3; done", owner))
    try:
        time.sleep(THRESHOLD * 2.5)
        assert _stall_wakes(child) == [] and len(child.conversations) == 1
    finally:
        _finish(child)
        wait_until(lambda: _completions(run_id), timeout=30, what="completion")


def test_a_device_job_that_resumes_and_stalls_again_wakes_again(seams, device, tmp_path):
    flag = tmp_path / "go"
    script = f"until [ -f {flag} ]; do sleep 0.2; done; echo resumed; sleep 600"
    child, run_id = _start(seams, lambda owner: _device_job(device, script, owner))
    try:
        wait_until(lambda: len(_stall_wakes(child)) == 1, timeout=20, what="first stall wake")
        flag.write_text("x")
        wait_until(lambda: len(_stall_wakes(child)) == 2, timeout=30, what="second stall wake")
    finally:
        _finish(child)
        wait_until(lambda: _completions(run_id), timeout=30, what="completion")


def test_poll_and_list_warn_about_an_idle_device_job(seams, device):
    child, run_id = _start(seams, lambda owner: _device_job(device, "sleep 600", owner))
    try:
        session = child.seen["session"]
        wait_until(lambda: _stall_wakes(child), timeout=20, what="the stall wake-up")
        polled = json.loads(_handle_process({"action": "poll", "session_id": session.id}, task_id=_sid()))
        assert "idle" in polled["stall_warning"] and "sleep 600" in polled["stall_warning"]
        listed = json.loads(_handle_process({"action": "list"}, task_id=_sid()))["processes"]
        assert "idle" in next(p for p in listed if p["session_id"] == session.id)["stall_warning"]
    finally:
        _finish(child)
        wait_until(lambda: _completions(run_id), timeout=30, what="completion")


def _drain():
    found = []
    while True:
        try:
            found.append(process_registry.completion_queue.get_nowait())
        except queue.Empty:
            return found


def test_a_device_job_handed_to_the_parent_queues_one_stall_event(device):
    _drain()
    session = _device_job(device, "sleep 600", "t-parent")
    session.handoff_note = "watch the CI run"
    try:
        seen = []
        wait_until(lambda: seen.extend(_drain()) or [e for e in seen if e.get("type") == "watch_stalled"],
                   timeout=20, what="the stall event of a device job")
        time.sleep(THRESHOLD + 1.0)
        seen.extend(_drain())
        stalled = [e for e in seen if e.get("type") == "watch_stalled" and e["session_id"] == session.id]
        assert len(stalled) == 1
        from tools.process_registry_notifications import format_process_notification
        text = format_process_notification(stalled[0])
        assert "sleep 600" in text and "idle" in text
    finally:
        process_registry.kill_process(session.id)


POLL_LOOP = "while :; do date +%s >/dev/null; : $(seq 1 2000); done"  # busy, prints nothing, never ends


def test_a_busy_job_that_prints_nothing_for_hours_wakes_its_owner_once(seams, monkeypatch):
    monkeypatch.setattr(stall, "quiet_threshold_seconds", lambda: 5.0)
    child, run_id = _start(seams, lambda owner: process_registry.spawn_local(
        f"bash -c '{POLL_LOOP}'", task_id=owner, owner_task_id=owner))
    try:
        wait_until(lambda: _stall_wakes(child), timeout=30, what="the quiet wake-up")
        message = _stall_wakes(child)[0]
        assert "printed nothing" in message and "date +%s" in message and "has run for" in message
        assert "deadline" in message  # a polling loop with no deadline looks like this
        time.sleep(8.0)
        assert len(_stall_wakes(child)) == 1  # busy CPU must not re-arm it every sample
        assert not child.seen["session"].exited
    finally:
        _finish(child)
        wait_until(lambda: _completions(run_id), timeout=30, what="completion")


def test_a_busy_job_that_prints_now_and_then_is_not_long_quiet(seams, monkeypatch):
    monkeypatch.setattr(stall, "quiet_threshold_seconds", lambda: 5.0)
    script = "while :; do echo tick; for i in $(seq 1 20000); do :; done; done"
    child, run_id = _start(seams, lambda owner: process_registry.spawn_local(
        f"bash -c '{script}'", task_id=owner, owner_task_id=owner))
    try:
        time.sleep(8.0)
        assert _stall_wakes(child) == [] and len(child.conversations) == 1
    finally:
        _finish(child)
        wait_until(lambda: _completions(run_id), timeout=30, what="completion")


def test_the_quiet_limit_is_two_hours_by_default_and_zero_turns_it_off(monkeypatch):
    values = {}
    from hermes_cli import config
    monkeypatch.setattr(config, "read_raw_config", lambda: {"terminal": values})
    assert stall.quiet_threshold_seconds() == 120 * 60
    values["stall_quiet_wake_minutes"] = 30
    assert stall.quiet_threshold_seconds() == 30 * 60
    values["stall_quiet_wake_minutes"] = 0
    assert stall.quiet_threshold_seconds() == 0
