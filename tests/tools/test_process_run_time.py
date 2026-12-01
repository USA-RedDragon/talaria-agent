"""A background command's start and end times reach the hub: the launch result, poll, wait, log, list and the notice."""

import json
import time

import pytest

from tests.waiting import wait_until
from tools.process_registry import process_registry
from tools.process_registry_notifications import format_process_notification, run_time
from tools.terminal_tool_background import spawn_background_process

pytestmark = [pytest.mark.platforms("linux"), pytest.mark.live_system_guard_bypass]


def _finished(command="echo hi"):
    session = process_registry.spawn_local(command, task_id="rt", owner_task_id="rt", session_key="rt")
    wait_until(lambda: session.exited, what="the command to exit")
    return session


def test_launch_result_has_start_time_and_folder(tmp_path):
    before = time.time()
    result = json.loads(spawn_background_process(
        command="sleep 5", env=None, env_type="local", effective_task_id="rt", task_id="rt", session_key="rt",
        workdir=str(tmp_path), cwd=str(tmp_path), effective_pty=False, notify_on_complete=False,
        watch_patterns=None, approval_note=None, pty_disabled_reason=None,
    ))
    try:
        assert before - 1 <= result["started_at"] <= time.time() + 1
        assert result["cwd"] == str(tmp_path)
    finally:
        process_registry.kill_process(result["session_id"])


def test_poll_of_an_exited_command_reports_how_long_it_ran_not_the_time_since():
    session = _finished()
    session.exited_at = session.started_at + 134
    session.started_at -= 500  # long ago: uptime must stop at the exit
    session.exited_at -= 500
    polled = process_registry.poll(session.id)
    assert polled["uptime_seconds"] == 134
    assert polled["started_at"] == session.started_at and polled["exited_at"] == session.exited_at


def test_poll_of_a_running_command_has_its_start():
    session = process_registry.spawn_local("sleep 30", task_id="rt", owner_task_id="rt", session_key="rt")
    try:
        polled = process_registry.poll(session.id)
        assert polled["status"] == "running" and polled["started_at"] == session.started_at
        assert "exited_at" not in polled
        listed = next(e for e in process_registry.list_sessions() if e["session_id"] == session.id)
        assert listed["started_at_unix"] == session.started_at
        assert listed["uptime_seconds"] <= 2
    finally:
        process_registry.kill_process(session.id)


def test_wait_log_and_list_carry_the_times():
    session = _finished()
    waited = process_registry.wait(session.id, timeout=5)
    assert waited["status"] == "exited"
    assert waited["started_at"] == session.started_at and waited["exited_at"] == session.exited_at
    assert waited["ran_for"] == run_time(session.exited_at - session.started_at)
    logged = process_registry.read_log(session.id)
    assert logged["started_at"] == session.started_at
    listed = [e for e in process_registry.list_sessions(include_retained=True) if e["session_id"] == session.id]
    assert listed and listed[0]["started_at_unix"] == session.started_at and listed[0]["exited_at"] == session.exited_at


def test_wait_timeout_has_the_start():
    session = process_registry.spawn_local("sleep 30", task_id="rt", owner_task_id="rt", session_key="rt")
    try:
        waited = process_registry.wait(session.id, timeout=1)
        assert waited["status"] == "timeout" and waited["started_at"] == session.started_at
        assert "ran_for" not in waited
    finally:
        process_registry.kill_process(session.id)


@pytest.mark.parametrize("seconds, text", [(0, "0.0s"), (0.04, "0.0s"), (0.43, "0.4s"), (9.94, "9.9s"), (9.96, "10s"),
                                           (41, "41s"), (134, "2m 14s"), (120, "2m"), (3900, "1h 5m")])
def test_run_time_text(seconds, text):
    assert run_time(seconds) == text


def _event(**extra):
    return {"type": "completion", "session_id": "proc_x", "command": "make build", "exit_code": 0,
            "output": "ok", "started_at": 1000.0, **extra}


def test_a_normal_finish_notice_says_how_long_it_ran():
    text = format_process_notification(_event(exited_at=1134.4))
    assert text.startswith("[IMPORTANT: Background process proc_x completed normally (exit code 0).\nRan for 2m 14s.\n")
    assert "Command: make build\nOutput:\nok]" in text


def test_a_failed_finish_notice_says_how_long_it_ran():
    text = format_process_notification(_event(exit_code=2, exited_at=1041))
    assert "exited (exit code 2).\nRan for 41s.\n" in text


def test_a_notice_without_an_end_time_has_no_run_line():
    assert "Ran for" not in format_process_notification(_event())


def _env_config(cwd):
    return {
        "env_type": "local", "timeout": 180, "cwd": str(cwd), "host_cwd": None, "modal_mode": "auto",
        "docker_image": "", "modal_image": "", "daytona_image": "",
    }


@pytest.mark.parametrize("command, low, high", [("true", 0.0, 0.9), ("sleep 1.3", 1.2, 2.4)])
def test_a_foreground_command_result_says_how_long_it_ran(tmp_path, monkeypatch, command, low, high):
    from unittest.mock import patch

    from tools.terminal_tool import terminal_tool

    monkeypatch.setenv("HERMES_HOME", str(tmp_path / "hh"))
    with patch("tools.terminal_tool._get_env_config", return_value=_env_config(tmp_path)), \
         patch("tools.terminal_tool._start_cleanup_thread"), \
         patch("tools.terminal_tool._check_all_guards", return_value={"approved": True}):
        result = json.loads(terminal_tool(command=command, task_id="rt-fg"))
    assert result["exit_code"] == 0
    assert result["ran_for"].endswith("s") and low <= float(result["ran_for"][:-1]) <= high


def test_a_gateway_completion_event_carries_the_end_time():
    from types import SimpleNamespace

    from gateway.run_notifications import GatewayNotificationsMixin

    proc = SimpleNamespace(command="make build", output_buffer="ok", exit_code=0, completion_reason="exited",
                           termination_source="", started_at=1000.0, exited_at=1134.4, owner_task_id="", task_id="")
    evt = GatewayNotificationsMixin._build_process_completion_event({}, proc, "proc_x")
    assert evt["exited_at"] == 1134.4
    assert "Ran for 2m 14s." in format_process_notification(evt)
