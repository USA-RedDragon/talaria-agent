"""Quality gates and plan-step artifacts for a chat bound to a device: they run on the session's
terminal environment (the device), not inside the Hermes pod, whose filesystem has no such folder."""

from __future__ import annotations

import os
import subprocess
import time
from pathlib import Path
from unittest.mock import patch

import pytest

import tools.terminal_tool as tt
from hermes_cli import goals
from hermes_cli.goals import GoalGate, GoalManager

DECLARED = "/home/reddragon/spare/relift-devicegates-test"  # a folder only the device has
OFFLINE = ("[device upstairs-pc is not connected; session s is bound to it (" + DECLARED
           + "), so the command did not run]")


class FakeDevice:
    """A remote terminal environment: runs real shell commands in its own folder, which is
    the device's filesystem (the pod never sees DECLARED)."""

    env_type = "device"
    uses_host_filesystem = False
    host_cwd = None

    def __init__(self, root: Path):
        self.root, self.cwd, self.offline, self.calls = root, DECLARED, False, []

    def execute(self, command, cwd="", timeout=None, **kwargs):
        self.calls.append({"command": command, "cwd": cwd, "timeout": timeout})
        if self.offline:
            return {"output": OFFLINE, "returncode": 255, "not_run": "device_offline"}
        try:
            proc = subprocess.run(command.replace(DECLARED, str(self.root)), shell=True, cwd=self.root,
                                  capture_output=True, text=True, timeout=timeout or 30, check=False)
        except subprocess.TimeoutExpired as exc:
            return {"output": (exc.stdout or b"").decode() if isinstance(exc.stdout, bytes) else (exc.stdout or ""),
                    "returncode": 124, "hermes_timed_out": True}
        return {"output": proc.stdout + proc.stderr, "returncode": proc.returncode}

    def cleanup(self):
        pass


@pytest.fixture
def hermes_home(tmp_path, monkeypatch):
    home = tmp_path / ".hermes"
    home.mkdir()
    monkeypatch.setattr(Path, "home", lambda: tmp_path)
    monkeypatch.setenv("HERMES_HOME", str(home))
    goals._DB_CACHE.clear()
    yield home
    goals._DB_CACHE.clear()


@pytest.fixture
def device(tmp_path, hermes_home, monkeypatch):
    from agent.runtime_cwd import reset_session_cwd, set_session_cwd

    root = tmp_path / "device-proj"
    root.mkdir()
    dev = FakeDevice(root)
    monkeypatch.setenv("TERMINAL_ENV", "device")
    monkeypatch.delenv("TERMINAL_CWD", raising=False)
    monkeypatch.setattr(tt, "_active_environments", {"default": dev})
    monkeypatch.setattr(tt, "_session_cwd", {})
    monkeypatch.setattr(tt, "_task_env_overrides", {})
    monkeypatch.setattr(tt, "_container_aliases", {})
    monkeypatch.setattr("tools.approval.check_all_command_guards",
                        lambda *a, **k: {"approved": True, "message": None}, raising=False)
    from tools.file_tools import clear_file_ops_cache

    clear_file_ops_cache()  # a cached file-ops handle would still point at an earlier test's device
    token = set_session_cwd(DECLARED)
    yield dev
    reset_session_cwd(token)
    clear_file_ops_cache()


def _mgr(sid):
    mgr = GoalManager(sid)
    mgr.set("ship it")
    return mgr


def _evaluate(mgr):
    with patch("hermes_cli.goals.judge_goal", return_value=("done", "ok", False, None, False)) as judge:
        return mgr.evaluate_after_turn("ready"), judge


def test_gate_runs_on_the_device_and_passes_by_exit_code(device):
    (device.root / "check.sh").write_text("echo on-the-device\nexit 0\n")
    mgr = _mgr("dg-pass")
    mgr.add_gate("sh check.sh")
    decision, judge = _evaluate(mgr)
    judge.assert_called_once()
    assert decision["verdict"] == "done"
    gate = mgr.state.gates[0]
    assert (gate.last_exit_code, gate.attempts) == (0, 0)
    assert "on-the-device" in gate.last_output_tail
    assert device.calls and device.calls[0]["command"] == "sh check.sh"
    assert device.calls[0]["timeout"] == goals.DEFAULT_GATE_TIMEOUT_SECONDS


def test_gate_fails_by_exit_code_with_the_output_tail(device):
    (device.root / "check.sh").write_text("echo broken-thing\nexit 3\n")
    mgr = _mgr("dg-fail")
    mgr.add_gate("sh check.sh")
    decision, judge = _evaluate(mgr)
    judge.assert_not_called()
    assert decision["verdict"] == "gate_failed" and decision["should_continue"] is True
    gate = mgr.state.gates[0]
    assert (gate.last_exit_code, gate.attempts) == (3, 1)
    assert "broken-thing" in gate.last_output_tail and "broken-thing" in decision["continuation_prompt"]


def test_gate_timeout_on_the_device_is_minus_one_and_passes_the_timeout_on(device):
    mgr = _mgr("dg-timeout")
    mgr.add_gate("sleep 5")
    mgr.state.gates[0].timeout_seconds = 1
    decision, _ = _evaluate(mgr)
    assert decision["verdict"] == "gate_failed"
    gate = mgr.state.gates[0]
    assert gate.last_exit_code == -1 and "timed out after 1s" in gate.last_output_tail
    assert device.calls[0]["timeout"] == 1


def test_device_offline_does_not_pause_or_burn_a_retry(device):
    device.offline = True
    mgr = _mgr("dg-offline")
    mgr.add_gate("true")
    turns = mgr.state.turns_used
    decision, judge = _evaluate(mgr)
    judge.assert_not_called()  # an unchecked gate never lets the judge call the goal done
    assert decision["status"] == "active" and decision["should_continue"] is False
    assert decision["verdict"] == "gate_not_run"
    assert "upstairs-pc" in decision["message"] and "offline" in decision["message"]
    gate = mgr.state.gates[0]
    assert (gate.attempts, gate.last_exit_code) == (0, None)
    assert mgr.state.status == "active" and mgr.state.turns_used == turns
    device.offline = False  # back online: the next check runs and passes
    decision, _ = _evaluate(mgr)
    assert decision["verdict"] == "done" and mgr.state.gates[0].last_exit_code == 0


def test_gate_runs_through_the_command_approval_guards(device, monkeypatch):
    seen = []

    def deny(command, env_type, **kwargs):
        seen.append((command, env_type))
        return {"approved": False, "message": "denied by the user", "description": "flagged"}

    monkeypatch.setattr(tt, "_check_all_guards", deny)
    mgr = _mgr("dg-approval")
    mgr.add_gate("rm -rf build")
    decision, judge = _evaluate(mgr)
    assert seen == [("rm -rf build", "device")]
    assert device.calls == []  # a denied gate never reached the device
    judge.assert_not_called()
    assert decision["status"] == "paused" and "denied by the user" in decision["message"]
    assert (mgr.state.gates[0].attempts, mgr.state.gates[0].last_exit_code) == (0, None)


def test_done_when_artifact_on_the_device_marks_the_step_done(device):
    mgr = GoalManager("dg-step")
    mgr.set("make it fast")
    mgr.add_step("Measure the baseline", blocks_edits=["src/**"], done_when="out/base.txt")
    sid = "dg-step"
    args = {"path": "src/a.c"}
    assert goals.edit_gate_refusal([sid], "patch", args, task_id="default") is not None  # nothing there yet
    (device.root / "out").mkdir()
    art = device.root / "out" / "base.txt"
    art.write_text("14.9 ms")
    new = time.time() + 5
    os.utime(art, (new, new))
    assert goals.edit_gate_refusal([sid], "patch", args, task_id="default") is None
    step = GoalManager(sid).state.plan[0]
    assert step.status == "done" and step.done_evidence.startswith("artifact out/base.txt modified ")
    assert not (Path(DECLARED) / "out").exists()  # the pod never had the folder


def test_local_session_gates_are_unchanged(tmp_path, hermes_home, monkeypatch):
    from agent.runtime_cwd import reset_session_cwd, set_session_cwd

    monkeypatch.setenv("TERMINAL_ENV", "local")
    ws = tmp_path / "ws"
    ws.mkdir()
    (ws / "check.sh").write_text("pwd\nexit 0\n")
    token = set_session_cwd(str(ws))
    try:
        mgr = _mgr("dg-local")
        mgr.add_gate("sh check.sh")
        with patch("tools.terminal_tool._acquire_env") as acquire:
            decision, _ = _evaluate(mgr)
        acquire.assert_not_called()
    finally:
        reset_session_cwd(token)
    assert decision["verdict"] == "done"
    assert str(ws.resolve()) in mgr.state.gates[0].last_output_tail


def test_local_session_with_a_missing_workspace_still_pauses(tmp_path, hermes_home, monkeypatch):
    from agent.runtime_cwd import reset_session_cwd, set_session_cwd

    monkeypatch.setenv("TERMINAL_ENV", "local")
    token = set_session_cwd(str(tmp_path / "gone"))
    try:
        mgr = _mgr("dg-local-gone")
        mgr.add_gate("true")
        decision, _ = _evaluate(mgr)
    finally:
        reset_session_cwd(token)
    assert decision["status"] == "paused" and "not a directory on this host" in decision["message"]


def test_container_backend_sessions_keep_running_gates_on_the_host(tmp_path, hermes_home, monkeypatch):
    from agent.runtime_cwd import reset_session_cwd, set_session_cwd

    monkeypatch.setenv("TERMINAL_ENV", "docker")
    ws = tmp_path / "mounted"
    ws.mkdir()
    (ws / "check.sh").write_text("pwd\nexit 0\n")
    token = set_session_cwd(str(ws))
    try:
        mgr = _mgr("dg-docker")
        mgr.add_gate("sh check.sh")
        with patch("tools.terminal_tool._acquire_env") as acquire:
            decision, _ = _evaluate(mgr)
        acquire.assert_not_called()
    finally:
        reset_session_cwd(token)
    assert decision["verdict"] == "done" and str(ws.resolve()) in mgr.state.gates[0].last_output_tail


# ── a plan step's artifact is checked at every goal evaluation, gated or not ──

def _gateless(sid, done_when="out/base.txt"):
    mgr = GoalManager(sid)
    mgr.set("make it fast")
    mgr.add_step("Measure the baseline", done_when=done_when)  # no --blocks-edits
    mgr.add_step("Fix the slowest stage")
    return mgr


def _artifact(root, mtime_offset):
    (root / "out").mkdir(exist_ok=True)
    art = root / "out" / "base.txt"
    art.write_text("14.9 ms")
    t = time.time() + mtime_offset
    os.utime(art, (t, t))


def test_gateless_step_with_a_newer_device_artifact_is_done_at_the_next_evaluation(device):
    mgr = _gateless("dg-gateless")
    _artifact(device.root, 5)
    with patch("hermes_cli.goals.judge_goal", return_value=("continue", "more", False, None, False)):
        decision = mgr.evaluate_after_turn("measured")
    step = GoalManager("dg-gateless").state.plan[0]
    assert step.status == "done" and step.done_evidence.startswith("artifact out/base.txt modified ")
    assert any("stat" in c["command"] for c in device.calls)  # it ran on the device
    assert not (Path(DECLARED) / "out").exists()
    assert mgr.state.current_step().id == 2
    assert "Fix the slowest stage" in decision["continuation_prompt"]


def test_gateless_step_with_an_older_artifact_stays_open(device):
    mgr = _gateless("dg-older")
    _artifact(device.root, -3600)
    old = mgr.state.plan[0].created_at - 60
    os.utime(device.root / "out" / "base.txt", (old, old))
    _evaluate(mgr)
    assert GoalManager("dg-older").state.plan[0].status == "open"
    assert mgr.state.current_step().id == 1


def test_a_later_step_can_complete_before_an_earlier_one(device):
    mgr = GoalManager("dg-order")
    mgr.set("g")
    mgr.add_step("first", done_when="out/first.txt")
    mgr.add_step("second", done_when="out/base.txt")
    _artifact(device.root, 5)
    _evaluate(mgr)
    plan = GoalManager("dg-order").state.plan
    assert [s.status for s in plan] == ["open", "done"]
    assert mgr.state.current_step().id == 1


def test_offline_device_leaves_a_gateless_step_open_and_counts_nothing(device):
    mgr = _gateless("dg-step-offline")
    _artifact(device.root, 5)
    device.offline = True
    with patch("hermes_cli.goals.judge_goal", return_value=("continue", "more", False, None, False)):
        mgr.evaluate_after_turn("measured")
        assert GoalManager("dg-step-offline").state.plan[0].status == "open"
        assert GoalManager("dg-step-offline").state.plan[0].done_evidence == ""
        device.offline = False
        mgr.evaluate_after_turn("measured")
    assert GoalManager("dg-step-offline").state.plan[0].status == "done"


def test_the_plan_view_checks_open_artifacts_too(device):
    mgr = _gateless("dg-render")
    _artifact(device.root, 5)
    assert "done" in mgr.render_plan().splitlines()[1].lower() or mgr.state.plan[0].status == "done"
    assert GoalManager("dg-render").state.plan[0].status == "done"


def test_each_open_artifact_is_statted_once_per_evaluation(device):
    mgr = _gateless("dg-once")
    mgr.add_step("third", done_when="out/third.txt")
    _evaluate(mgr)
    stats = [c for c in device.calls if "stat" in c["command"]]
    assert len(stats) == 2


def test_step_done_how_says_when_hermes_checks():
    step = goals.GoalStep(id=1, text="t", done_when="out/x.txt")
    how = goals._step_done_how(step)
    assert "next edit" not in how and "each goal check" in how
