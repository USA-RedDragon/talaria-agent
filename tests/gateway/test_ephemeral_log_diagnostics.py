import logging
import os
import threading
from types import SimpleNamespace

import pytest


@pytest.fixture
def roots(monkeypatch, tmp_path):
    home = tmp_path / "profile-home"
    scratch = tmp_path / "scratch"
    monkeypatch.setenv("HERMES_HOME", str(home))
    monkeypatch.setenv("HERMES_SCRATCH_ROOT", str(scratch))
    monkeypatch.delenv("HERMES_LOG_TARGET", raising=False)
    return home, scratch


def test_startup_watchdog_dump_is_scratch_only(roots, monkeypatch):
    import builtins
    from hermes_startup_watchdog import _write_dump_record

    home, scratch = roots
    load = builtins.__import__

    def no_logging_setup(name, *args, **kwargs):
        if name == "hermes_logging":
            raise AssertionError("file diagnostics must survive a stuck logging import")
        return load(name, *args, **kwargs)

    with monkeypatch.context() as m:
        m.setattr(builtins, "__import__", no_logging_setup)
        _write_dump_record({"tag": "startup-witness"})
    assert not (home / "logs").exists()
    assert "startup-witness" in (scratch / "logs" / "gateway-startup-watchdog.log").read_text()


@pytest.mark.parametrize("target", ["stdout-json", "stdout-text"])
def test_startup_watchdog_emits_before_logging_setup(roots, monkeypatch, capsys, target):
    from hermes_startup_watchdog import _write_dump_record

    home, scratch = roots
    monkeypatch.setenv("HERMES_LOG_TARGET", target)
    _write_dump_record({"tag": "startup-witness", "pid": os.getpid()})
    out, err = capsys.readouterr()
    assert not (home / "logs").exists()
    assert not (scratch / "logs").exists()
    assert "startup-witness" in out
    assert err == ""
    if target == "stdout-json":
        import json
        assert "startup-witness" in json.loads(out)["message"]


def test_shutdown_watchdog_dump_is_scratch_only(roots):
    from gateway.shutdown_watchdog import get_shutdown_watchdog_dump_path, _write_watchdog_dump

    home, scratch = roots
    _write_watchdog_dump(get_shutdown_watchdog_dump_path(), delay_s=5, snapshot=None)
    assert not (home / "logs").exists()
    assert (scratch / "logs" / "gateway-shutdown-watchdog.log").is_file()


@pytest.mark.parametrize("target", ["stdout-json", "stdout-text"])
def test_shutdown_watchdog_stream_does_not_copy_raw_stacks(roots, monkeypatch, capsys, target):
    from gateway.shutdown_watchdog import get_shutdown_watchdog_dump_path, _write_watchdog_dump

    home, scratch = roots
    monkeypatch.setenv("HERMES_LOG_TARGET", target)
    _write_watchdog_dump(get_shutdown_watchdog_dump_path(), delay_s=5, snapshot=None)
    out, err = capsys.readouterr()
    assert not (home / "logs").exists()
    assert not (scratch / "logs").exists()
    assert "after 5s" in out
    assert "most recent call first" not in out
    assert err == ""


def test_loop_stall_dump_is_scratch_only(roots):
    import asyncio
    from gateway.stall_watchdog import StallWatchdog, stalls_dir

    home, scratch = roots
    loop = asyncio.new_event_loop()
    try:
        path = StallWatchdog(loop, stalls_dir(), threshold_s=2)._write(5)
        assert path is not None
        assert path.parent == scratch / "logs" / "stalls"
        assert path.is_file()
        assert not (home / "logs").exists()
    finally:
        loop.close()


def test_loop_stall_stream_uses_summary_without_file(roots, monkeypatch, caplog):
    import asyncio
    from gateway.stall_watchdog import StallWatchdog, stalls_dir

    home, scratch = roots
    monkeypatch.setenv("HERMES_LOG_TARGET", "stdout-json")
    loop = asyncio.new_event_loop()
    try:
        watchdog = StallWatchdog(loop, stalls_dir(), threshold_s=2)
        with caplog.at_level(logging.INFO):
            assert watchdog._write(5) is None
        assert watchdog.reports == 1
        assert "loop stalled" in caplog.text.lower()
        assert not (home / "logs").exists()
        assert not (scratch / "logs").exists()
    finally:
        loop.close()


def test_cpu_sampler_stream_does_not_write_profiles_or_bursts(roots, monkeypatch):
    from gateway.cpu_sampler import CpuSampler

    home, scratch = roots
    monkeypatch.setenv("HERMES_LOG_TARGET", "stdout-json")
    sampler = CpuSampler()
    assert "rpc fixture" in sampler.write_burst(scratch / "logs" / "stalls", "fixture", 5, 0, 5)
    assert "total=" in sampler.write_report(scratch / "logs" / "cpu-profile.txt", window_s=5)
    assert not (home / "logs").exists()
    assert not (scratch / "logs").exists()


def test_stop_trace_writes_to_scratch_off_the_caller_thread(roots, monkeypatch):
    import builtins
    from gateway import stop_trace

    home, scratch = roots
    monkeypatch.setattr(stop_trace, "_trace", None)
    monkeypatch.setattr(stop_trace, "_TAIL_S", 0)
    opened_on = []

    def trace_open(*args, **kwargs):
        opened_on.append(threading.get_ident())
        return builtins.open(*args, **kwargs)

    monkeypatch.setattr(stop_trace, "open", trace_open, raising=False)
    stop_trace.arm(SimpleNamespace(config=SimpleNamespace(stop_trace=True)), "fixture")
    stop_trace.mark("fixture mark")
    stop_trace.finish("fixture finish")
    stop_trace._trace.thread.join(timeout=2)
    assert not stop_trace._trace.thread.is_alive()
    assert opened_on and threading.get_ident() not in opened_on
    assert not (home / "stop-trace").exists()
    text = (scratch / "stop-trace" / f"{os.getpid()}.log").read_text()
    assert "ARMED fixture" in text and "MARK fixture mark" in text and "MARK fixture finish" in text


def test_stop_trace_stream_keeps_markers_but_does_not_sample(roots, monkeypatch, caplog):
    from gateway import stop_trace

    home, scratch = roots
    monkeypatch.setenv("HERMES_LOG_TARGET", "stdout-json")
    monkeypatch.setattr(stop_trace, "_trace", None)
    monkeypatch.setattr(stop_trace, "_TAIL_S", 0)
    with caplog.at_level(logging.INFO):
        stop_trace.arm(SimpleNamespace(config=SimpleNamespace(stop_trace=True)), "fixture")
        stop_trace.mark("fixture mark")
        stop_trace.finish("fixture finish")
        trace = stop_trace._trace
        if trace.thread is not None:
            trace.thread.join(timeout=2)
    assert not (home / "stop-trace").exists()
    assert not (scratch / "stop-trace").exists()
    assert "ARMED fixture" in caplog.text and "MARK fixture mark" in caplog.text and "MARK fixture finish" in caplog.text
    assert "SAMPLE" not in caplog.text


@pytest.mark.asyncio
async def test_startup_starts_cpu_sampler_off_loop_with_scratch_path(roots, monkeypatch):
    from gateway import cpu_sampler, stall_watchdog, switch_interval, status
    from gateway.run_startup import GatewayStartupMixin

    _, scratch = roots
    calls = []
    runner = SimpleNamespace(
        config=SimpleNamespace(sessions_dir="fixture"),
        _stall_watchdog=object(),
        _start_loop_liveness_guards=lambda *_: None,
        _start_log_systemd_timing_alignment=lambda: None,
        _start_log_retired_session_reset=lambda: None,
        _log_agent_budget=lambda: None,
    )
    monkeypatch.setattr(switch_interval, "apply", lambda: None)
    monkeypatch.setattr(stall_watchdog, "_setting", lambda *_: True)
    monkeypatch.setattr(status, "write_runtime_status", lambda **_: True)
    monkeypatch.setattr("agent.monitoring.gateway_health_export.start_gateway_health_export", lambda *_: None)
    monkeypatch.setattr("hermes_cli.security_advisories.detect_compromised", list)
    monkeypatch.setattr(cpu_sampler, "start", lambda path: calls.append((path, threading.get_ident())))
    await GatewayStartupMixin._start_log_startup_environment(runner)
    (path, thread), = calls
    assert path == scratch / "logs"
    assert thread != threading.get_ident()


def test_sigusr2_stack_target_creation_is_deferred_until_worker_write(roots, monkeypatch):
    import signal
    from gateway import stack_dump

    if not hasattr(signal, "SIGUSR2"):
        pytest.skip("SIGUSR2 unavailable")
    home, scratch = roots
    path = scratch / "logs" / "stalls" / "sigusr2.txt"
    monkeypatch.setattr(signal, "signal", lambda *_: None)
    try:
        assert stack_dump.install(path)
        assert not path.parent.exists()
        stack_dump._write_dump()
        assert "stack dump" in path.read_text()
        assert not (home / "logs").exists()
    finally:
        stack_dump.uninstall()


def test_sigusr2_stream_emits_summary_without_stack_dump(roots, monkeypatch, caplog):
    import signal
    from gateway import stack_dump

    if not hasattr(signal, "SIGUSR2"):
        pytest.skip("SIGUSR2 unavailable")
    home, scratch = roots
    path = scratch / "logs" / "stalls" / "sigusr2.txt"
    monkeypatch.setattr(signal, "signal", lambda *_: None)
    monkeypatch.setenv("HERMES_LOG_TARGET", "stdout-json")
    try:
        assert stack_dump.install(path)
        with caplog.at_level(logging.WARNING):
            stack_dump._write_dump()
        assert "SIGUSR2" in caplog.text
        assert "most recent call first" not in caplog.text
        assert not path.parent.exists()
        assert not (home / "logs").exists()
    finally:
        stack_dump.uninstall()


def test_reentrant_sigusr2_coalesces_without_reentering_wakeup(monkeypatch):
    from gateway import stack_dump

    calls = []

    class ReentrantWake:
        def set(self):
            calls.append("wake")
            if len(calls) == 1:
                stack_dump._on_signal(0, None)

    monkeypatch.setattr(stack_dump, "_wake", ReentrantWake())
    stack_dump._on_signal(0, None)
    assert calls == ["wake"]


def test_faulthandler_path_uses_scratch_by_default(roots):
    from pathlib import Path
    from gateway.run_startup import GatewayStartupMixin

    home, scratch = roots
    runner = GatewayStartupMixin()
    runner.config = SimpleNamespace()
    assert Path(runner._faulthandler_log_path()) == scratch / "logs" / "gateway_faulthandler.log"
    assert not (home / "logs").exists()
    assert not (scratch / "logs").exists()


def test_tool_debug_payload_stays_in_scratch_even_in_stdout_mode(roots, monkeypatch, capsys):
    from tools.debug_helpers import DebugSession

    home, scratch = roots
    monkeypatch.setenv("HERMES_LOG_TARGET", "stdout-json")
    monkeypatch.setenv("TEST_LOG_DEBUG", "true")
    debug = DebugSession("fixture", env_var="TEST_LOG_DEBUG")
    debug.log_call("fixture", {"data": "raw tool witness"})
    debug.save()
    path, = (scratch / "logs").glob("fixture_debug_*.json")
    assert "raw tool witness" in path.read_text()
    assert "raw tool witness" not in capsys.readouterr().out
    assert not (home / "logs").exists()


def test_mcp_log_and_tail_use_scratch(roots, monkeypatch, capsys):
    from hermes_cli.logs import list_logs, log_file_path
    from tools.mcp_tool_config import (
        _close_mcp_stderr_logs, _get_mcp_stderr_log, _tail_server_stderr, _write_stderr_log_header,
    )

    home, scratch = roots
    monkeypatch.setenv("HERMES_LOG_TARGET", "stdout-json")
    try:
        _write_stderr_log_header("fixture")
        handle = _get_mcp_stderr_log()
        assert handle.fileno() >= 0
        handle.write("MCP diagnostic fixture\n")
        assert "MCP diagnostic fixture" in _tail_server_stderr("fixture")
        assert "MCP diagnostic fixture" in (scratch / "logs" / "mcp-stderr.log").read_text()
        assert log_file_path("mcp") == scratch / "logs" / "mcp-stderr.log"
        assert not (home / "logs").exists()
        list_logs()
        assert "mcp-stderr.log (scratch)" in capsys.readouterr().out
    finally:
        _close_mcp_stderr_logs()


def test_subagent_timeout_diagnostic_stays_in_scratch(roots, monkeypatch):
    from pathlib import Path
    from tools.delegate_tool_child_run import _dump_subagent_timeout_diagnostic

    home, scratch = roots
    monkeypatch.setenv("HERMES_LOG_TARGET", "stdout-json")
    path = _dump_subagent_timeout_diagnostic(
        child=SimpleNamespace(), task_index=1, timeout_seconds=2,
        duration_seconds=2, worker_thread=None, goal="fixture goal",
    )
    assert Path(path).parent == scratch / "logs"
    assert "fixture goal" in Path(path).read_text()
    assert not list((home / "logs").glob("subagent-timeout-*.log"))


@pytest.mark.asyncio
async def test_scratch_primary_log_readers_keep_receipts_and_other_logs_in_home(roots, capsys):
    from hermes_cli.debug import _capture_log_snapshot
    from hermes_cli.logs import list_logs, log_file_path
    from hermes_cli.web_routers.status import get_logs

    home, scratch = roots
    (home / "logs").mkdir(parents=True)
    (scratch / "logs").mkdir(parents=True)
    for name in ("agent", "errors", "gateway"):
        filename = f"{name}.log"
        (home / "logs" / filename).write_text("stale fixture\n")
        (scratch / "logs" / filename).write_text(f"scratch {name} fixture\n")
        assert log_file_path(name) == scratch / "logs" / filename
        assert _capture_log_snapshot(name, tail_lines=1).tail_text == f"scratch {name} fixture"
        assert await get_logs(file=name) == {"file": name, "lines": [f"scratch {name} fixture\n"]}
    assert log_file_path("gui") == home / "logs" / "gui.log"
    assert log_file_path("update") == home / "logs" / "update.log"
    list_logs()
    output = capsys.readouterr().out
    assert "agent.log (scratch)" in output
    assert output.count("agent.log") == 1


def test_startup_failure_log_hint_points_at_scratch_primary_log(roots, monkeypatch):
    from gateway import status
    from hermes_cli.gateway_runtime_start import startup_failure_report

    home, scratch = roots
    monkeypatch.setattr(status, "read_runtime_status", lambda _: {"pid": 1, "exit_reason": "test refusal"})
    report = startup_failure_report(home, 0, 78, pid=1)
    assert "test refusal" in report
    assert str(scratch / "logs" / "gateway.log") in report


@pytest.mark.parametrize("writer", ["cli", "ledger"])
@pytest.mark.parametrize("target", ["file", "stdout-json", "stdout-text"])
def test_gateway_exit_diag_writers_route_by_target(roots, monkeypatch, caplog, capsys, writer, target):
    import json
    from gateway.lifecycle_ledger import _append_exit_diag
    from hermes_cli.gateway import _make_exit_diag

    home, scratch = roots
    monkeypatch.setenv("HERMES_LOG_TARGET", target)
    monkeypatch.setenv("HERMES_GATEWAY_EXIT_DIAG", "1")
    tag = "gateway.exit_fixture"
    with caplog.at_level(logging.INFO):
        if writer == "cli":
            _make_exit_diag()(tag, exit_code=75, argv=["never-stream-this-fixture"], traceback="private fixture")
        else:
            _append_exit_diag({"tag": tag, "exit_code": 75, "traceback": "private fixture"}, home)
    assert not (home / "logs" / "gateway-exit-diag.log").exists()
    path = scratch / "logs" / "gateway-exit-diag.log"
    if target == "file":
        line = json.loads(path.read_text())
        assert line["tag"] == tag and line["exit_code"] == 75
        assert line["traceback"] == "private fixture"
    else:
        assert not path.exists()
        out = capsys.readouterr().out
        if writer == "cli" and target == "stdout-json":
            out = json.loads(out)["message"]
        evidence = out + caplog.text
        assert tag in evidence and "75" in evidence
        assert "private fixture" not in evidence and "never-stream-this-fixture" not in evidence


def test_windows_deep_status_reads_exit_diagnostic_from_scratch(roots, monkeypatch):
    from hermes_cli import gateway_windows

    home, scratch = roots
    monkeypatch.setattr(gateway_windows, "_hermes_home", lambda: home)
    for name in ("_probe_pid_file", "_probe_lock_file", "_probe_running_pid", "_probe_pid_exists", "_probe_state_file"):
        monkeypatch.setattr(gateway_windows, name, lambda *_: None)
    paths = []
    monkeypatch.setattr(gateway_windows, "_probe_exit_diag", paths.append)
    gateway_windows._print_deep_probes()
    assert paths == [scratch / "logs" / "gateway-exit-diag.log"]


def test_foreground_gateway_stdout_json_suppresses_decorative_banner(roots, monkeypatch, capsys):
    import atexit
    import json
    from gateway import run
    from hermes_cli import gateway

    def noop(*args, **kwargs):
        pass

    monkeypatch.setenv("HERMES_LOG_TARGET", "stdout-json")
    monkeypatch.setenv("HERMES_GATEWAY_EXIT_DIAG", "1")
    monkeypatch.delenv("INVOCATION_ID", raising=False)
    for name in ("_guard_official_docker_root_gateway", "_attach_to_host_gateway_or_guard",
                 "_guard_supervised_gateway_conflict", "_guard_existing_gateway_process_conflict",
                 "_apply_startup_watchdog_config", "_respawn_storm_backoff", "_gateway_detached_env",
                 "_windows_gateway_should_absorb_console_controls", "supports_systemd_services"):
        monkeypatch.setattr(gateway, name, noop)
    monkeypatch.setattr("hermes_cli.observability.shared_metrics_process.begin_process", noop)
    monkeypatch.setattr(atexit, "register", noop)
    monkeypatch.setattr(run, "_exit_after_graceful_shutdown", noop)

    async def start(**_):
        return True

    monkeypatch.setattr(run, "start_gateway", start)
    gateway.run_gateway()
    stdout = capsys.readouterr().out
    assert "Hermes Gateway Starting" not in stdout
    assert "gateway.start" in "\n".join(json.loads(line)["message"] for line in stdout.splitlines())
