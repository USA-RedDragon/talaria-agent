import asyncio
import logging
import signal
from types import SimpleNamespace

import pytest


def test_gateway_stream_mode_does_not_add_stderr_handler(monkeypatch):
    import hermes_logging
    from gateway import run, run_bootstrap

    monkeypatch.setenv("HERMES_LOG_TARGET", "stdout-json")
    monkeypatch.setattr(hermes_logging, "setup_logging", lambda **kwargs: None)
    monkeypatch.setattr(run, "_best_effort", lambda *args: None)
    root = logging.getLogger()
    level, handlers = root.level, list(root.handlers)
    try:
        run_bootstrap._start_gateway_configure_logging(2)
        assert root.handlers == handlers
    finally:
        root.handlers[:] = handlers
        root.setLevel(level)


@pytest.mark.asyncio
@pytest.mark.parametrize("target", ["file", "stdout-json"])
async def test_shutdown_forensics_respects_logging_target(tmp_path, monkeypatch, target, caplog):
    from gateway import run, run_bootstrap, shutdown_forensics, status, stop_trace, turn_carry

    scratch = tmp_path / "scratch"
    monkeypatch.setattr(run, "_hermes_home", tmp_path / "home")
    monkeypatch.setenv("HERMES_HOME", str(tmp_path / "home"))
    monkeypatch.setenv("HERMES_SCRATCH_ROOT", str(scratch))
    monkeypatch.setenv("HERMES_LOG_TARGET", target)
    monkeypatch.setattr(stop_trace, "arm", lambda *args: None)
    monkeypatch.setattr(turn_carry, "released", lambda: False)
    monkeypatch.setattr(status, "consume_takeover_marker_for_self", lambda: False)
    monkeypatch.setattr(status, "consume_planned_stop_marker_for_self", lambda: False)
    monkeypatch.setattr(shutdown_forensics, "snapshot_shutdown_context", lambda _: {"signal": "SIGTERM"})
    monkeypatch.setattr(shutdown_forensics, "format_context_for_log", lambda _: "sanitized-summary")
    dumps = []
    dumped = asyncio.Event()
    loop = asyncio.get_running_loop()

    def capture(path, *args, **kwargs):
        dumps.append(path)
        loop.call_soon_threadsafe(dumped.set)

    monkeypatch.setattr(shutdown_forensics, "spawn_async_diagnostic", capture)
    stopped = asyncio.Event()

    async def stop():
        stopped.set()

    handler = run_bootstrap._start_gateway_make_shutdown_signal_handler(SimpleNamespace(stop=stop), [False])
    handler(signal.SIGTERM)
    await asyncio.wait_for(stopped.wait(), timeout=1)
    assert "sanitized-summary" in caplog.text
    if target == "file":
        await asyncio.wait_for(dumped.wait(), timeout=1)
    assert dumps == ([scratch / "logs" / "gateway-shutdown-diag.log"] if target == "file" else [])
