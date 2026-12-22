"""Tests for the `log` tool_progress mode (salvage of #3459 / #3458).

`display.tool_progress: log` keeps the chat silent and appends tool-call
lines to ~/.hermes/logs/tool_calls.log via write_tool_log's rotating handler.
These tests exercise the mode's building blocks without spinning up a full
gateway run: the writer coroutine.
"""

import asyncio
import queue

import pytest


@pytest.mark.asyncio
async def test_write_tool_log_shares_one_logger_across_turns(tmp_path, monkeypatch):
    """Two turns with distinct queues register no new Logger (loggerDict is process-lifetime) and
    every line lands in tool_calls.log exactly once through the shared handler."""
    import logging

    import gateway.run as gateway_run
    from gateway.run_turn import GatewayTurnMixin

    monkeypatch.setattr(gateway_run, "_hermes_home", tmp_path)
    shared = logging.getLogger("hermes.tool_calls")
    for h in list(shared.handlers):
        shared.removeHandler(h)
        h.close()
    before = set(logging.Logger.manager.loggerDict)
    queues = []
    try:
        for i in range(2):
            q: queue.Queue = queue.Queue()
            queues.append(q)  # kept alive: distinct id()s, the shape the per-turn name leaked on
            q.put(f"2026-09-18 10:00:0{i}  terminal: \"echo {i}\"")
            task = asyncio.ensure_future(GatewayTurnMixin._run_agent_write_tool_log(None, q))
            await asyncio.sleep(0.05)
            task.cancel()
            await task  # the writer swallows the cancel after draining
        assert set(logging.Logger.manager.loggerDict) - before <= {"hermes.tool_calls"}
        lines = (tmp_path / "logs" / "tool_calls.log").read_text(encoding="utf-8").splitlines()
        assert [l.split()[-1] for l in lines] == ['0"', '1"']
    finally:
        for h in list(shared.handlers):
            shared.removeHandler(h)
            h.close()


@pytest.mark.asyncio
async def test_stdout_tool_progress_logs_name_without_argument_preview(tmp_path, monkeypatch, caplog):
    import logging

    import gateway.run as gateway_run
    from gateway.run_turn import GatewayTurnMixin

    monkeypatch.setattr(gateway_run, "_hermes_home", tmp_path)
    monkeypatch.setenv("HERMES_LOG_TARGET", "stdout-json")
    shared = logging.getLogger("hermes.tool_calls")
    saved_handlers = shared.handlers[:]
    saved_level, saved_propagate = shared.level, shared.propagate
    shared.handlers.clear()
    try:
        q: queue.Queue = queue.Queue()
        q.put('2026-09-18 10:00:00  terminal: "private fixture argument"')
        with caplog.at_level(logging.INFO):
            task = asyncio.create_task(GatewayTurnMixin._run_agent_write_tool_log(None, q))
            await asyncio.sleep(0)
            task.cancel()
            await task
        assert "terminal" in caplog.text
        assert "private fixture argument" not in caplog.text
        assert not (tmp_path / "logs" / "tool_calls.log").exists()
    finally:
        for h in shared.handlers:
            h.close()
        shared.handlers[:] = saved_handlers
        shared.setLevel(saved_level)
        shared.propagate = saved_propagate


@pytest.mark.asyncio
async def test_file_tool_progress_writes_scratch_off_loop(tmp_path, monkeypatch):
    import logging
    import threading
    from logging.handlers import RotatingFileHandler

    import gateway.run as gateway_run
    from gateway.run_turn import GatewayTurnMixin

    home, scratch = tmp_path / "home", tmp_path / "scratch"
    monkeypatch.setattr(gateway_run, "_hermes_home", home)
    monkeypatch.setenv("HERMES_HOME", str(home))
    monkeypatch.setenv("HERMES_SCRATCH_ROOT", str(scratch))
    shared = logging.getLogger("hermes.tool_calls")
    saved_handlers = shared.handlers[:]
    saved_level, saved_propagate = shared.level, shared.propagate
    shared.handlers.clear()
    wrote = asyncio.Event()
    loop = asyncio.get_running_loop()
    threads = []
    emit = RotatingFileHandler.emit

    def signal_emit(handler, record):
        emit(handler, record)
        if record.name == shared.name:
            threads.append(threading.get_ident())
            loop.call_soon_threadsafe(wrote.set)

    monkeypatch.setattr(RotatingFileHandler, "emit", signal_emit)
    q: queue.Queue = queue.Queue()
    q.put('2026-09-18 10:00:00  terminal: "file-mode fixture"')
    task = asyncio.create_task(GatewayTurnMixin._run_agent_write_tool_log(None, q))
    try:
        await asyncio.wait_for(wrote.wait(), 2)
        assert threads and threading.get_ident() not in threads
        assert '"file-mode fixture"' in (scratch / "logs" / "tool_calls.log").read_text()
        assert not (home / "logs").exists()
    finally:
        task.cancel()
        await task
        for h in shared.handlers:
            h.close()
        shared.handlers[:] = saved_handlers
        shared.setLevel(saved_level)
        shared.propagate = saved_propagate
