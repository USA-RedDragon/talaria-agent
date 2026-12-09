"""A pre_tool_call callback that hangs on one tool must not fail every other tool closed, and
the block it does produce must name the callback and say why."""

import threading
import time

import pytest

from hermes_cli.plugins import PluginManager


@pytest.fixture
def short_timeout(monkeypatch):
    monkeypatch.setattr("hermes_cli.plugins._resolve_hook_callback_timeout", lambda: 0.1)


def _manager(guard):
    mgr = PluginManager()
    mgr._hook_timeout_suppression_seconds = 30.0
    mgr._hooks["pre_tool_call"] = [guard]
    return mgr


def _hang_on_browser_batch(hold):
    def pre_tool_call(tool_name="", **_kwargs):
        if tool_name == "browser_batch":
            hold.wait(timeout=10.0)

    return pre_tool_call


def _block_message(result):
    assert len(result) == 1 and result[0]["action"] == "block", result
    return result[0]["message"]


def test_hang_on_one_tool_does_not_block_other_tools(short_timeout):
    hold = threading.Event()
    mgr = _manager(_hang_on_browser_batch(hold))
    try:
        assert _block_message(mgr.invoke_hook("pre_tool_call", tool_name="browser_batch", tool_call_id="a"))
        for i, tool in enumerate(("terminal", "read_file", "browser_snapshot", "agent_send")):
            t0 = time.monotonic()
            assert mgr.invoke_hook("pre_tool_call", tool_name=tool, tool_call_id=f"b{i}") == []
            assert time.monotonic() - t0 < 1.0
    finally:
        hold.set()


def test_same_tool_stays_suppressed_during_back_off(short_timeout):
    hold = threading.Event()
    mgr = _manager(_hang_on_browser_batch(hold))
    try:
        mgr.invoke_hook("pre_tool_call", tool_name="browser_batch", tool_call_id="a")
        again = _block_message(mgr.invoke_hook("pre_tool_call", tool_name="browser_batch", tool_call_id="b"))
        assert "browser_batch" in again and "backing off" in again
    finally:
        hold.set()


def test_timeout_message_names_callback_tool_and_reason(short_timeout):
    hold = threading.Event()
    mgr = _manager(_hang_on_browser_batch(hold))
    try:
        msg = _block_message(mgr.invoke_hook("pre_tool_call", tool_name="browser_batch", tool_call_id="a"))
        assert "pre_tool_call" in msg
        assert "_hang_on_browser_batch" in msg  # the callback's qualname
        assert "browser_batch" in msg
        assert "timed out after 0.1s" in msg
    finally:
        hold.set()


def test_still_running_message_says_it_is_still_running(short_timeout, monkeypatch):
    hold = threading.Event()
    mgr = _manager(_hang_on_browser_batch(hold))
    mgr._hook_timeout_suppression_seconds = 0.0
    try:
        mgr.invoke_hook("pre_tool_call", tool_name="browser_batch", tool_call_id="a")
        # same call id again while its worker is alive
        msg = _block_message(mgr.invoke_hook("pre_tool_call", tool_name="browser_batch", tool_call_id="a"))
        assert "still running" in msg and "browser_batch" in msg
    finally:
        hold.set()
