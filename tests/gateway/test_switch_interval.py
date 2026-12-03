"""The gateway's GIL switch interval: a worker that reads a few hundred rows releases the GIL once per row, and with
busy turn threads it waited up to a whole interval for each one back (the stored picker's SQL took 900 ms wall for
80 ms of CPU on Jacob's gateway). A short interval bounds each of those waits."""
import inspect
import sys

from gateway import switch_interval


def test_apply_shortens_the_interval(monkeypatch):
    before = sys.getswitchinterval()
    try:
        sys.setswitchinterval(0.005)
        switch_interval.apply()
        assert sys.getswitchinterval() == switch_interval.GATEWAY_SWITCH_INTERVAL_S
        assert switch_interval.GATEWAY_SWITCH_INTERVAL_S <= 0.001
    finally:
        sys.setswitchinterval(before)


def test_apply_never_lengthens_a_shorter_interval():
    before = sys.getswitchinterval()
    try:
        sys.setswitchinterval(0.0002)
        switch_interval.apply()
        assert sys.getswitchinterval() < switch_interval.GATEWAY_SWITCH_INTERVAL_S
    finally:
        sys.setswitchinterval(before)


def test_mcp_discovery_running_meanwhile_does_not_undo_it():
    """Background MCP discovery lowers the interval while it runs and restores the one it found on entry; a gateway
    that applied its own meanwhile keeps it once discovery ends."""
    from hermes_cli import mcp_startup
    before = sys.getswitchinterval()
    try:
        sys.setswitchinterval(0.005)
        with mcp_startup._discovery_gil_budget():
            switch_interval.apply()
        assert sys.getswitchinterval() == switch_interval.GATEWAY_SWITCH_INTERVAL_S
    finally:
        sys.setswitchinterval(before)
        mcp_startup._baseline_switch_interval = None


def test_gateway_startup_applies_it():
    from gateway import run_startup
    assert "switch_interval.apply()" in inspect.getsource(run_startup)
