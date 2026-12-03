"""The gateway's GIL switch interval (``sys.setswitchinterval``).

A thread that gives up the GIL for C work (each row ``sqlite3`` steps, each socket read) waits up to one switch
interval to get it back while another thread runs Python. The gateway runs turns, compression and hub reads on many
threads at once, so a worker reading a few hundred rows paid that wait once per row: the stored picker's SQL took
about 900 ms of wall time for 80 ms of CPU with two busy threads, at Python's default 5 ms. At 1 ms each wait is a
fifth as long, for a little more switching among threads that are busy anyway.
"""
from __future__ import annotations

import sys

GATEWAY_SWITCH_INTERVAL_S = 0.001


def apply() -> None:
    """Shorten the interpreter's switch interval to ``GATEWAY_SWITCH_INTERVAL_S``; a shorter one stays. A background
    MCP discovery running now (which lowers it while it runs) restores this one when it ends, not its own."""
    from hermes_cli.mcp_startup import set_baseline_switch_interval
    if sys.getswitchinterval() < GATEWAY_SWITCH_INTERVAL_S and not _discovery_active():
        return
    set_baseline_switch_interval(GATEWAY_SWITCH_INTERVAL_S)


def _discovery_active() -> bool:
    from hermes_cli.mcp_startup import _DISCOVERY_SWITCH_INTERVAL_S
    return sys.getswitchinterval() == _DISCOVERY_SWITCH_INTERVAL_S
