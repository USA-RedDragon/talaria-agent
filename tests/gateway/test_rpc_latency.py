"""Per-method RPC latency: a periodic summary line (count, p50, p95, max) and a line for each slow request, so an
operator can read how long session.list and friends take on a busy gateway from gateway.log alone."""
import inspect
import logging

from gateway import rpc_latency


def _fresh(monkeypatch, now):
    clock = [now]
    monkeypatch.setattr(rpc_latency.time, "monotonic", lambda: clock[0])
    rpc_latency.reset()
    return clock


def test_summary_reports_percentiles_per_method(monkeypatch, caplog):
    clock = _fresh(monkeypatch, 1000.0)
    with caplog.at_level(logging.INFO, logger="gateway.rpc_latency"):
        for ms in range(1, 101):
            rpc_latency.record("session.list", ms / 1000)
        rpc_latency.record("prompt.submit", 0.002)
        clock[0] += rpc_latency.SUMMARY_EVERY_S + 1
        rpc_latency.record("session.list", 0.001)  # the record after the window closes flushes it
    lines = [r.getMessage() for r in caplog.records if r.getMessage().startswith("rpc latency")]
    assert len(lines) == 1, lines
    assert "session.list n=100 p50=50ms p95=95ms max=100ms" in lines[0]
    assert "prompt.submit n=1" in lines[0]


def test_slow_request_logs_its_method(monkeypatch, caplog):
    _fresh(monkeypatch, 1000.0)
    with caplog.at_level(logging.INFO, logger="gateway.rpc_latency"):
        rpc_latency.record("session.list", 0.1)
        rpc_latency.record("session.list", rpc_latency.SLOW_S + 0.5)
    slow = [r.getMessage() for r in caplog.records if r.getMessage().startswith("slow rpc")]
    assert slow == [f"slow rpc method=session.list ms={int((rpc_latency.SLOW_S + 0.5) * 1000)}"]


def test_ws_dispatch_records_every_request():
    from tui_gateway import ws
    source = inspect.getsource(ws)
    assert "rpc_latency.observe(" in source


def test_observe_counts_the_request_in_flight(monkeypatch):
    _fresh(monkeypatch, 1000.0)
    from gateway import stall_watchdog
    with rpc_latency.observe("session.list"):
        assert stall_watchdog.inflight_counts().get("session.list") == 1
    assert "session.list" not in stall_watchdog.inflight_counts()


def test_slow_line_names_the_request_shape_never_a_value(monkeypatch, caplog):
    _fresh(monkeypatch, 1000.0)
    params = {"scope": "stored", "limit": 200, "picker": True, "workspace": "/secret/path", "session_ids": ["a", "b"]}
    with caplog.at_level(logging.INFO, logger="gateway.rpc_latency"):
        rpc_latency.record("session.list", rpc_latency.SLOW_S + 0.5, params)
    line = next(r.getMessage() for r in caplog.records if r.getMessage().startswith("slow rpc"))
    assert line.endswith("shape=picker,workspace,scope=stored,limit=200,ids=2"), line
    assert "/secret" not in line
