"""Per-method RPC latency: a periodic summary line (count, p50, p95, max) and a line for each slow request, so an
operator can read how long session.list and friends take on a busy gateway from gateway.log alone."""
import inspect
import logging
import sys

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


def test_summary_splits_session_list_by_shape(monkeypatch, caplog):
    """The hub's stored-picker call and the live feeds are different work: the summary reports each shape
    beside the method's total, so the stored picker's own p95 is readable."""
    clock = _fresh(monkeypatch, 1000.0)
    stored = {"scope": "stored", "limit": 200, "picker": True}
    live = {"scope": "live", "limit": 200, "picker": True}
    with caplog.at_level(logging.INFO, logger="gateway.rpc_latency"):
        for ms in range(1, 11):
            rpc_latency.record("session.list", ms / 1000, stored)
            rpc_latency.record("session.list", 0.001, live)
        clock[0] += rpc_latency.SUMMARY_EVERY_S + 1
        rpc_latency.record("prompt.submit", 0.001)
    line = next(r.getMessage() for r in caplog.records if r.getMessage().startswith("rpc latency"))
    assert "session.list n=20 " in line, line
    assert "session.list[picker,scope=stored,limit=200] n=10 p50=5ms p95=10ms max=10ms" in line, line
    assert "session.list[picker,scope=live,limit=200] n=10 " in line, line


def test_slow_line_carries_the_stages_the_handler_noted(monkeypatch, caplog):
    """Where a slow request's time went: a handler notes its stages (pool wait, CPU, ...) and the slow line names them."""
    clock = _fresh(monkeypatch, 1000.0)
    with caplog.at_level(logging.INFO, logger="gateway.rpc_latency"):
        with rpc_latency.observe("session.list", {"scope": "stored"}):
            rpc_latency.note_stage("pool", 0.0123)
            rpc_latency.note_stage("cpu", 0.2)
            rpc_latency.note_stage("cpu", 0.05)  # a stage noted twice adds up
            clock[0] += rpc_latency.STAGES_S + 0.1
    line = next(r.getMessage() for r in caplog.records if r.getMessage().startswith("slow rpc"))
    assert line.endswith("stages=pool:12,cpu:250"), line


def test_stages_reach_a_worker_thread(monkeypatch):
    """``asyncio.to_thread`` copies the request's context: a stage noted in the worker counts for the request."""
    import asyncio
    _fresh(monkeypatch, 1000.0)
    seen = {}

    async def run():
        with rpc_latency.observe("session.list"):
            await asyncio.to_thread(rpc_latency.note_stage, "scan", 0.5)
            seen.update(rpc_latency.current_stages())
    asyncio.run(run())
    assert seen == {"scan": 0.5}


def test_note_stage_outside_a_request_is_a_no_op():
    rpc_latency.note_stage("cpu", 1.0)
    assert rpc_latency.current_stages() == {}


def test_a_noted_count_shows_as_a_number_not_a_time(monkeypatch, caplog):
    """A handler notes counts beside its stages (rows listed, requests in flight): the slow line prints them as is."""
    clock = _fresh(monkeypatch, 1000.0)
    with caplog.at_level(logging.INFO, logger="gateway.rpc_latency"):
        with rpc_latency.observe("session.list", {"scope": "stored"}):
            rpc_latency.note_stage("list", 0.012)
            rpc_latency.note_count("rows", 800)
            rpc_latency.note_count("rows", 28)  # a count noted twice adds up
            clock[0] += rpc_latency.STAGES_S + 0.1
    line = next(r.getMessage() for r in caplog.records if r.getMessage().startswith("slow rpc"))
    assert line.endswith("stages=list:12,rows:828"), line


def test_summary_window_gives_each_shapes_mean_stages(monkeypatch, caplog):
    """Slow lines show only the slow tail: each window also logs the mean of every stage per request shape, over
    all its requests, so the fast ones are measured too."""
    clock = _fresh(monkeypatch, 1000.0)
    stored = {"scope": "stored", "limit": 200, "picker": True}
    with caplog.at_level(logging.INFO, logger="gateway.rpc_latency"):
        for ms in (10, 30):
            rpc_latency.record("session.list", ms / 1000, stored, {"run": ms / 1000, "cpu": ms / 2000, "rows": 800})
        rpc_latency.record("session.list", 0.001, {"scope": "live"})
        clock[0] += rpc_latency.SUMMARY_EVERY_S + 1
        rpc_latency.record("prompt.submit", 0.001)
    lines = [r.getMessage() for r in caplog.records if r.getMessage().startswith("rpc stages")]
    assert lines == [f"rpc stages (last 301s, switch {sys.getswitchinterval() * 1000:g}ms): session.list[picker,scope=stored,limit=200] n=2 run:20,cpu:10,rows:800"], lines


def test_page_misses_are_exact_bounded_counts_per_shape(monkeypatch, caplog):
    clock = _fresh(monkeypatch, 1000.0)
    params = {'order': 'latest', 'cursor': 'private', 'limit': 500}
    with caplog.at_level(logging.INFO, logger='gateway.rpc_latency'):
        for reason in ['revision', 'revision', 'private', 'cursor']:
            with rpc_latency.observe('session.transcript', params):
                rpc_latency.note_page_hit(False, reason)
        with rpc_latency.observe('session.transcript', params):
            rpc_latency.note_page_hit(False, 'cursor')
            rpc_latency.note_page_hit(True)
        clock[0] += rpc_latency.SUMMARY_EVERY_S + 1
        rpc_latency.record('session.list', 0.001)
    line = next(r.getMessage() for r in caplog.records if r.getMessage().startswith('rpc stages'))
    assert 'n=5 page_hit_pct:20' in line
    assert 'miss_revision:2' in line and 'miss_cursor:1' in line and 'miss_other:1' in line
    assert 'private' not in line


def test_transcript_summary_separates_bounded_poll_shapes(monkeypatch, caplog):
    clock = _fresh(monkeypatch, 1000.0)
    with caplog.at_level(logging.INFO, logger="gateway.rpc_latency"):
        for params in [{'order': 'latest', 'limit': 500},
                       {'order': 'oldest', 'limit': 200, 'cursor': 'opaque', 'subagent_id': 'private-id', 'tool_details': 8192},
                       {'order': 'private-order', 'limit': 'private-limit', 'scope': 'private-scope'}]:
            rpc_latency.record('session.transcript', 0.01, params)
        clock[0] += rpc_latency.SUMMARY_EVERY_S + 1
        rpc_latency.record('prompt.submit', 0.001)
    line = next(r.getMessage() for r in caplog.records if r.getMessage().startswith('rpc latency'))
    assert 'session.transcript[latest,limit=500] n=1' in line
    assert 'session.transcript[oldest,child,cursor,details,limit=200] n=1' in line
    assert 'opaque' not in line and 'private' not in line
