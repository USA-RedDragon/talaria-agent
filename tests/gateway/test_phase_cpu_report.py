import asyncio
import json
import logging
import sys
import threading

import pytest

from agent.phase_cpu import Publication, phase
from gateway.runtime_ownership import ProfileOwnership


@pytest.mark.skipif(sys.platform != "linux", reason="native kernel thread clocks")
def test_window_splits_open_phase_cpu_at_the_process_clock_edge(tmp_path, reporting_owner):
    import time

    from gateway import phase_cpu_report as report

    logs = tmp_path / "logs"
    path = logs / "phase-cpu.json"
    previous = report.write_window(logs, {}, 300)
    with phase("gateway.executor.background"):
        until = time.thread_time_ns() + 40_000_000
        while time.thread_time_ns() < until:
            pass
        with phase("test.nested.edge"):
            until = time.thread_time_ns() + 10_000_000
            while time.thread_time_ns() < until:
                pass
            previous = report.write_window(logs, previous, 300)
            first = json.loads(path.read_text())
            start = time.process_time_ns()
    report.write_window(logs, previous, 300)
    second = json.loads(path.read_text())
    assert second["window"]["gateway.executor.background"]["cpu_ns"] <= time.process_time_ns() - start
    for name, duration in (("gateway.executor.background", 40_000_000), ("test.nested.edge", 10_000_000)):
        assert first["window"][name]["cpu_ns"] == pytest.approx(duration, abs=3_000_000)
        assert first["window"][name]["count"] == 0
        assert second["window"][name]["count"] == 1
    for record in (first, second):
        assert sum(row["cpu_ns"] for row in record["window"].values()) <= record["process_cpu_ns"]["window"]
    assert second["process_cpu_ns"]["lifetime"] - first["process_cpu_ns"]["lifetime"] == second["process_cpu_ns"]["window"]


@pytest.mark.asyncio
async def test_suspended_phase_posts_cpu_before_completion(tmp_path, reporting_owner):
    import time

    from agent.phase_cpu import async_phase
    from gateway import phase_cpu_report as report

    started, release = asyncio.Event(), asyncio.Event()

    async def handler():
        until = time.thread_time_ns() + 12_000_000
        while time.thread_time_ns() < until:
            pass
        started.set()
        await release.wait()

    logs = tmp_path / "logs"
    task = asyncio.create_task(async_phase("test.async.edge", handler()))
    try:
        await asyncio.wait_for(started.wait(), 5)
        first = report.write_window(logs, {}, 300)
    finally:
        release.set()
        await task
    second = report.write_window(logs, first, 300)
    assert first["test.async.edge"]["cpu_ns"] >= 12_000_000
    assert first["test.async.edge"]["count"] == 0
    assert second["test.async.edge"]["count"] == 1
    assert second["test.async.edge"]["cpu_ns"] - first["test.async.edge"]["cpu_ns"] < 3_000_000


def test_non_atomic_clock_skew_is_carried_without_losing_detail(tmp_path, reporting_owner, monkeypatch):
    from gateway import phase_cpu_report as report

    def edge(cpu):
        rows = Publication()
        rows.process_cpu_ns = cpu
        rows.sampled_at = rows.wall_time = cpu
        for key in ("model.request_assembly", "model.request_assembly.prepare", "tool.dispatch.patch"):
            rows[key] = {"cpu_ns": 100, "wall_ns": 200, "count": 1}
        return rows

    cuts = iter((edge(190), edge(220)))
    monkeypatch.setattr(report, "publication", lambda: next(cuts))
    logs = tmp_path / "logs"
    first = report.write_window(logs, {}, 300)
    for budget in (190, 30):
        if budget == 30:
            report.write_window(logs, first, 300)
        data = json.loads((logs / "phase-cpu.json").read_text())
        assert sum(row["cpu_ns"] for row in data["window"].values()) <= budget
        assert data["process_cpu_ns"]["window"] == budget
        for parent, section, child in (("model.request_assembly", "request_details", "model.request_assembly.prepare"),
                                       ("tool.dispatch", "dispatch", "tool.dispatch.patch")):
            assert data["lifetime"][parent] == data[section]["lifetime"][child]
    assert data["lifetime"] == {k: {"cpu_ns": 100, "wall_ns": 200, "count": 1}
                                for k in ("model.request_assembly", "tool.dispatch")}


@pytest.mark.skipif(sys.platform != "linux", reason="native kernel thread clocks")
def test_worker_publish_while_split_is_waiting_to_retire(tmp_path, reporting_owner):
    import time

    from agent import phase_cpu
    from gateway import phase_cpu_report as report

    closing, release = threading.Event(), threading.Event()
    label = "model.request_assembly"
    logs = tmp_path / "logs"
    previous = report.write_window(logs, {}, 300)

    def work():
        with phase(label):
            with phase_cpu.detail("edge"):
                until = time.thread_time_ns() + 20_000_000
                while time.thread_time_ns() < until:
                    pass
            closing.set()
            assert release.wait(5)

    thread = threading.Thread(target=work, name="compaction-digest_11")
    thread.start()
    try:
        assert closing.wait(5)
        current = report.write_window(logs, previous, 300)
        first = json.loads((logs / "phase-cpu.json").read_text())
    finally:
        release.set()
        thread.join(5)
    report.write_window(logs, current, 300)
    final = json.loads((logs / "phase-cpu.json").read_text())
    assert first["request_details"]["window"][label + ".edge"]["cpu_ns"] >= 20_000_000
    assert first["window"][label]["count"] == 0
    assert final["window"][label]["count"] == 1
    assert final["window"][label]["cpu_ns"] < 2_000_000


def test_clock_skew_does_not_over_defer_after_a_missing_thread_clock():
    from gateway import phase_cpu_report as report

    delta = {"active": {"cpu_ns": 100}, "unreadable": {"cpu_ns": -40}}
    current = {"active": {"cpu_ns": 100}, "unreadable": {"cpu_ns": 0}}
    report._carry_skew(current, delta, delta, {}, 30)
    assert current["active"]["cpu_ns"] == 70
    assert current["unreadable"]["cpu_ns"] == 0


@pytest.mark.skipif(sys.platform != "linux", reason="native kernel thread clocks")
def test_publication_retains_open_credit_when_clock_temporarily_disappears(monkeypatch):
    from agent import phase_cpu
    from gateway import phase_cpu_report as report

    name = "test.clock.gap"
    with phase(name):
        first = phase_cpu.publication()
        with monkeypatch.context() as patch:
            patch.setattr(phase_cpu, "native_cpu_ns", lambda tid: None)
            missing = phase_cpu.publication()
        final = phase_cpu.publication()
    assert missing[name] == first[name]
    assert report._window_delta(final, missing)[name]["cpu_ns"] == final[name]["cpu_ns"] - first[name]["cpu_ns"]


def test_process_cut_brackets_the_non_atomic_native_clock_reads(monkeypatch):
    import time

    from agent import phase_cpu

    clock = phase_cpu.native_cpu_ns
    target = threading.get_native_id()
    used = []

    def cut(tid):
        now = clock(tid)
        if tid == target:
            start = time.thread_time_ns()
            while time.thread_time_ns() - start < 2_000_000:
                pass
            used.append(time.thread_time_ns() - start)
        return now

    monkeypatch.setattr(phase_cpu, "native_cpu_ns", cut)
    with phase("test.clock.bounds"):
        sample = phase_cpu.publication()
    assert sample.cut_cpu_ns >= used[0]


@pytest.fixture
def reporting_owner(tmp_path, monkeypatch):
    from gateway import phase_cpu_report

    owner = ProfileOwnership()
    owner.reserve([tmp_path])
    monkeypatch.setattr(phase_cpu_report, "process_ownership", owner)
    try:
        yield owner
    finally:
        owner.close()


@pytest.mark.asyncio
async def test_transcript_phase_distinguishes_reads_from_worker_jobs(tmp_path, monkeypatch, reporting_owner):
    from agent.phase_cpu import snapshot
    from gateway import phase_cpu_report as report, rpc_latency
    from gateway.session_poll_cache import TranscriptCache
    from tests.fixtures.legacy_seed import append_message
    from tests.gateway.test_poll_reads import rpc
    from tests.gateway.test_session_list_deep_limit import _native

    rpc_latency.install_executor(asyncio.get_running_loop())
    store, client = await _native(tmp_path, monkeypatch, 1)
    try:
        await rpc(client, 'session.resume')
        monkeypatch.setattr(TranscriptCache, 'PAGES', 1)
        for n in range(3):
            append_message(store.persistence, 'chat0000', 'assistant', 'private 🌐' * 32000, reasoning=str(n))
        worker = 'gateway.rpc.session.transcript.worker'
        dispatch = client.dispatch

        async def observed(request):
            with rpc_latency.observe('session.transcript', worker_phase=worker):
                return await dispatch(request)

        monkeypatch.setattr(client, 'dispatch', observed)
        previous = snapshot()

        async def latest(**kw):
            return await rpc(client, 'session.transcript', order='latest', limit=1, **kw)

        one = await latest()
        assert await latest() == one
        await latest(cursor=one['next_cursor'])
        assert await latest() == one
        append_message(store.persistence, 'chat0000', 'assistant', 'new')
        changed = await latest()
        await rpc(client, 'session.transcript', subagent_id='private-child')
        poll = await rpc(client, 'session.transcript', limit=1)
        await rpc(client, 'session.transcript', limit=1, cursor=poll['next_cursor'])
        report.write_window(tmp_path / 'logs', previous, 300)
        report_data = json.loads((tmp_path / 'logs' / 'phase-cpu.json').read_text())
        assert report_data['window'][worker]['count'] > 8
        details = report_data['transcript']['window']
        assert 'chat0000' not in str(details) and 'private' not in str(details)
        assert details['latest']['reads'] == 4
        assert details['latest']['hit'] == 1
        assert details['latest']['miss_cold'] == details['latest']['miss_evicted'] == 1
        assert details['latest']['miss_revision'] == 1
        assert details['latest']['rows_encoded'] == 3
        assert details['latest']['bytes_out'] == sum(len(page.text.encode()) for page in (one, one, one, changed))
        for stage in ('sql', 'decode', 'redaction', 'encode', 'compression'):
            assert details['latest'][stage + '_cpu_ns'] > 0
        assert details['older']['miss_window_shifted'] == 1
        assert details['forward']['reads'] == details['subagent']['reads'] == 1
        assert report_data['transcript']['lifetime']['latest']['reads'] >= 4
        assert not any(key.startswith(worker + '.') for key in report_data['window'])
    finally:
        await client.close()
        store.close_all_db_handles()


def test_dispatch_breakdown_tracks_only_fixed_names(monkeypatch, tmp_path, reporting_owner):
    from unittest.mock import MagicMock

    from agent import tool_executor as te
    from agent.phase_cpu import phase, snapshot
    from gateway import phase_cpu_report as report
    from tests.agent.test_tool_activity_heartbeat import _make_agent

    agent = _make_agent(monkeypatch)
    agent._tool_guardrails = MagicMock(before_call=lambda *_: MagicMock(allows_execution=True))

    def execute(args):
        with phase("test.dispatch.inner"):
            return json.dumps(args)

    previous = snapshot()
    for name in ("read_file", "session_search", "leftovers", "mcp_private_tool", "unknown-secret"):
        result = te._run_agent_tool_execution_middleware(
            agent, function_name=name, function_args={}, effective_task_id="task",
            tool_call_id="tc1", execute=execute,
        )
        assert result.result == "{}"
    report.write_window(tmp_path / "logs", previous, 300)
    published = json.loads((tmp_path / "logs" / "phase-cpu.json").read_text())
    assert published["window"]["test.dispatch.inner"]["count"] == 5
    assert published["window"]["tool.dispatch"]["count"] == 5
    assert {k: v["count"] for k, v in published["dispatch"]["window"].items()} == {
        "tool.dispatch.read_file": 1, "tool.dispatch.session_search": 1,
        "tool.dispatch.leftovers": 1, "tool.dispatch.other": 2,
    }
    for period in ("window", "lifetime"):
        assert not any(k.startswith("tool.dispatch.") for k in published[period])
        for field, value in published[period]["tool.dispatch"].items():
            assert sum(row[field] for row in published["dispatch"][period].values()) == value


def test_report_replaces_snapshot_with_lifetime_totals_and_window_deltas(tmp_path, monkeypatch, caplog, reporting_owner):
    from gateway import phase_cpu_report

    first = {
        "gateway.rpc.session.transcript": {"cpu_ns": 100_000_000, "wall_ns": 1_000_000_000, "count": 4},
        "gateway.background.change_watcher": {"cpu_ns": 10_000_000, "wall_ns": 20_000_000, "count": 1},
    }
    second = {
        **first,
        "gateway.background.change_watcher": {"cpu_ns": 30_000_000, "wall_ns": 60_000_000, "count": 3},
    }
    reports = [Publication(first), Publication(second)]
    reports[1].process_cpu_ns = reports[0].process_cpu_ns + 30_000_000
    reports[1].sampled_at = reports[0].sampled_at + 300
    monkeypatch.setattr(phase_cpu_report, "publication", lambda: reports.pop(0))
    logs = tmp_path / "logs"
    path = logs / "phase-cpu.json"
    with caplog.at_level(logging.INFO, logger="gateway.phase_cpu_report"):
        previous = phase_cpu_report.write_window(logs, {}, 300)
        initial = json.loads(path.read_text())
        phase_cpu_report.write_window(logs, previous, 300)
        updated = json.loads(path.read_text())

    assert initial["window_s"] == 300
    assert initial["lifetime"] == initial["window"] == first
    assert updated["lifetime"] == second
    assert updated["window"] == {
        "gateway.background.change_watcher": {"cpu_ns": 20_000_000, "wall_ns": 40_000_000, "count": 2},
    }
    assert sorted(logs.iterdir()) == [path]
    lines = [record.getMessage() for record in caplog.records if record.name == "gateway.phase_cpu_report"]
    assert len(lines) == 2
    assert lines[0].index("gateway.rpc.session.transcript") < lines[0].index("gateway.background.change_watcher")
    assert "gateway.rpc.session.transcript" not in lines[1]


def test_info_summary_preserves_timing_through_log_redaction(tmp_path, monkeypatch, caplog, reporting_owner):
    from agent.redact import RedactingFormatter
    from gateway import phase_cpu_report

    rows = {"turn.post.token_accounting": {"cpu_ns": 100_000_000, "wall_ns": 200_000_000, "count": 3}}
    monkeypatch.setattr(phase_cpu_report, "publication", lambda: Publication(rows))
    with caplog.at_level(logging.INFO, logger="gateway.phase_cpu_report"):
        phase_cpu_report.write_window(tmp_path / "logs", {}, 300)
    line = next(record for record in caplog.records if record.name == "gateway.phase_cpu_report")
    rendered = RedactingFormatter("%(message)s").format(line)
    assert "turn.post.token_accounting (100.000ms/3)" in rendered


@pytest.mark.asyncio
async def test_periodic_report_publishes_completed_phases_without_any_rpc(tmp_path, monkeypatch, reporting_owner):
    from gateway import phase_cpu_report

    loop = asyncio.get_running_loop()
    written = asyncio.Event()
    writers = []
    replace = reporting_owner.replace_if_owned
    logs = tmp_path / "logs"

    def publish(home, staged, target):
        replaced = replace(home, staged, target)
        writers.append(threading.get_ident())
        loop.call_soon_threadsafe(written.set)
        return replaced

    monkeypatch.setattr(reporting_owner, "replace_if_owned", publish)
    with phase("test.phase_cpu_report.completed"):
        pass
    task = asyncio.create_task(phase_cpu_report.report_periodically(logs, interval_s=0.01))
    try:
        await asyncio.wait_for(written.wait(), 10)
        report = json.loads((logs / "phase-cpu.json").read_text())
        assert writers and all(writer != threading.get_ident() for writer in writers)
        assert report["lifetime"]["test.phase_cpu_report.completed"]["count"] == 1
        assert "test.phase_cpu_report.completed" not in report["window"]
        assert report["process_cpu_ns"]["window"] < report["process_cpu_ns"]["lifetime"]
    finally:
        task.cancel()
        with pytest.raises(asyncio.CancelledError):
            await task


def test_old_report_cannot_replace_successors_file_after_the_profile_lock_moves(tmp_path, monkeypatch, reporting_owner):
    from concurrent.futures import ThreadPoolExecutor

    from gateway import phase_cpu_report

    staged = threading.Event()
    resume = threading.Event()
    original_iterencode = json.JSONEncoder.iterencode
    logs = tmp_path / "logs"
    path = logs / "phase-cpu.json"

    def hold_after_serializing(encoder, data, *args, **kwargs):
        yield from original_iterencode(encoder, data, *args, **kwargs)
        if isinstance(data, dict) and "generated_at" in data:
            staged.set()
            assert resume.wait(10)

    successor = ProfileOwnership()
    with ThreadPoolExecutor(max_workers=1) as executor:
        monkeypatch.setattr(json.JSONEncoder, "iterencode", hold_after_serializing)
        old_write = executor.submit(phase_cpu_report.write_window, logs, {}, 300)
        try:
            assert staged.wait(10)
            reporting_owner.release(tmp_path)
            successor.reserve([tmp_path])
            path.write_text('{"written_by_successor": true}')
            resume.set()
            old_write.result(timeout=10)
            assert json.loads(path.read_text()) == {"written_by_successor": True}
            assert sorted(logs.iterdir()) == [path]
        finally:
            resume.set()
            successor.close()


def test_turn_breakdown_closes_with_the_turn(tmp_path, reporting_owner, monkeypatch):
    from agent.phase_cpu import snapshot
    from gateway import phase_cpu_report as report
    from tests.agent.test_turn_boundary_handoff import _agent, _db, _response, _run

    monkeypatch.setattr("agent.title_generator.maybe_auto_title", lambda *args, **kwargs: None)
    db = _db(tmp_path)
    agent = _agent(db, "s1")
    previous = snapshot()
    observed = []

    def reply(**kwargs):
        observed.append(report._window_delta(snapshot(), previous))
        return _response("done")

    agent.client.chat.completions.create.side_effect = reply
    try:
        assert _run(agent, "synthetic-private-turn")["final_response"] == "done"
    finally:
        agent.close()
        db.close()
    assert len(observed) == 1
    assert not any(name.startswith("turn.other") for name in observed[0])
    report.write_window(tmp_path / "logs", previous, 300)
    published = json.loads((tmp_path / "logs" / "phase-cpu.json").read_text())
    assert published["window"]["turn.other"]["count"] == 1
    assert "synthetic-private-turn" not in repr(published)
    for period in ("window", "lifetime"):
        parts = published["turn_other"][period]
        assert parts.keys() >= {
            "turn.other.setup", "turn.other.context", "turn.other.prepare",
            "turn.other.context.history", "turn.other.context.prompt", "turn.other.context.session",
            "turn.other.context.hooks", "turn.other.context.compaction", "turn.other.context.notes",
            "turn.other.begin.footprint", "turn.other.begin.checkpoint", "turn.other.begin.switch",
            "turn.other.begin.fallback",
            "turn.other.api", "turn.other.normalize", "turn.other.text", "turn.other.finish",
        }
        assert not any(k.startswith("turn.other.") for k in published[period])
        for field in ("cpu_ns", "wall_ns"):
            assert sum(row[field] for row in parts.values()) == published[period]["turn.other"][field]


def test_gateway_reports_gc_as_overlapping_generation_costs(tmp_path, reporting_owner, monkeypatch):
    import gc
    from types import SimpleNamespace

    from agent.phase_cpu import snapshot
    from gateway import phase_cpu_report as report, rpc_latency, stall_watchdog
    from gateway.run_startup_liveness import start_cpu_observability

    monkeypatch.setattr(stall_watchdog, "_setting", lambda *_: False)
    monkeypatch.setattr(rpc_latency, "install_executor", lambda *a, **kw: None)
    runner = SimpleNamespace(_spawn_supervised=lambda *_: None)
    original = gc.callbacks.copy()
    enabled = gc.isenabled()
    try:
        gc.disable()
        start_cpu_observability(runner, None)
        start_cpu_observability(runner, None)
        before = snapshot()
        with phase("test.gc.interrupted"):
            for generation in range(3):
                gc.collect(generation)
        current = report.write_window(tmp_path / "logs", before, 300)
        published = json.loads((tmp_path / "logs" / "phase-cpu.json").read_text())
        costs = published["gc"]["window"]
        assert set(costs) == {"gc.gen0", "gc.gen1", "gc.gen2"}
        for name, row in costs.items():
            assert row["count"] == 1
            assert row["cpu_ns"] > 0 and row["wall_ns"] > 0
            assert published["gc"]["lifetime"][name] == current[name]
            assert name not in published["window"] and name not in published["lifetime"]
        assert sum(row["cpu_ns"] for row in costs.values()) <= published["window"]["test.gc.interrupted"]["cpu_ns"]
        report.write_window(tmp_path / "logs", current, 300)
        assert not json.loads((tmp_path / "logs" / "phase-cpu.json").read_text())["gc"]["window"]
    finally:
        gc.callbacks[:] = original
        if enabled:
            gc.enable()


@pytest.mark.parametrize("threshold", [(2000, 10, 10), (0, 10, 10), (700, 10, 10), (2000, 15, 10), (2000, 10, 11)])
def test_gateway_only_tunes_default_gc_threshold(monkeypatch, threshold):
    import gc
    from types import SimpleNamespace

    from gateway import rpc_latency, stall_watchdog
    from gateway.run_startup_liveness import start_cpu_observability

    monkeypatch.setattr(stall_watchdog, "_setting", lambda *_: False)
    monkeypatch.setattr(rpc_latency, "install_executor", lambda *a, **kw: None)
    runner = SimpleNamespace(_spawn_supervised=lambda *_: None)
    original = gc.callbacks.copy()
    defaults = gc.get_threshold()
    try:
        gc.set_threshold(*threshold)
        for _ in range(2):
            start_cpu_observability(runner, None)
            expected = (4000, 10, 64) if threshold == (2000, 10, 10) else threshold
            assert gc.get_threshold() == expected
    finally:
        gc.callbacks[:] = original
        gc.set_threshold(*defaults)


def test_request_details_publish_atomically_with_exclusive_parent(tmp_path, reporting_owner):
    from agent import phase_cpu
    from gateway import phase_cpu_report as report

    previous = phase_cpu.snapshot()
    for parent in ("model.request_assembly", "provider.send.openai_codex", "provider.receive.openai_codex"):
        before = phase_cpu.snapshot()
        with pytest.raises(RuntimeError), phase(parent):
            with phase_cpu.detail("usage" if "receive" in parent else "serialization"):
                phase_cpu.cache_event("history.hit")
                with phase("test.request.nested"):
                    pass
            assert parent not in report._window_delta(phase_cpu.snapshot(), before)
            raise RuntimeError
    report.write_window(tmp_path / "logs", previous, 300)
    published = json.loads((tmp_path / "logs" / "phase-cpu.json").read_text())
    assert published["request_cache"]["window"]["history.hit"] == 3
    for period in ("window", "lifetime"):
        for parent in ("model.request_assembly", "provider.send.openai_codex", "provider.receive.openai_codex"):
            parts = published["request_details"][period]
            rows = [row for label, row in parts.items() if label.startswith(parent + ".")]
            assert len(rows) >= 2
            assert not parts.keys() & published[period].keys()
            for field in ("cpu_ns", "wall_ns"):
                assert sum(row[field] for row in rows) == published[period][parent][field]
