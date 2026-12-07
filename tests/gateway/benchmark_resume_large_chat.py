"""Benchmark (not collected: run by path): a resume of a synthetic long chat, many in-place compactions.

    python -m pytest -q -s tests/gateway/benchmark_resume_large_chat.py

Prints the off-loop prepare's wall and CPU time (cold: the lineage cache cleared), its stages, and the whole
``session.resume``'s, for a chat of GENERATIONS x ROWS_PER_GENERATION archived rows of ~ROW_BYTES each.
"""
import json
import os
import time

import pytest

from persistence.conversation.messages import NewMessage
from tests.gateway.test_resume_display_history import SUMMARY, _local_session, _resume

pytestmark = pytest.mark.usefixtures("authority_cwd_in_tmp")

GENERATIONS = int(os.environ.get("BENCH_GENERATIONS", "60"))
ROWS_PER_GENERATION = int(os.environ.get("BENCH_ROWS", "400"))
ROW_BYTES = int(os.environ.get("BENCH_ROW_BYTES", "1400"))
LIVE_ROWS = int(os.environ.get("BENCH_LIVE", "600"))


def _rows(gen, count):
    out = []
    for n in range(count):
        kind = n % 3
        if kind == 0:
            out.append({"role": "user", "content": f"g{gen} q{n} " + "u" * ROW_BYTES})
        elif kind == 1:
            out.append({"role": "assistant", "content": f"g{gen} a{n} " + "a" * (ROW_BYTES // 2),
                        "tool_calls": [{"id": f"c{gen}_{n}", "type": "function",
                                        "function": {"name": "terminal", "arguments": json.dumps({"command": "x" * 200})}}]})
        else:
            out.append({"role": "tool", "tool_call_id": f"c{gen}_{n - 1}", "content": f"g{gen} t{n} " + "t" * ROW_BYTES})
    return out


def _seed(db, physical):
    for gen in range(GENERATIONS):
        db.messages.append_batch(physical, [NewMessage.from_live(m) for m in _rows(gen, ROWS_PER_GENERATION)])
        db.messages.compact(physical, [NewMessage.from_live(m) for m in [
            {"role": "user", "content": SUMMARY + f" gen {gen}"},
            {"role": "user", "content": f"carried q {gen}"}, {"role": "assistant", "content": f"carried a {gen}"}]],
            carried_tail_count=2)
    db.messages.append_batch(physical, [NewMessage.from_live(m) for m in _rows(GENERATIONS, LIVE_ROWS)])


@pytest.mark.asyncio
async def test_bench_resume_of_a_long_compacted_chat(tmp_path, monkeypatch):
    from gateway import rpc_latency
    from gateway import session_local_recovery as recovery
    authority, actor, ref, physical = await _local_session(tmp_path, monkeypatch)
    db = authority.persistence
    started = time.perf_counter()
    _seed(db, physical)
    print(f"\nseeded {GENERATIONS * ROWS_PER_GENERATION + LIVE_ROWS} rows in {time.perf_counter() - started:.1f}s")
    results = []
    for attempt in range(3):
        recovery._history_cache.clear()
        stages = {}
        with rpc_latency.observe("session.resume", {"session_id": ref.session_id}):
            wall, cpu = time.perf_counter(), time.process_time()
            reply = await _resume(authority, actor, ref, display_projection=True)
            wall, cpu = time.perf_counter() - wall, time.process_time() - cpu
            stages = rpc_latency.current_stages()
        shown = {k: (v if isinstance(v, int) else int(v * 1000)) for k, v in stages.items()
                 if k in ("live", "lineage", "fit", "run", "cpu", "project", "rows", "window")}
        results.append(wall)
        print(f"resume {attempt}: wall {wall * 1000:.0f} ms cpu {cpu * 1000:.0f} ms rows {len(reply['messages'])}"
              f" bytes {len(json.dumps(reply['messages']))} stages {shown}")
    print(f"BENCH best resume wall {min(results) * 1000:.0f} ms")
