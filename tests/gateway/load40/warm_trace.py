"""Optional pre-measurement timeout diagnostics; only the namespace sees these files."""

from collections import Counter
import json
from pathlib import Path
import threading
import time

PATH = Path("/work/warm-trace")


def install(start, warm):
    from agent import phase_cpu as pc
    from gateway import rpc_latency as rpc
    from gateway.phase_cpu_report import _split_details

    emit = PATH.open("w", buffering=1)
    submit = rpc.ChargingExecutor.submit
    end = start + warm

    def watched(executor, fn, /, *args, **kwargs):
        if rpc.capture_worker_phase() != "gateway.rpc.session.list.worker":
            return submit(executor, fn, *args, **kwargs)
        queued = time.monotonic()

        def job(*a, **kw):
            began = time.monotonic()
            tid = threading.get_native_id()
            cpu = time.thread_time()
            print(json.dumps(["job", queued, began, tid, cpu]), file=emit)
            try:
                return fn(*a, **kw)
            finally:
                print(
                    json.dumps(
                        [
                            "done",
                            queued,
                            time.monotonic(),
                            tid,
                            time.thread_time() - cpu,
                        ]
                    ),
                    file=emit,
                )

        return submit(executor, job, *args, **kwargs)

    def record():
        try:
            for second in range(warm):
                time.sleep(max(0, start + second - time.monotonic()))
                if time.monotonic() >= end:
                    break
                cut = pc.publication()
                states = tuple(pc._LIVE)
                scopes = Counter(
                    span.name for s in states if (span := s.current) is not None
                )
                rows = {k: v["cpu_ns"] for k, v in _split_details(cut)[0].items()}
                print(
                    json.dumps(
                        ["edge", cut.sampled_at, cut.process_cpu_ns, rows, scopes]
                    ),
                    file=emit,
                )
        finally:
            rpc.ChargingExecutor.submit = submit

    rpc.ChargingExecutor.submit = watched
    threading.Thread(target=record, daemon=True, name="fixture-warm").start()


def dump(before, after):
    rows = [json.loads(x) for x in PATH.read_text().splitlines()]
    edges = [x for x in rows if x[0] == "edge"]
    if len(edges) < 2:
        return rows
    first, last = (min(edges, key=lambda x: abs(x[1] - s[0])) for s in (before, after))
    seconds = last[1] - first[1]
    if seconds <= 0:
        return rows
    busy = sum(
        after[1][c][0] - before[1][c][0] - after[1][c][1] + before[1][c][1]
        for c in before[1]
    )
    return dict(
        client_edges=[before, after],
        other_busy_fraction=busy / len(before[1]) / (after[0] - before[0]),
        phase_edges=[first[1], last[1]],
        pid_mcpu=(last[2] - first[2]) / 1e6 / seconds,
        mcpu={
            k: (v - first[3].get(k, 0)) / 1e6 / seconds
            for k, v in last[3].items()
            if v != first[3].get(k, 0)
        },
        scopes=[[x[1], x[4]] for x in edges if first[1] <= x[1] <= last[1]],
        jobs=[x for x in rows if x[0] != "edge" and x[2] >= before[0] - 0.5],
    )
