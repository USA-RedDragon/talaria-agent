"""Score a completed --acceptance report, never a partial window or drain."""

import json
from math import ceil
from pathlib import Path
import statistics
import sys


def score(report):
    assert not report.get("failed_validation")
    a = report["acceptance"]
    samples = a["samples"]
    census = a["census"]
    lanes = len(a["workers"])
    assert len(samples) == 601 and len(census) == 600 and report["warmup"] == 120
    lo = a["start"] + report["warmup"]
    assert all(lo + i <= row[0] < lo + i + 1 for i, row in enumerate(census))
    assert all(abs(lo + i - row[0]) < 1 for i, row in enumerate(samples))
    cpu_ms = (samples[-1][1] - samples[0][1]) * 1000
    elapsed = samples[-1][0] - samples[0][0]
    windows = [
        1000 * (v[1] - u[1]) / (v[0] - u[0])
        for u, v in zip(samples[::10], samples[10::10])
    ]
    counts = [x[1] for x in census]
    loads = [x[2] for x in census]
    share = sum(row["other"] for row in report["busy_seconds"].values()) / (
        len(report["affinity"]) * elapsed
    )
    mean = cpu_ms / elapsed
    p95 = sorted(windows)[ceil(0.95 * len(windows)) - 1]
    writes = [0] * 60
    for t, _, _, kind in a["accepted"]:
        if lo <= t < lo + 600 and kind in ("terminal", "execute_code", "write_file"):
            writes[int((t - lo) // 10)] += 1
    c0, c1 = a["cuts"]
    models = sum(c0["at"] <= s[0] < c1["at"] for s in a["sent"])
    assert models == report["model_count"] == 20 * lanes
    tools = sum(report["dispatches"].values())
    phases = {
        k: (v["cpu_ns"] - c0["rows"].get(k, {}).get("cpu_ns", 0)) / 1e6
        for k, v in c1["rows"].items()
    }
    gen2 = []
    scopes = {
        t: name for kind, t, name in map(str.split, a["trace"]) if kind == "gcscope"
    }
    for kind, t, end in map(str.split, a["trace"]):
        if kind == "gc" and lo <= float(t) < lo + 600:
            gen2.append(
                dict(
                    offset=float(t) - lo,
                    ms=(float(end) - float(t)) * 1000,
                    nearest_rss_mib=min(
                        samples, key=lambda row: abs(row[0] - float(t))
                    )[2],
                    scope_counts=scopes.get(t),
                )
            )
    return dict(
        passes=lanes == 40
        and min(counts) == 40
        and min(writes) > 0
        and mean <= 200
        and p95 <= 200
        and not any(report["log_errors"].values()),
        running_min=min(counts),
        running_median=statistics.median(counts),
        seconds_at_target_pct=100 * counts.count(lanes) / len(counts),
        lanes=lanes,
        mean=mean,
        p50=statistics.median(windows),
        p95=p95,
        maximum=max(windows),
        under_or_equal_pct=100 * sum(x <= 200 for x in windows) / len(windows),
        load=[min(loads), statistics.mean(loads), max(loads)],
        other_busy_pct=100 * share,
        ms_model=cpu_ms / models,
        ms_direct_tool=cpu_ms / tools,
        models=models,
        direct_tools=tools,
        rss_mib_min=report["rss_mib_min"],
        gen2=gen2,
        stalls_gt_1s=report["stalls_gt_1s"],
        writes_per_window=writes,
        mcpu_windows=windows,
        top10={
            k: dict(ms_model=phases[k] / models, mcpu=phases[k] / (c1["at"] - c0["at"]))
            for k in sorted(phases, key=phases.get, reverse=True)[:10]
        },
    )


if __name__ == "__main__":
    for arg in sys.argv[1:]:
        print(json.dumps(score(json.loads(Path(arg).read_text()))))
