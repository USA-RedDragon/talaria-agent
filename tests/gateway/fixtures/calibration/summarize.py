"""Summarize a sequence of sandbox metrics; show a residual, never force reconciliation."""

import json
from collections import Counter
from pathlib import Path
import sys


def group(name):
    if name.startswith("ThreadPoolExecutor"):
        return "turn"
    if name == "Thread-# (<lambda>)":
        return "stream"
    if name.startswith("asyncio"):
        return "asyncio"
    if name.startswith("AnyIO"):
        return "anyio"
    if name == "MainThread":
        return "main"
    if name.startswith(
        (
            "calibration-claude-",
            "Thread-# (serve_forever)",
            "Thread-# (process_request_thread)",
            "claude-",
        )
    ):
        return "cli"
    if name.startswith(
        (
            "device-",
            "calibration-device",
            "tool-",
            "deadline-",
            "hermes-hook-",
            "Thread-# (_runner)",
            "disk-footprint",
            "created-paths-",
            "leftovers-",
        )
    ):
        return "device/tools"
    if name in ("Thread-# (_monitor)", "hermes-change-watcher"):
        return "watch"
    return "other"


def row(m):
    w = m["workers"]
    total = m["pid"] + m["children"]
    fields = dict(
        wall=m["wall"], per=total / w, total=total, pid=m["pid"], child=m["children"]
    )
    groups = Counter()
    for name, charge in m["threads"].items():
        groups[group(name)] += charge
    for g in [
        "turn",
        "stream",
        "device/tools",
        "main",
        "asyncio",
        "anyio",
        "cli",
        "watch",
        "other",
    ]:
        fields[g] = groups[g]
    fields["residual"] = m["unassigned"]
    return fields


def summarize(paths):
    old = {}
    for p in paths:
        m = json.loads((Path(p) / "metrics.json").read_text())
        w = m["workers"]
        result = row(m)
        if not old:
            print("run", *result, "delta/worker")
        previous = old.get(w, result)
        print(
            Path(p).name,
            *(f"{v:.2f}" for v in result.values()),
            f"{result['per'] - previous['per']:+.2f}",
        )
        old[w] = result
        if "spans" in m:
            print("name calls inclusive_mCPU exclusive_mCPU")
            for name, (count, inclusive, exclusive) in sorted(
                m["spans"].items(), key=lambda pair: -pair[1][1]
            ):
                print(name, count, f"{inclusive:.3f}", f"{exclusive:.3f}")


if __name__ == "__main__":
    summarize(sys.argv[1:])
