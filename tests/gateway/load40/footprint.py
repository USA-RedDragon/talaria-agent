"""Replay a three-device gateway's largest single chat on its bound device."""

import argparse
import json
import time
from types import SimpleNamespace
from unittest.mock import patch

from tools import created_paths as cp
from tools import disk_footprint as df


def fixture(smoke):
    lanes, dirs, visible, live, total, covered = (
        (40, 8, 160, 800, 1600, 900)
        if smoke
        else (4760, 2505, 7357, 171641, 374826, 388832)
    )
    tree = {f"sa-{i}": "chat" for i in range(lanes)}
    owners = list(tree)
    roots = [f"/home/fixture/.cache/work-{i}/tree" for i in range(dirs)]
    entries = []
    for i in range(total):
        if i < dirs:
            path = roots[i]
        elif i < visible:
            path = f"/home/fixture/Projects/outputs/report-{i}"
        else:
            path = f"{roots[i % dirs]}/build/x86_64/debug/deps/suite-{i:08}/out/object-{i}.o"
        entries.append(
            dict(
                path=path,
                by=owners[i % lanes],
                dir=i < dirs,
                exists=i < live,
                time=i,
                size=4096,
            )
        )
    for i in range(covered):
        row = entries[i % dirs]
        row.setdefault("covered", []).append(
            dict(path=f"{row['path']}/obj/{i}", by=row["by"])
        )
    return (
        dict(chat="chat", tree=tree, entries=cp.cold.compress(entries, cp._may_ask)),
        visible,
        live,
    )


def replay(smoke):
    data, visible, live = fixture(smoke)
    agent = SimpleNamespace(session_id="chat")
    summary = None
    baseline = None
    df.reset()
    for i, kind in enumerate(("cold", "reload", "append", "finish", "fail", "retry")):
        if kind == "reload":
            data, _, _ = fixture(smoke)
        if kind == "append":
            entries = cp.cold.copy_entries(data["entries"])
            entries.append(dict(path="/home/fixture/.cache/work-0/tree/new", by="sa-1"))
            data = {**data, "entries": entries}
        if kind == "finish":
            data = {**data, "finished": ["sa-1"]}
        if kind == "fail":
            entries = cp.cold.copy_entries(data["entries"])
            for n in range(300):
                entries.append(dict(path=f"/home/fixture/retry-{n}", by="sa-2"))
            data = {**data, "entries": entries}
        probes = batches = backend = 0

        def run(script):
            nonlocal probes, batches, backend
            t = time.thread_time_ns()
            paths = script.split("set -- ")[1].split(";")[0].split()
            probes += len(paths)
            batches += 1
            output = ["FOOTPRINT"]
            for p in paths:
                if not p.endswith("/tree"):
                    output.append(f"K\t81a4\t1:2:3:4:8:512\t{p}")
                if "du -sk" in script:
                    output.extend((f"S\t4\t{p}", f"F\t100000\t200000\t/\t{p}"))
            result = "\n".join([*output, "DONE"])
            backend += time.thread_time_ns() - t
            return (1, "") if kind == "fail" and batches == 2 else (0, result)

        now = 10 + 70 * i
        with (
            patch.object(cp, "_snapshot", lambda key: data),
            patch.object(cp, "_home", lambda run: "/home/fixture"),
            patch.object(df, "settings", df.Settings),
        ):
            start = time.thread_time_ns()
            success = df.refresh(agent, run, now)
            cpu = time.thread_time_ns() - start - backend
        assert success == (kind != "fail")
        cache = df._CACHE["chat"]
        start = time.thread_time_ns()
        summary = df._update_lanes(data, cache, now, summary)
        lane_cpu = time.thread_time_ns() - start
        if kind == "fail":
            assert cache is baseline
        else:
            assert summary.total("chat") == 4096 * (
                visible + (300 if kind == "retry" else 0)
            )
        baseline = cache
        print(
            json.dumps(
                dict(
                    case=kind,
                    live=live,
                    visible=visible,
                    paths=probes,
                    batches=batches,
                    cpu_ms=cpu / 1e6,
                    lanes_ms=lane_cpu / 1e6,
                )
            ),
            flush=True,
        )


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--smoke", action="store_true")
    replay(parser.parse_args().smoke)
