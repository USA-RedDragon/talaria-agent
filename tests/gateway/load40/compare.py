import json
from pathlib import Path
import statistics
import sys


def compare(runs):
    if len(runs) != 3:
        raise ValueError("expected three full reports")
    for key in ("revision", "plugin", "python", "cpu", "affinity", "tools", "models"):
        if not all(run[key] == runs[0][key] for run in runs):
            raise ValueError(f"unmatched {key}")
    if any(
        run.get("finished_children", 0) != runs[0].get("finished_children", 0)
        for run in runs
    ):
        raise ValueError("unmatched finished children")
    for key in (
        "checkpoint",
        "plugins",
        "live_providers",
        "coalesce",
        "child_history",
        "tool_mix",
        "output_factor",
        "dispatches",
    ):
        if any(run.get(key) != runs[0].get(key) for run in runs):
            raise ValueError(f"unmatched {key}")
    if any(run.get("history") != runs[0].get("history") for run in runs):
        raise ValueError("unmatched history")
    if any(run.get("picker") != runs[0].get("picker") for run in runs):
        raise ValueError("unmatched picker cadence")
    for run in runs:
        mixed = run.get("tool_mix", False)
        if mixed and (
            not run.get("child_history")
            or run.get("dispatches")
            != dict(
                terminal=246,
                execute_code=372,
                read_file=172,
                skill_view=48,
                delegate_task=34,
                search_files=54,
                todo_list=74,
                leftovers=44,
                write_file=20,
                process_manage=60,
            )
        ):
            raise ValueError("invalid dispatch mix")
        if not (
            run["warmup"] == 120
            and abs(run["seconds"] - 600) < 1
            and len(run["minutes"]) == 10
            and run["model_count"] == run["tool_count"] == 800
            and run["verified_tool_rows_including_warmup"] == (1350 if mixed else 960)
            and all(
                m["lanes"] == 40 and m["models"] == m["tools"] == 80 and m["writes"] > 0
                for m in run["minutes"]
            )
        ):
            raise ValueError("invalid work or duration")
    means = [r["mcpu"] for r in runs]
    mean = statistics.mean(means)
    cv = statistics.stdev(means) / mean * 100
    return dict(
        revision=runs[0]["revision"],
        mcpu=means,
        mean=mean,
        cv_percent=cv,
        range_percent=(max(means) - min(means)) / mean * 100,
        passes=cv < 5 and all(r["passes"] for r in runs),
    )


if __name__ == "__main__":
    result = compare([json.loads(Path(p).read_text()) for p in sys.argv[1:]])
    print(json.dumps(result))
    sys.exit(0 if result["passes"] else 1)
