"""Run with PYTHONPATH pointing to the agent under test and TMPDIR on scratch."""

import argparse
import gc
import hashlib
import json
import os
import statistics
import tempfile
import time
from pathlib import Path
from types import SimpleNamespace

from leftovers import CHAT, HOME, history


def seed(cp, slots, covered, small):
    cp.store_dir().mkdir(parents=True, exist_ok=True)
    sizes = []
    for j in range(small + 1):
        chat = f"chat-{j}"
        path = cp._file(chat)
        data = dict(chat=chat, home=HOME, log=f"seed-{j}", tree={}, names={})
        with path.open("x") as out:
            out.write(json.dumps(data)[:-1] + ',"entries":[')
            for i in range(1250 if j else slots):
                row = history(chat, chat, i)
                if not j and i % 3 == 1 and i // 3 < covered:
                    row["dir"] = True
                    row["covered"] = [
                        dict(history(chat, chat, i), path=f"report-{k}")
                        for k in range(90)
                    ]
                if i:
                    out.write(",")
                out.write(json.dumps(row))
            out.write("]}")
        sizes.append(path.stat().st_size)
    return dict(bases=len(sizes), largest=sizes[0], total=sum(sizes))


def timed(fn, *args):
    start = time.thread_time_ns()
    result = fn(*args)
    return (time.thread_time_ns() - start) / 1e6, result


def run(home, args):
    from tools import created_paths as cp

    assert cp.store_dir() == home / "created_paths"
    gc.set_threshold(4000, 10, 64)
    shape = seed(cp, args.slots, args.covered, args.small)
    keys = sorted(cp.chats())
    assert len(keys) == args.small + 1
    ledger = cp._ledger(CHAT)
    ledger.ix = ledger.take_index()
    shape.update(slots=len(ledger.data["entries"]), records=len(ledger.ix.index))
    del ledger

    def listing():
        return [cp.load_listing(key) for key in keys]

    first = listing()[0]["entries"]
    shape.update(visible=len(first))
    print(json.dumps(shape), flush=True)
    owner = SimpleNamespace(session_id=CHAT)
    samples = []
    for i in range(args.repeat):
        warm, _ = timed(listing)
        put, added = timed(
            cp.record, owner, [{"path": f"{HOME}/new-{i}"}], "write_file"
        )
        assert len(added) == 1
        dirty, results = timed(listing)
        rows = results[0]["entries"]
        assert len(rows) == len(first) + i + 1 and rows[-1]["path"] == added[0]["path"]
        samples.append(dict(warm=warm, put=put, dirty=dirty))
    digest = hashlib.sha256()
    for row in rows[: len(first)]:
        digest.update(json.dumps(row, default=dict).encode())
    print(
        json.dumps(
            dict(
                samples_ms=samples,
                digest=digest.hexdigest(),
                median_ms={
                    key: statistics.median(s[key] for s in samples)
                    for key in samples[0]
                },
            )
        )
    )


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--slots", type=int, default=330000)
    parser.add_argument("--covered", type=int, default=4920)
    parser.add_argument("--small", type=int, default=161)
    parser.add_argument("--repeat", type=int, default=8)
    with tempfile.TemporaryDirectory() as tmp:
        os.environ["HERMES_HOME"] = tmp
        run(Path(tmp), parser.parse_args())
