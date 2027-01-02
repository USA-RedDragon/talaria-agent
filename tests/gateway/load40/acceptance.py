"""Combined replay. All paths are private to run.sh's namespace."""

import asyncio
import json
import os
from pathlib import Path
import sqlite3
import sys
import threading
import time
import traceback
from types import SimpleNamespace

BASE = Path("/work")
EDGE = BASE / "edge"
READY = BASE / "ready-ledgers"
FAILED = BASE / "failed-ledgers"


def seed():
    from tools import created_paths as cp
    from listing_put import seed as seed_listing
    from footprint import fixture

    sizes = seed_listing(cp, 330000, 4920, 161)
    data, visible, live = fixture(False)
    data.update(home="/home/fixture", log="seed-probes", names={})

    def proven(row):
        record = dict(row, source="file_tool")
        if "covered" in row:
            record["covered"] = [
                dict(child, source="file_tool", size=4096) for child in row["covered"]
            ]
        return record

    data["entries"] = [proven(row) for row in data["entries"]]
    cp._file("chat").write_text(json.dumps(data))
    print("seeded", sizes, visible, live, file=sys.stderr)


def wait_until(at):
    time.sleep(max(0, at - time.monotonic()))


def background():
    from tools import created_paths as cp, disk_footprint as df
    from agent.phase_cpu import phase_function, publication
    from gateway.phase_cpu_report import _split_details
    from hermes_device_core import _load_sibling

    plugin = _load_sibling("hermes_device_leftovers", "leftovers.py")
    listing = phase_function("gateway.executor.background.list_items")(
        plugin.list_items
    )
    probe = phase_function("gateway.background.disk_footprint")(df.refresh)
    lanes = phase_function("gateway.background.disk_footprint_lanes")(df._update_lanes)
    owner = SimpleNamespace(session_id="chat-0")
    footprint = SimpleNamespace(session_id="chat")
    summary = None
    probes = 0

    def device(script):
        nonlocal probes
        if script == 'printf %s "$HOME"':
            return 0, "/home/fixture"
        paths = script.split("set -- ")[1].split(";")[0].split()
        probes += len(paths)
        output = ["FOOTPRINT"]
        for p in paths:
            if not p.endswith("/tree"):
                output.append(f"K\t81a4\t1:2:3:4:8:512\t{p}")
            if "du -sk" in script:
                output.extend((f"S\t4\t{p}", f"F\t100000\t200000\t/\t{p}"))
        return 0, "\n".join([*output, "DONE"])

    def measure():
        nonlocal summary
        assert probe(footprint, device)
        summary = lanes(cp._snapshot("chat"), df._CACHE["chat"], time.time(), summary)
        assert summary.total("chat") == 4096 * 7357, (
            summary.total("chat"),
            len(cp._snapshot("chat")["entries"]),
            probes,
        )

    for key in ("chat", "chat-0"):
        ledger = cp._ledger(key)
        ledger.ix = ledger.take_index()
        del ledger
    measure()
    assert len(listing(refresh=False)["items"]) == 2000
    assert len(cp.load_listing("chat-0")["entries"]) == 220000
    READY.touch()
    deadline = time.monotonic() + 540
    while not EDGE.exists():
        assert time.monotonic() < deadline
        time.sleep(0.1)
    start, warm, duration = json.loads(EDGE.read_text())
    import warm_trace

    warm_trace.install(start, warm)

    def cut(label):
        rows = publication()
        publish(
            label,
            dict(
                rows=_split_details(rows)[0],
                at=rows.sampled_at,
                cpu=rows.process_cpu_ns,
            ),
        )

    for t in range(warm + duration):
        if t == warm:
            wait_until(start + t)
            cut("lo")
        if t % 15 == 4:
            wait_until(start + t)
            path = f"/home/fixture/.cache/work-0/tree/append-{t}"
            assert len(cp.record(footprint, [dict(path=path)], "write_file")) == 1
            measure()
            emit("footprint", t, probes)
        if t % 120 == 41:
            wait_until(start + t)
            added = cp.record(
                owner, [dict(path=f"/home/fixture/new-{t}")], "write_file"
            )
            assert len(added) == 1
            assert len(listing(refresh=False)["items"]) == 2000
            assert cp.load_listing("chat-0")["entries"][-1]["path"] == added[0]["path"]
            emit("listing", t, len(cp.load_listing("chat-0")["entries"]))
    wait_until(start + warm + duration)
    cut("hi")


def publish(name, value):
    temp = BASE / (name + ".new")
    temp.write_text(json.dumps(value))
    temp.rename(BASE / name)


def emit(name, t, count):
    with (BASE / "events").open("a") as f:
        print(json.dumps([name, t, count, time.monotonic()]), file=f)


def launch():
    def run():
        try:
            deadline = time.monotonic() + 500
            while not (BASE / "initialize").exists():
                assert time.monotonic() < deadline
                time.sleep(0.25)
            background()
        except BaseException:
            FAILED.write_text(traceback.format_exc())
            raise

    threading.Thread(target=run, daemon=True, name="load40-probes").start()


async def wait(name, timeout):
    async with asyncio.timeout(timeout):
        while not (BASE / name).exists():
            assert not FAILED.exists(), FAILED.read_text()
            await asyncio.sleep(0.05)


class Census:
    def __init__(self, pid, sid, lanes):
        self.proc = Path(f"/proc/{pid}/task")
        self.rows = []
        self.sid = sid
        self.db = sqlite3.connect("file:/work/state/state.db?mode=ro", uri=True)
        self.workers = [(BASE / f"live-{i}").read_text().split() for i in range(lanes)]
        assert (
            len({x[0] for x in self.workers})
            == len({x[1] for x in self.workers})
            == lanes
        )
        actual = [x[2] for x in self.workers]
        print("worker routes", actual, file=sys.stderr)
        assert (
            actual.count("openrouter") == (8 if lanes == 20 else 16)
            and actual.count("claude-pool") == (2 if lanes == 20 else 3)
            and actual.count("openai-codex") == (10 if lanes == 20 else 21)
        )

    def sample(self):
        live = {
            r[0]
            for r in self.db.execute(
                "SELECT s.id FROM resumable_subagents r JOIN sessions s ON s.id=json_extract(r.record_json,'$.session_id') WHERE r.state='running' AND s.parent_session_id=? AND s.source='subagent' AND s.ended_at IS NULL",
                (self.sid,),
            )
        }
        count = sum(
            s in live and (self.proc / tid).exists() and (BASE / f"live-{i}").exists()
            for i, (tid, s, _) in enumerate(self.workers)
        )
        self.rows.append([time.monotonic(), count, *os.getloadavg()])
        assert not FAILED.exists(), FAILED.read_text()

    async def results(self, samples, warm, duration):
        self.db.close()
        await wait("hi", 10)
        events = [
            json.loads(line) for line in (BASE / "events").read_text().splitlines()
        ]
        cuts = [json.loads((BASE / n).read_text()) for n in ("lo", "hi")]
        assert all(
            abs(c["at"] - s[0]) < 1 for c, s in zip(cuts, [samples[0], samples[-1]])
        )
        assert (
            sum(e[0] == "footprint" and e[1] >= warm for e in events) == duration // 15
        )
        assert sum(e[0] == "listing" and e[1] >= warm for e in events) == len(
            range(warm + (-warm + 41) % 120, warm + duration, 120)
        )
        return dict(
            samples=samples,
            census=self.rows,
            workers=self.workers,
            events=events,
            cuts=cuts,
        )
