import argparse
import json
import os
import sqlite3
import tempfile
import threading
import time
from collections import defaultdict
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import patch

CHAT = "chat-0"
HOME = "/home/fixture"
SESSIONS = 15896
PARENTS = 2024
SIBLINGS = 5278
LANES = 8
BROAD = 40000
SPARSE = 12


def lane(i):
    return SimpleNamespace(
        session_id=f"child-{i}",
        _subagent_id=f"sa-{i:06}",
        _inherited_conversation_id=CHAT,
        _current_turn_id=f"turn-{i}",
    )


def seed_sessions(home):
    from gateway.config import GatewayConfig
    from gateway.session import SessionStore

    store = SessionStore(home / "sessions", GatewayConfig())
    store.close_all_db_handles()
    db = sqlite3.connect(home / "state.db")
    with db:
        db.executemany(
            "INSERT INTO sessions(id,source,started_at) VALUES (?,'cli',1)",
            ((f"chat-{i}",) for i in range(PARENTS)),
        )
        db.executemany(
            "INSERT INTO sessions(id,source,parent_session_id,model_config,started_at,ended_at) VALUES (?,'subagent',?,?,2,?)",
            (
                (
                    lane(i).session_id,
                    CHAT if i < SIBLINGS else f"chat-{1 + i % (PARENTS - 1)}",
                    json.dumps({"_subagent_id": lane(i)._subagent_id}),
                    None if i < LANES + 2 else 3,
                )
                for i in range(SESSIONS - PARENTS)
            ),
        )
        assert db.execute("SELECT count(*) FROM sessions").fetchone() == (SESSIONS,)
        assert db.execute(
            "SELECT count(*) FROM sessions WHERE parent_session_id=?", (CHAT,)
        ).fetchone() == (SIBLINGS,)
    db.close()


def history(chat, owner, i, active=False):
    root = f"{HOME}/Projects/{chat}/{owner}/build/release/linux-x86_64"
    relative = (
        f"integration/results/worker-{i % 32}/suite-{i:08}-test-results-full.json"
    )
    path = f"{root}/{relative}"
    assignment = "GOCACHE=/cc" if i % 10 == 0 else "PYTHONUTF8=1"
    command = (
        f"cd {root} && env {assignment} "
        f"python -m pytest -q -x --tb=short -k 'test_{i} and not slow' "
        f"--json-report --json-report-file={relative}"
    )
    if i % 2:
        command += ' > run.log 2>&1 & pid=$!; wait "$pid"'
    assert len(command) <= 300
    row = dict(
        path=path,
        by=owner,
        source="trace",
        uid=1000,
        sudo=False,
        tool="terminal",
        command=command,
        time=1798416000 + i,
        checked=1799416000 + i,
        dir=False,
        size=4096,
        exists=active or i % 3 != 0,
        exact=True,
    )
    if row["exists"]:
        row["decision"] = dict(
            action="keep",
            reason=f"The requested integration report for suite {i} records pass and fail counts, platform details and individual timings for comparison with the previous release. The full JSON is the input for the release dashboard and the downloadable test summary.",
            by=chat,
            handed_over=active,
            session=chat,
            time=1799416000 + i,
        )
    else:
        row.update(deleted_by=owner, size=0)
    return row


def seed_ledgers(cp, smoke):
    cp.store_dir().mkdir(parents=True, exist_ok=True)
    ids = [lane(i)._subagent_id for i in range(SIBLINGS)]
    inactive = ids[LANES + 2 :]
    foreign = 3 if smoke else 640
    broad = 256 if smoke else BROAD
    live = LANES * SPARSE + broad
    counts = [len(inactive) * (1 if smoke else 10) + live] + [256] * foreign
    sizes = []
    for j, count in enumerate(counts):
        chat = f"chat-{j}"
        data = dict(chat=chat, home=HOME, log=f"lft1-seed-{j}", tree={}, names={})
        if not j:
            data.update(tree=dict.fromkeys(ids, CHAT), finished=inactive)
            data["names"] = {name: f"Run integration suite {name}" for name in ids}
        path = cp._file(chat)
        with path.open("x") as out:
            out.write(json.dumps(data)[:-1] + ',"entries":[')
            for i in range(count):
                active = not j and i < live
                owner = chat if j else inactive[i % len(inactive)]
                if active:
                    owner = ids[min(i // SPARSE, LANES)]
                if i:
                    out.write(",")
                out.write(json.dumps(history(chat, owner, i, active)))
            out.write("]}")
        sizes.append(path.stat().st_size)
    assert len(cp.chats()) == len(counts)
    assert smoke or sum(sizes) >= 200_000_000, sum(sizes)
    return dict(
        sessions=SESSIONS,
        siblings=SIBLINGS,
        chats=len(counts),
        shared_rows=counts[0],
        shared_bytes=sizes[0],
        total_rows=sum(counts),
        total_bytes=sum(sizes),
        sparse_traces=SPARSE,
        broad_traces=broad,
    )


class Device:
    def __init__(self):
        self.removed = []
        self.probes = []
        self.cache = "a"
        self.errors = []

    def run(self, script):
        if "COREPACK_ENABLE_NETWORK" in script:
            return f"CACHE\tHOME\t{HOME}\nCACHE\tGOCACHE\t{HOME}/go-{self.cache}\n", 0
        if "CACHEDIR.TAG" in script:
            return "", 0
        if 'printf %s "$HOME"' in script:
            return HOME, 0
        if "for p in " in script and "echo DONE" in script:
            paths = script.partition("for p in ")[2].partition("; do ")[0].split()
            self.probes.append(paths)
            removed = set(self.removed)
            return "".join(
                f"f\t42\t{p}\n"
                for p in paths
                if not p.endswith("/expired") and p not in removed
            ) + "DONE", 0
        if "\nset -- " in script and "rmdir --" in script:
            args = script.partition("\nset -- ")[2].partition("\n")[0].split()
            if args[1::2] == ["f"] * len(args[::2]):
                self.removed.extend(args[::2])
                return "".join(f"GONE\t{p}\n" for p in args[::2]), 0
        self.errors.append(script[:1000])
        return "", 1


def backend(device):
    from tools.environments.base import BaseEnvironment
    from tools.environments.base_output import _ThreadedProcessHandle
    from tools.file_operations import ShellFileOperations

    class Environment(BaseEnvironment):
        def _run_bash(self, cmd_string, **kwargs):
            return _ThreadedProcessHandle(lambda: device.run(cmd_string))

        def cleanup(self):
            pass

    return ShellFileOperations(Environment(cwd=HOME, timeout=60))


class Timings:
    def __init__(self):
        self.samples = defaultdict(list)

    def call(self, name, fn, *args):
        start = time.process_time_ns()
        result = fn(*args)
        self.samples[name].append((time.process_time_ns() - start) / 1e6)
        return result

    def report(self):
        return {
            name: dict(
                count=len(rows), cpu_ms=sum(rows), ms_per_visit=sum(rows) / len(rows)
            )
            for name, rows in self.samples.items()
        }


def gate(agent):
    from agent.turn_stop_gates import STOP_GATE_BUDGET_S, _leftovers_gate

    text = _leftovers_gate(time.monotonic() + STOP_GATE_BUDGET_S, agent)
    assert agent._leftovers_job is None
    return text


def replay(cp, registry, device, times, i, width):
    from agent.subagent_lifecycle import bind_subagent_parent

    agent = lane(i)
    prior = [
        history(CHAT, agent._subagent_id, j)["path"]
        for j in range(i * SPARSE, i * SPARSE + width)
    ]
    base = f"{HOME}/Projects/round-{i}"
    root = f"{base}/objects"
    output = f"{base}/report"
    expired = f"{base}/expired"
    targets = [f"{root}/obj-{j:02}" for j in range(8)]
    paths = [output, expired, *targets]
    sibling = f"{base}/sibling"
    held = targets[-1]
    foreign = SimpleNamespace(session_id="chat-1", _inherited_conversation_id="chat-1")

    def create(name, who, items):
        rows = times.call(
            name, cp.record, who, [{"path": p, "size": 42} for p in items], "write_file"
        )
        assert [r["path"] for r in rows] == items

    def tool(name, action, **kw):
        with bind_subagent_parent(agent):
            return json.loads(
                times.call(
                    name, registry.dispatch, "leftovers", dict(action=action, **kw)
                )
            )

    times.call("running", cp.mark_running, agent)
    create("record", agent, paths)
    for name in ("list", "list_changed_env"):
        if name == "list_changed_env":
            create("sibling_edit", lane(LANES + 1), [sibling])
        device.cache = f"{i}-{name}"
        listed = tool(name, "list")
        assert listed["ok"] and listed["chat"] == CHAT, listed
        assert not device.errors, device.errors
        assert listed["count"] == width + len(paths) - 1, listed["count"]
        assert [e["path"] for e in listed["entries"]] == [*prior, output, *targets][
            :200
        ]
        assert device.probes[-1] == prior + (
            paths if name == "list" else [output, *targets]
        )
    prompt = times.call("gate_prompt", gate, agent)
    assert (
        prompt
        and prompt.startswith(cp.NOTICE_TITLE)
        and all(p in prompt for p in [output, *targets])
    )
    assert expired not in prompt and sibling not in prompt
    create("foreign_edit", foreign, [held])
    start = len(device.removed)
    deleted = tool("delete", "delete", paths=[root])
    assert device.probes[-1] == [*prior, output, *targets]
    assert deleted["deleted"] == targets[:-1], deleted
    assert device.removed[start:] == targets[:-1]
    assert deleted["refused"] == dict.fromkeys(
        [root, held], "it overlaps a tracked path outside your lane"
    )
    assert not deleted["unknown"] and not deleted["ok"]
    kept = tool(
        "keep", "keep", paths=[output], reason="The requested integration report."
    )
    assert kept == {"ok": True, "decided": [output], "unknown": []}, kept
    assert times.call("gate_clear", gate, agent) is None
    times.call("finished", cp.mark_finished, agent)
    assert not device.errors, device.errors


def summary(times):
    report = times.report()
    tools = ("list", "list_changed_env", "delete", "keep")
    gates = ("gate_prompt", "gate_clear")
    calls = sum(report[k]["count"] for k in (*tools, *gates, "record"))
    if isinstance(times, Timings):
        tool_ms = sum(report[k]["cpu_ms"] for k in tools)
        gate_ms = sum(report[k]["cpu_ms"] for k in gates)
        return dict(
            warm=report,
            scripted_model_calls=calls,
            tool_ms_per_call=tool_ms / calls,
            gate_ms_per_call=gate_ms / calls,
            tool_and_gate_ms_per_call=(tool_ms + gate_ms) / calls,
        )
    return dict(counts=report, scripted_model_calls=calls)


def run(home, smoke, counts):
    from leftovers_counts import Counts
    from tools import created_paths as cp
    from tools import file_tools
    from tools.created_paths.tool import registry

    assert cp.store_dir() == home / "created_paths"
    seed_sessions(home)
    shape = seed_ledgers(cp, smoke)
    setup = Timings()
    ledger = setup.call("ledger", cp._ledger, CHAT)
    assert len(ledger.data["entries"]) == shape["shared_rows"]
    del ledger
    other = history("chat-1", "chat-1", 1)["path"]
    assert setup.call("foreign", cp._other_chat_paths, CHAT, {other}) == {other}
    device = Device()
    with patch.object(file_tools, "_get_file_ops", return_value=backend(device)):
        assert gate(lane(0)) is None
        for worker in threading.enumerate():
            if worker.name == "leftovers-refresh":
                worker.join(10)
                assert not worker.is_alive()
        replay(cp, registry, device, setup, 0, SPARSE)
        sparse = Counts(cp, CHAT) if counts else Timings()
        broad = Counts(cp, CHAT) if counts else Timings()
        n = 2 if smoke else LANES
        for i in range(1, n):
            replay(cp, registry, device, sparse, i, SPARSE)
        replay(cp, registry, device, broad, LANES, shape["broad_traces"])
    finished = cp._snapshot(CHAT)["finished"]
    assert all(lane(i)._subagent_id in finished for i in [*range(n), LANES])
    return dict(
        shape=shape, setup=setup.report(), sparse=summary(sparse), broad=summary(broad)
    )


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--smoke", action="store_true")
    parser.add_argument("--counts", action="store_true")
    args = parser.parse_args()
    with tempfile.TemporaryDirectory(dir=os.environ["TMPDIR"]) as directory:
        os.environ.update(HOME=directory, HERMES_HOME=directory)
        print(json.dumps(run(Path(directory), args.smoke, args.counts), indent=2))
