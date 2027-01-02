import asyncio
import aiohttp
import acceptance
import device as wire
import tool_mix
from collections import Counter
from contextlib import AsyncExitStack
import json
import os
from pathlib import Path
import re
import shutil
import statistics
import sqlite3
import ssl
import subprocess
from streams import codex_writes, frames
import socket
import sys
import time

from aiohttp import web
from device import configure, device
from tests.gateway.fixtures.local_recovery_probe import daemon, websocket
from tests.gateway.fixtures.subagent_live_peer import Viewer

HOME = Path("/work/state")
WORK = Path("/work/files")
CLOCK = time.monotonic
URL = "http://model.fixture.test:9111/anthropic"


def log(*args):
    print(*args, file=sys.stderr, flush=True)


ACCEPT = "--acceptance" in sys.argv
INBOUND = "--inbound" in sys.argv
MIX = "--tool-mix" in sys.argv


def setup():
    if MIX:
        assert RESUME
        tool_mix.prepare(HOME)
    assert socket.if_nameindex() == [(1, "lo")]
    first, last = map(int, os.environ["LOAD40_CPUS"].split("-"))
    assert os.sched_getaffinity(0) == set(range(first, last + 1))
    if CHECKPOINT:
        for i in range(2):
            (WORK / f"dir-{i}").mkdir()
    assert "HERMES_HOME" not in os.environ
    for i in range(2, 40, 6):
        (WORK / f"row-{i}--1").write_text(f"report {i} -1")
    for i in range(3, 40, 6):
        (WORK / f"row-{i}--2").write_text(f"report {i} -2")
    route = HOME / "plugins/load40"
    route.mkdir(parents=True)
    shutil.copyfile("/fixture/routes.py", route / "__init__.py")
    (route / "plugin.yaml").write_text('name: load40\nversion: "1.0"\n')
    if RESUME:
        shutil.copyfile("/fixture/child_history.py", route / "child_history.py")
    plugins = {"enabled": ["load40"]}
    if LIVE:
        plugins["entries"] = {
            "claude-accounts": {"settings": {"accounts": [{"id": "fixture"}]}}
        }
    (HOME / "config.yaml").write_text(
        json.dumps(
            {
                "plugins": plugins,
                **(
                    {
                        "tools": {
                            "tool_search": {
                                "eager": [
                                    "process_manage",
                                    "skill_view",
                                    "delegate_task",
                                    "leftovers",
                                ]
                            }
                        }
                    }
                    if MIX
                    else {}
                ),
                "model": {
                    "provider": "custom",
                    "default": "claude-sonnet-4-5",
                    "base_url": URL,
                    "api_mode": "anthropic_messages",
                    "context_length": 200000,
                },
                "approvals": {"mode": "off"},
                "auxiliary": {"title_generation": {"enabled": False}},
                "terminal": {
                    "backend": "device" if INBOUND else "local",
                    "cwd": "/work/user" if INBOUND else str(WORK),
                },
                "delegation": {
                    "backend": "load40",
                    "max_concurrent_children": 40,
                    **({"max_spawn_depth": 2} if MIX else {}),
                    "max_iterations": 128,
                },
            }
        )
    )
    configure(HOME, INBOUND)
    return dict(
        os.environ,
        **({"HERMES_DASHBOARD_SESSION_TOKEN": "load40-key"} if INBOUND else {}),
        HERMES_HOME=str(HOME),
        PYTHONPATH="/fixture/observe:/app",
        LOAD40_OBSERVE="1",
        LOAD40_ACCEPTANCE="1" if ACCEPT else "",
        **({"OPENROUTER_API_KEY": "local"} if ACCEPT else {}),
        LOAD40_SHORT_PHASES="1" if PILOT and CHECKPOINT else "",
        OPENAI_API_KEY="local",
        ANTHROPIC_API_KEY="local",
        OPENAI_BASE_URL=URL,
        TERMINAL_ENV="device" if INBOUND else "local",
        TERMINAL_CWD="/work/user" if INBOUND else str(WORK),
    )


async def rpc(viewer, method, **params):
    if ACCEPT and method == "session.list" and start and CLOCK() < start + WARM:
        before = CLOCK(), busy_sample()
        try:
            result = await viewer.rpc(method, **params)
        except TimeoutError:
            import warm_trace

            log(
                "warm-timeout",
                json.dumps(warm_trace.dump(before, (CLOCK(), busy_sample()))),
            )
            raise
    else:
        result = await viewer.rpc(method, **params)
    if "code" in result:
        raise RuntimeError((method, result))
    return result


async def exercise(proc, desc):
    async with AsyncExitStack() as stack, asyncio.TaskGroup() as group:
        peers = []
        for name in wire.NAMES[: 3 if INBOUND else 1]:
            ready = asyncio.Event()
            peers.append(
                group.create_task(
                    device(
                        ready, desc["api_origin"].replace("http:", "ws:"), name, INBOUND
                    )
                )
            )
            await asyncio.wait_for(ready.wait(), 15)
        viewers = [
            Viewer(
                await stack.enter_async_context(
                    websocket(HOME, desc, max_size=32 << 20)
                )
            )
            for _ in range(2)
        ]
        sid = (
            await rpc(
                viewers[0],
                "session.create",
                request_id="load40",
                source="gui",
                toolsets=["terminal", "file", "todo", "code_execution", "delegation"]
                + (["skills"] if MIX else []),
            )
        )["session_id"]
        if ACCEPT:
            Path("/work/initialize").touch()
        if BIG:
            await asyncio.to_thread(
                subprocess.run,
                [sys.executable, "/fixture/big_parent.py", sid, *sys.argv[3:]],
                env=dict(os.environ, HERMES_HOME=str(HOME)),
                check=True,
                timeout=420,
            )
        if INBOUND and PICKER:
            with sqlite3.connect(HOME / "state.db") as db:
                ids = [
                    r[0]
                    for r in db.execute(
                        "SELECT id FROM sessions WHERE title LIKE 'Stored chat %' ORDER BY id LIMIT 1024"
                    )
                ]
            assert len(ids) == 1024
            # Concurrent first adoption can resize the authority session map
            # while another preflight checks source authorization.
            width = 1 if ACCEPT else 4
            for j in range(0, len(ids), width):
                await asyncio.gather(
                    *(
                        rpc(viewers[0], "session.info", session_id=k)
                        for k in ids[j : j + width]
                    )
                )
            log("adopted", len(ids))
        if INBOUND:
            assert MIX
            await wire.bind(desc["api_origin"], sid)
        for viewer in viewers:
            resume = await rpc(viewer, "session.resume", session_id=sid)
            assert resume["subscription_id"]
        if ACCEPT:
            await acceptance.wait("ready-ledgers", 180)
            log("prepared", shutil.disk_usage("/work"))
        log("ready", proc.pid, sid)
        await rpc(
            viewers[0],
            "prompt.submit",
            session_id=sid,
            input_id="fan",
            text="Launch the test wave.",
        )
        result = await workload(group, proc, viewers, sid, resume, desc["api_origin"])
        for peer in peers:
            peer.cancel()
        return result


def busy_counters():
    # Optional Linux/x86-64 per-CPU task clocks for this process and all
    # descendants. Open before creating the driver threads or gateway.
    import ctypes
    import struct

    assert os.uname().machine == "x86_64"
    libc = ctypes.CDLL(None, use_errno=True)
    # PERF_TYPE_SOFTWARE, VER0, TASK_CLOCK, inherit; pid=0, CLOEXEC.
    attr = struct.pack("IIQQQQQ", 1, 64, 1, 0, 0, 0, 2) + bytes(16)
    counters = {}
    for cpu in sorted(os.sched_getaffinity(0)):
        fd = libc.syscall(298, ctypes.c_char_p(attr), 0, cpu, -1, 8)
        if fd < 0:
            raise OSError(ctypes.get_errno(), "perf_event_open task clock")
        counters[f"cpu{cpu}"] = fd
    return counters


def busy_sample():
    hz = os.sysconf("SC_CLK_TCK")
    sample = {}
    for line in Path("/proc/stat").read_text().splitlines():
        cpu, *values = line.split()
        if cpu in counters:
            ticks = list(map(int, values))
            # user, nice, system, irq, softirq, steal. Exclude idle and iowait.
            total = (sum(ticks[:3]) + sum(ticks[5:8])) / hz
            own = int.from_bytes(os.read(counters[cpu], 8), "little") / 1e9
            sample[cpu] = (total, own)
    assert sample.keys() == counters.keys()
    return sample


async def serve_providers(server, env):
    # The Codex zstd policy requires the exact HTTPS origin. Trust a disposable
    # certificate inside this loopback-only namespace, never the host trust store.
    cert = "/work/fixture.crt"
    key = "/work/fixture.key"
    await asyncio.to_thread(
        subprocess.run,
        [
            "openssl",
            "req",
            "-x509",
            "-newkey",
            "ec",
            "-pkeyopt",
            "ec_paramgen_curve:P-256",
            "-noenc",
            "-days",
            "1",
            "-subj",
            "/CN=load40",
            "-addext",
            "subjectAltName=DNS:chatgpt.com,DNS:api.anthropic.com,DNS:openrouter.ai",
            "-keyout",
            key,
            "-out",
            cert,
        ],
        check=True,
        timeout=10,
    )
    context = ssl.SSLContext(ssl.PROTOCOL_TLS_SERVER)
    context.load_cert_chain(cert, key)
    await web.TCPSite(server, "127.0.0.1", 9443, ssl_context=context).start()
    # The pool keys warm native reuse by synthetic account identity and file stamp.
    slot = Path("/work/accounts/fixture")
    slot.mkdir(parents=True)
    (slot / ".claude.json").write_text(
        json.dumps(
            {"oauthAccount": {"organizationUuid": "fixture", "accountUuid": "fixture"}}
        )
    )
    (slot / ".credentials.json").write_text("{}")
    env.update(
        LOAD40_LIVE_PROVIDERS="1",
        LOAD40_CHILD_HISTORY="1" if RESUME else "",
        SSL_CERT_FILE=cert,
        CLAUDE_SUBSCRIPTION_DIRECTSDK_COMMAND="/fixture/claude",
        CLAUDE_ACCOUNTS_ROOT="/work/accounts",
    )


async def main():
    env = setup()
    await asyncio.to_thread(
        subprocess.run,
        [sys.executable, "/fixture/seed.py", *sys.argv[3:]],
        env=dict(os.environ, HERMES_HOME=str(HOME)),
        check=True,
        timeout=260 if ACCEPT else 120 if PICKER else 45,
    )
    app = web.Application(client_max_size=32 << 20)
    if ACCEPT:

        async def catalog(request):
            assert request.secure and request.host == "openrouter.ai"
            return web.json_response(
                {
                    "data": [
                        dict(
                            id="deepseek/deepseek-v3.2",
                            context_length=163840,
                            top_provider=dict(max_completion_tokens=65536),
                        )
                    ]
                }
            )

        app.router.add_get("/api/v1/models", catalog)
    app.router.add_post("/{path:.*}", model)
    server = web.AppRunner(
        app, handler_cancellation=True, shutdown_timeout=0.1, auto_decompress=not LIVE
    )
    await server.setup()
    await web.TCPSite(server, "127.0.0.1", 9111).start()
    if LIVE:
        await serve_providers(server, env)
    try:
        with daemon(Path("/app"), HOME, env, barrier=False) as (proc, desc):
            return await exercise(proc, desc)
    except BaseException:
        for path in (
            HOME / "restart.log",
            HOME / "logs/agent.log",
            HOME / "logs/gateway.log",
        ):
            if path.exists():
                log(path, path.read_text(errors="replace")[-12000:])
        raise
    finally:
        await server.cleanup()


LANES = 20 if "--control-20" in sys.argv else 40
assert LANES == 40 or ACCEPT

LIVE = "--live-providers" in sys.argv
assert not LIVE or "--plugins" in sys.argv
COALESCE = "--coalesce" in sys.argv
assert not COALESCE or LIVE
RESUME = "--child-history" in sys.argv
assert not RESUME or (LIVE and "--checkpoint" in sys.argv)
CHECKPOINT = "--checkpoint" in sys.argv
assert not ACCEPT or (INBOUND and MIX and RESUME and COALESCE and "--busy" in sys.argv)
BIG = "--big-parent" in sys.argv
FINISHED = "--finished" in sys.argv
assert not FINISHED or BIG
PICKER = "--picker" in sys.argv
assert not (PICKER and BIG) or FINISHED
RECENT = "--recent-ids" in sys.argv
assert not RECENT or PICKER
PILOT = "--smoke" in sys.argv
PERIOD = 10 if PILOT and INBOUND else 5 if PILOT else 30
WARM = 30 if PILOT and INBOUND else 15 if PILOT else 120
DURATION = 60 if PILOT and INBOUND else 30 if PILOT else 600
turns = Counter()
arrivals = []
shapes = []
sent = []
accepted = []
barrier = asyncio.Event()
start = None
errors = []


def call(lane, turn):
    if lane == -1:
        return (
            (None, {})
            if turn
            else (
                "delegate_task",
                {
                    "tasks": [
                        {
                            "goal": f"LOAD40_LANE_{i:02d} validate the workspace and publish results.",
                            **(
                                {
                                    "context": "Validate report rows before publishing. "
                                    * 48
                                }
                                if CHECKPOINT
                                else {}
                            ),
                        }
                        for i in range(LANES)
                    ]
                },
            )
        )
    if MIX:
        return tool_mix.calls(lane, turn)[0]
    seq = 0 if CHECKPOINT else (lane + turn) % 6
    prefix = f"cd {WORK}/dir-{turn % 2} && " if CHECKPOINT else ""
    path = str(WORK / f"row-{lane}-{turn}")
    return [
        (
            "terminal",
            {
                "command": prefix
                + f'printf "row {turn}\\n" >> {WORK}/stream-{lane}; printf "ok-{lane}-{turn}"'
            },
        ),
        (
            "write_file",
            {
                "path": path,
                "content": f"report {lane} {turn}\n"
                + "a sample report line with data\n" * 56,
            },
        ),
        ("read_file", {"path": str(WORK / f"row-{lane}-{turn - 1}")}),
        (
            "execute_code",
            {
                "code": f'from hermes_tools import read_file\nprint("check-{lane}-{turn}",read_file("{WORK}/row-{lane}-{turn - 2}")["total_lines"])'
            },
        ),
        (
            "todo_list",
            {
                "todos": [
                    {
                        "id": "check",
                        "content": f"Check report {turn}",
                        "status": "in_progress",
                    }
                ]
            },
        ),
        ("leftovers", {"action": "list"}),
    ][seq]


async def until(when):
    await asyncio.sleep(max(0, when - CLOCK()))


async def model(request):
    global start
    try:
        if request.path.endswith("/api/show"):
            return web.Response(status=404)
        raw = await request.read()
        wire = len(raw)
        if raw[:4] == bytes.fromhex("28b52ffd"):
            from compression import zstd

            raw = zstd.decompress(raw)
        elif LIVE and request.headers.get("Content-Encoding") == "gzip":
            import gzip

            raw = gzip.decompress(raw)
        data = json.loads(raw)
        kind = "codex" if request.path.endswith("/responses") else "claude"
        if request.path.endswith("/chat/completions"):
            kind = "openrouter"
        if not ("input" in data or "messages" in data):
            log(request.path, list(data))
            raise ValueError("unexpected request")
        messages = data.get("input", data.get("messages"))
        goal = re.search(
            r"LOAD40_LANE_(\d+)",
            str(messages[:5] if kind == "openrouter" else messages[:1]),
        )
        lane = int(goal[1]) if goal else -1
        turn = turns[lane]

        assert data.get("stream") and (
            request.path.endswith("/messages") or kind in ("codex", "openrouter")
        ), request.path
        assert lane >= 0 or turn <= 2, (
            lane,
            turn,
            request.path,
            len(raw),
            data.get("model"),
            len(messages),
            str(messages[:1])[:150],
        )
        if BIG and lane == -1 and not turn:
            log("parent messages", len(messages), len(raw))
            assert b"Checked sample 55062" in raw
        turns[lane] += 1
        if lane >= 0:
            if LIVE:
                assert request.secure and request.remote == "127.0.0.1", (
                    lane,
                    request.path,
                )
                if ACCEPT and lane % 5 in (1, 3):
                    assert (
                        request.host == "openrouter.ai"
                        and request.path == "/api/v1/chat/completions"
                        and kind == "openrouter"
                    ), (request.host, request.path, kind)
                elif lane % 10 == 5 and (not ACCEPT or lane < 30):
                    assert (
                        request.host == "api.anthropic.com"
                        and request.path == "/v1/messages"
                    )
                else:
                    assert (
                        request.host == "chatgpt.com"
                        and request.path == "/backend-api/codex/responses"
                    )
                    assert request.headers["Content-Encoding"] == "zstd" and wire < len(
                        raw
                    )
            else:
                assert kind == ("claude" if lane % 2 else "codex"), (lane, kind)
            if RESUME:
                assert (
                    420_000
                    <= len(raw)
                    <= (1_300_000 if INBOUND else 760_000 if MIX else 570_000)
                ), (
                    lane,
                    turn,
                    len(raw),
                )
                assert f"load40-summary-{lane:02d}".encode() in raw
                assert b"load40-prior-generation" not in raw
                assert f"load40-tail-{lane:02d}".encode() in raw
            arrivals.append((CLOCK(), lane, turn, len(raw)))
            if turn:
                last = messages[-4:]
                expected = (
                    f"toolu_claude_{lane}_{turn - 1}"
                    if kind == "claude"
                    else f"call_{kind}_{lane}_{turn - 1}"
                )
                assert expected in str(last), (
                    lane,
                    turn,
                    kind,
                    CLOCK(),
                    str(last)[-300:],
                    [s for s in sent if s[1] == lane][-3:],
                )
                if MIX:
                    for idx, (tool, _) in enumerate(tool_mix.calls(lane, turn - 1)):
                        key = f"{kind}_{lane}_{turn - 1}"
                        uid = (
                            ("toolu_" if kind == "claude" else "call_")
                            + ("extra_" if idx else "")
                            + key
                        )
                        assert uid in str(last), (lane, turn, uid)
                accepted.append((CLOCK(), lane, turn - 1, call(lane, turn - 1)[0]))
            if len(turns) == LANES + 1 and not barrier.is_set():
                if CHECKPOINT:
                    seed_checkpoints()
                start = CLOCK() + (5 if PILOT else 12)
                log(LANES, "at barrier", start)
                if ACCEPT:
                    acceptance.publish("edge", [start, WARM, DURATION])
                barrier.set()
        name, args = call(lane, turn)
        response = web.StreamResponse(headers={"Content-Type": "text/event-stream"})
        await response.prepare(request)
        if LIVE and lane >= 0 and kind == "claude" and name:
            name = "mcp__hermes__" + name
            assert any(tool["name"] == name for tool in data["tools"]), name
        extra = tool_mix.calls(lane, turn)[1:] if MIX and lane >= 0 else []
        if kind == "claude":
            extra = [("mcp__hermes__" + n, a) for n, a in extra]
            for n, _ in extra:
                assert any(tool["name"] == n for tool in data["tools"]), (
                    n,
                    [x["name"] for x in data["tools"]],
                )
        packets = list(frames(kind, lane, turn, name, args, extra))
        if lane >= 0:
            await barrier.wait()
            margin = 3 if ACCEPT and not PILOT else 1
            due = (
                start
                + turn * PERIOD
                + margin
                + lane * (PERIOD - 2 * margin) / (LANES - 1)
            )
            writes = (
                codex_writes(packets)
                if COALESCE and kind == "codex"
                else enumerate(packets)
            )
            write_count = 0
            for i, payload in writes:
                write_count += 1
                await until(due - (len(packets) - 1 - i) * (0.009 if PILOT else 0.045))
                await response.write(payload)
            sent.append((CLOCK(), lane, turn, kind, due))
            result_bytes = 0
            for msg in messages[-3:]:
                if msg.get("type") == "function_call_output":
                    result_bytes += len(str(msg.get("output", "")).encode())
                elif isinstance(msg.get("content"), list):
                    result_bytes += sum(
                        len(str(piece.get("content", "")).encode())
                        for piece in msg["content"]
                        if piece.get("type") == "tool_result"
                    )
            shapes.append(
                [
                    time.time(),
                    lane,
                    turn,
                    kind,
                    len(raw),
                    wire,
                    len(messages),
                    write_count,
                    result_bytes,
                    call(lane, turn)[0],
                ]
            )
        else:
            for payload in packets:
                await response.write(payload)
        await response.write_eof()
        return response
    except Exception as exc:
        log("provider error", repr(exc))
        errors.append(repr(exc))
        raise


async def picker(viewer):
    schedule = sorted(
        ((i + 0.5) * 900 / count, kind, i)
        for kind, count in (
            ("page", 480 if INBOUND else 237),
            ("deep", 0 if RECENT else (53 if INBOUND else 25)),
            ("pin", 3),
            ("push", 2),
            ("edit", 73),
        )
        for i in range(count)
    )
    counts = Counter()
    sizes = Counter()
    db = sqlite3.connect(HOME / "state.db")
    try:
        target = db.execute(
            "SELECT id FROM sessions WHERE title='Stored chat 1808'"
        ).fetchone()[0]
        for offset, kind, i in schedule:
            if offset >= WARM + DURATION:
                break
            await until(start + offset)
            if kind == "edit":
                with db:
                    assert (
                        db.execute(
                            "UPDATE sessions SET title=? WHERE id=?",
                            (f"Edit {i}", target),
                        ).rowcount
                        == 1
                    )
                continue
            limit = 20000 if kind == "deep" else 200
            calls = []
            if kind == "pin":
                calls.append(dict(scope="stored", limit=1, session_ids=["chat-0"]))
                if i == 0:
                    calls.extend(
                        dict(scope="live", limit=1000, include_hidden=hidden)
                        for hidden in (True, False)
                    )
            else:
                if kind != "push":
                    calls.append(dict(scope="stored", limit=limit))
                calls.append(dict(scope="live", limit=limit, include_hidden=True))
            for params in calls:
                result = await rpc(viewer, "session.list", picker=True, **params)
                assert result["scope"] == params["scope"]
                size = len(result["sessions"])
                if params["scope"] == "stored":
                    assert size == min(params["limit"], 2019), (kind, size)
                if offset >= WARM:
                    counts["session.list"] += 1
                    sizes[f"{kind}:{params['scope']}:{size}"] += 1
    finally:
        db.close()
    return dict(rpcs=counts, pages=sizes)


async def monitor(viewer, sid, epoch, index):
    rates = {
        "session.info": 170,
        "session.transcript": 163,
        "session.list": 0 if PICKER else 51,
        "subagent.list": 10,
        "session.resume": 6,
        "session.events.since": 63,
    }
    schedule = sorted(
        ((n + 0.25 + 0.5 * index) * 314 / count, key, n)
        for key, count in rates.items()
        if count
        for n in range(1 + (WARM + DURATION) * count // 314)
    )
    events = Counter()
    counts = Counter()
    pages = Counter()
    cursor = None
    depth = 0
    seq = 0
    for offset, method, n in schedule:
        if offset >= WARM + DURATION - 0.25:
            break
        await until(start + offset)
        for e in viewer.events:
            events[e["type"]] += 1
            seq = max(seq, e.get("seq", 0))
        viewer.events.clear()
        params = {"session_id": sid}
        if method == "session.list":
            deep = n % 51 in (12, 25, 38)
            params = dict(
                scope="stored" if deep or n % 2 else "live",
                picker=True,
                limit=20000 if deep else 200,
            )
        elif method == "session.events.since":
            params.update(last_sequence=seq, replay_epoch=epoch)
        elif method == "session.transcript":
            params.update(order="latest", limit=500)
            if cursor is not None:
                params.update(cursor=cursor)
        result = await rpc(viewer, method, **params)
        if method == "session.transcript":
            depth += 1
            cursor = (
                result["next_cursor"]
                if depth < 40 and result["rows"] and not result["reset"]
                else None
            )
            if cursor is None:
                depth = 0
            if offset >= WARM:
                pages.update(
                    {k: len(v) for k, v in result.items() if isinstance(v, list)}
                )
        if method == "session.list":
            assert result["scope"] == params["scope"]
        if method == "session.events.since":
            seq = result["last_sequence"]
        if method == "session.resume":
            assert result["subscription_id"]
        if method == "subagent.list":
            assert len(result["subagents"]) == LANES
            if FINISHED:
                assert result["finished_total"] == 5000 and result["finished"], (
                    result["finished_total"],
                    len(result["finished"]),
                )
        if method == "session.info":
            assert "model" in result
        if offset >= WARM:
            counts[method] += 1
    assert events["subagent.tool"] and not viewer.task.done(), events
    return dict(rpcs=counts, events=events, transcript_rows=pages)


def sample(pid):
    proc = Path(f"/proc/{pid}")
    ticks = (proc / "stat").read_text().rsplit(")", 1)[1].split()
    cpu = (int(ticks[11]) + int(ticks[12])) / os.sysconf("SC_CLK_TCK")
    rss = (
        int((proc / "statm").read_text().split()[1]) * os.sysconf("SC_PAGESIZE") / 2**20
    )
    return CLOCK(), cpu, rss


def phases():
    path = HOME / "logs/phase-cpu.json"
    if not path.exists():
        return None
    report = json.loads(path.read_text())
    return dict(
        raw_window=report,
        generated=report["generated_at"],
        transcript=report.get("transcript", {}).get("window"),
        rpc={
            key: value
            for key, value in report["window"].items()
            if key.startswith("gateway.rpc.")
        },
        seconds=report["window_s"],
        top15=sorted(report["window"].items(), key=lambda row: -row[1]["cpu_ns"])[:15],
    )


def mcpu(a, b):
    return round(1000 * (b[1] - a[1]) / (b[0] - a[0]), 3)


def seed_checkpoints():
    with sqlite3.connect(HOME / "state.db") as db:
        children = db.execute(
            "SELECT json_extract(record_json, '$.session_id'), length(cast(record_json as blob)) FROM resumable_subagents WHERE state='running'"
        ).fetchall()
        assert len(children) == LANES
        assert not db.execute(
            "SELECT 1 FROM sqlite_master WHERE name='sqlite_stat1'"
        ).fetchone()
        log("run bytes", sorted({size for _, size in children}))
        db.executemany(
            "INSERT INTO sessions(id,source,parent_session_id,model_config,started_at,ended_at) VALUES (?, 'subagent', 'chat-0', ?, 1, 2)",
            (
                (
                    f"cold-{i}",
                    json.dumps(
                        dict(
                            _subagent_id=f"cold-agent-{i}",
                            _delegate_from="chat-0",
                            _delegate_goal="Verify sample. " * 32,
                        )
                    ),
                )
                for i in range(0 if FINISHED else 5000)
            ),
        )
        if RESUME:
            # Already archived by the real pre-turn compaction.
            return
        db.executemany(
            "INSERT INTO messages(session_id,role,content,timestamp,active,message_uid) VALUES (?,?,?,?,0,?)",
            (
                (
                    child,
                    "assistant" if i % 2 else "user",
                    f"Sample {i}: " + "report data " * 32,
                    i,
                    f"archive-{child}-{i}",
                )
                for child, _ in children
                for i in range(512)
            ),
        )
        log(
            "archived child messages",
            db.execute("SELECT count(*) FROM messages WHERE active=0").fetchone()[0],
        )


def verify(sid):
    db = sqlite3.connect(f"file:{HOME}/state.db?mode=ro", uri=True)
    if FINISHED:
        assert (
            db.execute(
                "SELECT count(*) FROM sessions WHERE parent_session_id=? AND source='subagent' AND ended_at IS NOT NULL",
                (sid,),
            ).fetchone()[0]
            == 5000
        )
        assert (
            db.execute(
                "SELECT count(*) FROM messages WHERE session_id GLOB 'historical-*'"
            ).fetchone()[0]
            == 620000
        )
        log(
            "stored counts",
            {
                name: db.execute("SELECT count(*) FROM " + name).fetchone()[0]
                for name in (
                    "sessions",
                    "async_delegations",
                    "state_meta",
                    "gateway_routing",
                    "session_admissions",
                    "delegation_result_inbox",
                    "resumable_subagents",
                )
            },
        )
        assert (
            db.execute(
                "SELECT count(*) FROM resumable_subagents WHERE state='completed'"
            ).fetchone()[0]
            == 4312
        )
    rows = db.execute(
        "SELECT m.session_id,m.tool_call_id,m.tool_name,m.content FROM messages m JOIN sessions s ON s.id=m.session_id WHERE m.role='tool' AND s.parent_session_id=? AND s.source='subagent'",
        (sid,),
    ).fetchall()
    seen = set()
    lanes = {}
    prior = set()
    for child, uid, name, content in rows:
        if RESUME and uid.startswith("seed-"):
            _, lane, n = uid.split("-")
            assert name == "read_file" and lanes.setdefault(int(lane), child) == child
            assert (lane, n) not in prior
            prior.add((lane, n))
            continue
        lane, turn = map(int, uid.split("_")[-2:])
        assert lanes.setdefault(lane, child) == child
        if MIX:
            idx = int("_extra_" in uid)
            expected, params = tool_mix.calls(lane, turn)[idx]
            assert expected == name and (lane, turn, idx) not in seen, (
                name,
                expected,
                uid,
            )
            seen.add((lane, turn, idx))
            tool_mix.verify(lane, turn, name, params, json.loads(content), sid)
            continue
        expected, params = call(lane, turn)
        assert expected == name and (lane, turn) not in seen
        seen.add((lane, turn))
        val = json.loads(content)
        if name == "terminal":
            assert val["output"] == f"ok-{lane}-{turn}" and val["exit_code"] == 0
            assert f"row {turn}" in (WORK / f"stream-{lane}").read_text().splitlines()
        if name == "write_file":
            assert (
                Path(params["path"]).read_text() == params["content"]
                and val["bytes_written"]
            )
        if name == "read_file":
            assert f"report {lane} {turn - 1}" in val["content"]
        if name == "execute_code":
            assert (
                val["status"] == "success"
                and val["tool_calls_made"] == 1
                and f"check-{lane}-{turn}" in val["output"]
            ), val
        if name == "todo_list":
            assert val["todos"] == params["todos"], val
        if name == "leftovers":
            assert val["ok"] and val["chat"] == sid, val
    if CHECKPOINT:
        assert not db.execute(
            "SELECT 1 FROM sqlite_master WHERE name='sqlite_stat1'"
        ).fetchone()
        if MIX:
            actual = dict(
                db.execute(
                    "SELECT json_extract(record_json,'$.session_id'),json_extract(record_json,'$.cwd') FROM resumable_subagents WHERE state='running'"
                )
            )
            for i, child in lanes.items():
                assert actual[child] == str(
                    WORK
                    / f"dir-{tool_mix.directory(i, (WARM + DURATION) // PERIOD - 1)}"
                ), (i, actual[child])
        latest = ((WARM + DURATION) // PERIOD - 1) % 2
        cwd = str(WORK / f"dir-{latest}")
        assert MIX or (
            db.execute(
                "SELECT count(*) FROM resumable_subagents WHERE state='running' AND json_extract(record_json, '$.cwd')=?",
                (cwd,),
            ).fetchone()[0]
            == LANES
        )
        assert (
            db.execute(
                "SELECT count(*) FROM messages WHERE active=0 AND message_uid LIKE 'archive-%'"
            ).fetchone()[0]
            == LANES * 512
        )
    assert len(set(lanes.values())) == LANES
    if MIX:
        assert seen == {
            (i, t, j)
            for i in range(LANES)
            for t in range((WARM + DURATION) // PERIOD)
            for j in range(len(tool_mix.calls(i, t)))
        }, len(seen)
    assert MIX or seen == {
        (lane, t) for lane in range(LANES) for t in range((WARM + DURATION) // PERIOD)
    }, len(seen)
    if RESUME:
        assert prior == {(str(i), str(n)) for i in range(LANES) for n in range(112)}
        for child in lanes.values():
            assert db.execute(
                "SELECT sum(active=0 AND compacted=1),sum(active=1 AND _compressed_summary=1) FROM messages WHERE session_id=?",
                (child,),
            ).fetchone() == (512, 1)
    return len(seen)


def report(pid, sid, samples):
    lo, hi = start + WARM, start + WARM + DURATION
    models = [r for r in sent if lo <= r[0] < hi]
    tools = [r for r in accepted if lo <= r[0] < hi]
    expected = {
        (lane, t)
        for lane in range(LANES)
        for t in range(WARM // PERIOD, (WARM + DURATION) // PERIOD)
    }
    for rows in (models, tools):
        assert {(r[1], r[2]) for r in rows} == expected and len(rows) == len(
            expected
        ), len(rows)
    assert not errors and turns[-1] == 2, (errors, turns)
    records = [s.split() for s in Path("/work/trace").read_text().splitlines()]
    assert any(k == "loop" and int(float(b)) == pid for k, a, b in records)
    pauses = [
        float(b) - float(a) for k, a, b in records if k == "gc" and lo <= float(a) < hi
    ]
    stalls = [
        float(b) - float(a)
        for k, a, b in records
        if k == "stall" and lo <= float(a) < hi
    ]
    x, cpu, rss = zip(*samples)
    ms = (cpu[-1] - cpu[0]) * 1000
    slope = statistics.linear_regression(x, rss).slope
    minutes = []
    for i in range(0, DURATION, 60):
        stop = min(i + 60, DURATION)
        batch = [r for r in tools if lo + i <= r[0] < lo + stop]
        minutes.append(
            dict(
                mcpu=mcpu(samples[i], samples[stop]),
                lanes=len({r[1] for r in batch}),
                models=sum(lo + i <= r[0] < lo + stop for r in models),
                tools=len(batch),
                writes=sum(r[3] in ("terminal", "write_file") for r in batch),
            )
        )
    mean = mcpu(samples[0], samples[-1])
    return dict(
        revision=sys.argv[1],
        plugin=sys.argv[2],
        python=sys.version,
        cpu=next(
            line.split(":")[1].strip()
            for line in Path("/proc/cpuinfo").read_text().splitlines()
            if line.startswith("model name")
        ),
        affinity=sorted(os.sched_getaffinity(0)),
        pid=pid,
        warmup=WARM,
        seconds=x[-1] - x[0],
        mcpu=mean,
        minutes=minutes,
        models=Counter(r[3] for r in models),
        tools=Counter(r[3] for r in tools),
        model_count=len(models),
        tool_count=len(tools),
        max_late_s=max(r[0] - r[-1] for r in models),
        cpu_ms_per_model=ms / len(models),
        cpu_ms_per_tool=ms / len(tools),
        cpu_ms_per_completion=ms / (len(models) + len(tools)),
        rss_mib=[rss[0], rss[-1]],
        rss_mib_min=slope * 60,
        rss_mib_1k_tools=slope * DURATION * 1000 / len(tools),
        rss_mib_1k_models=slope * DURATION * 1000 / len(models),
        gen2=len(pauses),
        pauses_s=pauses,
        gen2_ms=sum(pauses) * 1000,
        stalls_gt_1s=stalls,
        phase=phases(),
        verified_tool_rows_including_warmup=verify(sid),
        passes=not PILOT and mean <= 200 and all(r["mcpu"] <= 200 for r in minutes),
    )


async def poll_inbound(viewer, origin):
    counts = Counter()
    async with aiohttp.ClientSession(
        headers={"Authorization": "Bearer load40-key"}
    ) as client:
        for i in range(WARM + DURATION):
            await until(start + i + 0.35)
            async with client.get(origin + "/api/health") as response:
                assert response.status == 200, (response.status, await response.text())
                await response.read()
            if i >= WARM:
                counts["health"] += 1
            if i % 5 == 2:
                assert "sessions" in await rpc(viewer, "subagent.roster")
                if i >= WARM:
                    counts["subagent.roster"] += 1
    assert counts == {"health": DURATION, "subagent.roster": DURATION // 5}
    return counts


async def workload(group, proc, viewers, sid, resume, origin):
    await asyncio.wait_for(barrier.wait(), 150 if ACCEPT else 75)
    watchers = [
        group.create_task(monitor(v, sid, resume["replay_epoch"], i))
        for i, v in enumerate(viewers)
    ]
    if INBOUND:
        watchers.append(group.create_task(poll_inbound(viewers[0], origin)))
    if PICKER:
        watchers.append(group.create_task(picker(viewers[0])))
    if ACCEPT:
        census = acceptance.Census(proc.pid, sid, LANES)
    samples = []
    publications = {}
    busy_edges = []
    for i in range(WARM + DURATION + 1):
        await until(start + i)
        assert not errors and proc.poll() is None, errors[:2]
        if counters and i >= WARM and (i - WARM) % 60 == 0:
            busy_edges.append(busy_sample())
        if i >= WARM:
            samples.append(sample(proc.pid))
            if ACCEPT and i < WARM + DURATION:
                census.sample()
        if i % 60 == 0:
            if counters and (publication := phases()):
                publications[publication["generated"]] = publication["raw_window"]
            log(
                "elapsed",
                i,
                "sent",
                len(sent),
                "confirmed",
                len(accepted),
                "rss",
                sample(proc.pid)[2],
            )
    if INBOUND:
        traffic = wire.counts(start + WARM, start + WARM + DURATION)
        log("traffic", traffic)
    if ACCEPT:
        observations = await census.results(samples, WARM, DURATION)
        # Preserve the actual window even when a subsequent workload assertion fails.
        observations.update(
            sent=sent,
            accepted=accepted,
            start=start,
            trace=Path("/work/trace").read_text().splitlines(),
        )
        log(
            "observed",
            len(sent),
            len(accepted),
            min(r[1] for r in census.rows),
            mcpu(samples[0], samples[-1]),
        )
    try:
        result = report(proc.pid, sid, samples)
    except Exception:
        if ACCEPT:
            print(json.dumps({"failed_validation": True, "acceptance": observations}))
        raise
    if ACCEPT:
        result["acceptance"] = observations
        log("finished", shutil.disk_usage("/work"))
    if INBOUND:
        result["device_counts"] = traffic
        result["device_events"] = [
            [t - start, kind, chunks, size] for t, kind, chunks, size in wire.EVENTS
        ]
        result["output_factor"] = tool_mix.FACTOR
        assert (
            traffic["kernel"] > 0
            and traffic["direct"] == result["tools"]["terminal"]
            and traffic["nested"] == result["tools"]["execute_code"]
        ), traffic
    if counters:
        before, after = busy_edges[0], busy_edges[-1] if not PILOT else busy_sample()
        result["busy_edges"] = busy_edges
        result["publications"] = list(publications.values())
        result["steady_start_unix"] = start + WARM + time.time() - CLOCK()
        result["busy_seconds"] = {
            cpu: dict(
                total=total - before[cpu][0],
                fixture=own - before[cpu][1],
                other=total - before[cpu][0] - own + before[cpu][1],
            )
            for cpu, (total, own) in after.items()
        }
        log("busy_seconds", result["busy_seconds"])
    if BIG:
        result["finished_children"] = 5000 if FINISHED else 0
        result["history"] = json.loads(Path("/work/history.json").read_text())
    if PICKER:
        result["picker"] = "recent-ids" if RECENT else "deep"
    if MIX:
        result["tool_mix"] = True
        result["dispatches"] = Counter(
            n
            for i in range(LANES)
            for t in range(WARM // PERIOD, (WARM + DURATION) // PERIOD)
            for n, _ in tool_mix.calls(i, t)
        )
    result["checkpoint"] = CHECKPOINT
    result["child_history"] = RESUME
    result["coalesce"] = COALESCE
    result["live_providers"] = LIVE
    if LIVE:
        rounds = DURATION // PERIOD
        assert result["models"] == (
            {"codex": 10 * rounds, "claude": 2 * rounds, "openrouter": 8 * rounds}
            if LANES == 20
            else {"codex": 21 * rounds, "claude": 3 * rounds, "openrouter": 16 * rounds}
            if ACCEPT
            else {"codex": 36 * rounds, "claude": 4 * rounds}
        )
    if LIVE and (not PILOT or CHECKPOINT):
        window = result["phase"]["raw_window"]["window"]
        for provider in ("openai_codex", "claude_pool"):
            for step in ("send", "receive"):
                assert window[f"provider.{step}.{provider}"]["count"] > 0
    result["log_errors"] = {
        path.name: sum(
            bool(re.search(r"\b(?:ERROR|CRITICAL)\b|^Traceback ", line))
            for line in path.read_text(errors="replace").splitlines()
        )
        for path in (
            HOME / "restart.log",
            HOME / "logs/agent.log",
            HOME / "logs/gateway.log",
        )
        if path.is_file()
    }
    log("log error markers", result["log_errors"])
    if "--plugins" in sys.argv:
        plugins = json.loads(Path("/work/plugins").read_text())
        log("plugins", plugins)
        assert set(plugins) == {
            "device",
            "advanced-delegation",
            "hermes-mobile-app-connector",
            "project-memory",
            "subagent-routes",
            "claude-accounts",
            "claude-subscription-directsdk-experimental",
            "load40",
        }
        assert all(v == [True, False, None] for v in plugins.values())
        result["plugins"] = plugins
    result["shapes"] = shapes
    result["tool_closes"] = [
        [t + time.time() - CLOCK(), name] for t, _, _, name in accepted
    ]
    result["viewers"] = await asyncio.gather(*watchers)
    return result


if __name__ == "__main__":
    counters = busy_counters() if "--busy" in sys.argv else {}
    print(json.dumps(asyncio.run(main())))
