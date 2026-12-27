"""Run with bash tests/gateway/fixtures/calibration/run.sh NEW_SCRATCH -m replay --workers 40 --stage 5."""

import argparse
import asyncio
import contextlib
import json
import os
import re
import resource
import socket
import threading
import time
import traceback
from collections import Counter
from pathlib import Path

from model_peer import Model, plan


HOME = Path("/w/state")


def fixture_history(n):
    for i in range(n):
        cid = f"call_hist_{i}"
        yield dict(
            role="assistant",
            content="",
            tool_calls=[
                dict(
                    id=cid,
                    type="function",
                    function=dict(
                        name="read_file",
                        arguments=json.dumps({"path": f"code/module{i}.py"}),
                    ),
                )
            ],
        )
        yield dict(
            role="tool",
            tool_call_id=cid,
            name="read_file",
            content="".join(
                f"{j:04d}|    value_{i}_{j} = get_item({j}, default=None)\n"
                for j in range(96)
            ),
        )


def inject(args, store, url, sessions):
    from agent import codex_headers
    from agent.turn_facade import TurnFacadeMixin
    from persistence.conversation.messages import NewMessage

    original = TurnFacadeMixin.run_conversation
    codex_headers.is_official_codex_base_url = lambda base: base == url

    def conversation(self, user_message, *a, **kw):
        match = re.search(r"CALIB_LANE_(\d+)", str(user_message))
        if match:
            lane = int(match[1])
            assert lane not in sessions
            sessions[lane] = self.session_id
            history = list(fixture_history(args.history))
            if args.stage >= 2:
                store.messages.append_batch(
                    self.session_id, [NewMessage.from_live(m) for m in history]
                )
            kw["conversation_history"] = history
        self.api_mode = "codex_responses"
        return original(self, user_message, *a, **kw)

    TurnFacadeMixin.run_conversation = conversation


def seed(args, authority, sid):
    from gateway.session_contract import SessionActor
    from gateway.session_local import create_local_session
    from persistence.conversation.messages import NewMessage
    from tests.fixtures.storage_seed import seed_session
    from gateway.owner_identity import host_owner_subject

    actor = SessionActor(
        host_owner_subject(),
        authority.profile_id,
        frozenset({"session:create", "session:read"}),
        "native",
    )
    store = authority.persistence
    chats = []
    for i in range(args.stored):
        ref = create_local_session(
            authority,
            actor,
            dict(request_id=f"old-{i}", source="gui", model="fixture", toolsets=[]),
        )
        authority.sessions.pop(ref.session_id)
        chats.append(ref.session_id)
    for i in range(len(chats) * 5):
        parent = chats[i % len(chats)]
        seed_session(
            store,
            f"old-child-{i}",
            "subagent",
            parent_session_id=parent,
            model_config={"_delegate_from": parent},
        )
    if args.stage >= 2:
        messages = [NewMessage.from_live(m) for m in fixture_history(550)]
        for old in chats[: args.full_chats]:
            store.messages.append_batch(old, messages)
    else:
        messages = [
            NewMessage(role="assistant", content=f"prior message {i}")
            for i in range(1100)
        ]
    store.messages.append_batch(sid, messages)


def task_sample():
    out = {}
    for t in threading.enumerate():
        try:
            out[t] = int(
                Path(f"/proc/self/task/{t.native_id}/schedstat").read_text().split()[0]
            )
        except FileNotFoundError:
            pass
    return out


def children():
    r = resource.getrusage(resource.RUSAGE_CHILDREN)
    return r.ru_utime + r.ru_stime


class Charge:
    def __init__(self):
        self.dead = {}
        orig = self.orig = threading.Thread.run

        def run(t):
            try:
                return orig(t)
            finally:
                self.dead[t] = time.thread_time_ns()

        threading.Thread.run = run

    def begin(self):
        self.dead.clear()
        self.start = task_sample()
        self.kids = children()
        self.cpu = time.process_time()
        self.at = time.monotonic()

    def stop(self):
        wall = time.monotonic() - self.at
        cpu = time.process_time() - self.cpu
        kids = children() - self.kids
        threading.Thread.run = self.orig
        groups = Counter()
        for t, ns in (task_sample() | self.dead).items():
            name = re.sub(r"\d+", "#", t.name)
            if name.startswith("hermes-periodic-callback-"):
                name = "hermes-periodic-callback"
            groups[name] += (ns - self.start.get(t, 0)) / 1e6 / wall
        return dict(
            wall=wall,
            pid=cpu * 1000 / wall,
            children=kids * 1000 / wall,
            threads=groups,
            unassigned=cpu * 1000 / wall - sum(groups.values()),
        )


async def barrier(event, model, timeout, viewer):
    until = time.monotonic() + timeout
    while not await asyncio.to_thread(event.wait, 0.5):
        if model.failed.is_set() or time.monotonic() > until:
            print("Last events", [str(e)[:300] for e in viewer.events[-8:]])
            raise RuntimeError("Failed model barrier")


async def exercise(args, model, authority, viewers, device, api, cron):
    from tests.fixtures.storage_read import transcript_rows
    from tests.waiting import async_wait_until

    store = authority.persistence
    sender = viewers[0]
    created = await sender.rpc(
        "session.create",
        request_id="calibration",
        source="gui",
        toolsets=["terminal", "file", "delegation", "code_execution"],
    )
    sid = created["session_id"]
    sessions = {}
    meter = Charge()
    inject(args, store, model.url, sessions)
    if device:
        device.bind(sid)
    await asyncio.to_thread(seed, args, authority, sid)
    for viewer in viewers:
        reply = await viewer.rpc("session.resume", session_id=sid)
        assert reply.get("subscription_id"), str(reply)[:200]
    roots = [sid]
    for j in range(1, args.parents):
        another = await sender.rpc(
            "session.create",
            request_id=f"calibration-{j}",
            source="gui",
            toolsets=["terminal", "file", "delegation", "code_execution"],
        )
        parent = another["session_id"]
        roots.append(parent)
        if device:
            device.bind(parent)
        for viewer in viewers:
            reply = await viewer.rpc("session.resume", session_id=parent)
            assert reply.get("subscription_id"), str(reply)[:200]
    for j, parent in enumerate(roots):
        receipt = await sender.rpc(
            "prompt.submit",
            session_id=parent,
            input_id=f"fan-{j}",
            text=f"Run calibration root {j}",
        )
        assert receipt.get("admission_id"), receipt
    await barrier(model.ready, model, args.timeout, sender)
    assert len(sessions) == args.workers
    print("ready", args.workers)
    duration = args.period * args.rounds
    extra = {}
    if args.stage >= 4:
        import claude_peer
    if cron:
        import cron_peer
    from viewers import poll

    if device:
        allow = {
            device.tool_calls(case, sample_id=f"{i}_{j}_{k}")[0][1]["code"].strip()
            for i, rounds in enumerate(args.plan)
            for j, group in enumerate(rounds)
            for k, case in enumerate(group)
            if case == "execute_code"
        }
        answers = set()

        async def answer():
            pos = 0
            while not model.done.is_set():
                for event in sender.events[pos:]:
                    pos += 1
                    if event["type"] != "approval.request":
                        continue
                    p = event["payload"]
                    prompt = p["prompt_id"]
                    if prompt in answers:
                        continue
                    cmd = p["command"].strip().splitlines()
                    assert (
                        event["session_id"] in roots
                        and cmd[0] == "execute_code <<'PY'"
                        and cmd[-1] == "PY"
                    ), cmd
                    assert "\n".join(cmd[1:-1]).strip() in allow, cmd
                    result = await sender.rpc(
                        "approval.respond",
                        session_id=event["session_id"],
                        execution_generation=p["execution_generation"],
                        prompt_id=prompt,
                        choice="once",
                    )
                    assert "code" not in result, result
                    answers.add(prompt)
                await asyncio.sleep(0.05)

        answering = asyncio.create_task(answer())
    meter.begin()
    model.start.value = meter.at
    model.go.set()
    if cron:
        traffic = cron_peer.start(
            api.api_origin,
            cron,
            start_at=meter.at,
            duration=duration,
            offset=duration * 0.25,
        )
    if args.stage >= 4:
        cli = claude_peer.start(args.workers, duration=duration, start_at=meter.at)
    _, hub = await asyncio.gather(
        barrier(model.done, model, duration + args.timeout, sender),
        poll(viewers, sid, args, meter.at),
    )
    if device:
        await answering
        extra["approvals"] = len(answers)
    if cron:
        extra["cron"] = await cron_peer.stop(traffic)
    if args.stage >= 4:
        c = extra["claude"] = await asyncio.to_thread(claude_peer.stop, cli)
        assert (
            c["completed"] == c["scheduled"] == c["reaped"] == c["upstream_requests"]
        ), c
    stats = meter.stop()
    if cron:
        stats["children"] -= extra["cron"]["client_cpu"] * 1000 / stats["wall"]
    if device:
        extra["device"] = device.wire_counts()
        assert extra["device"]["exec"] > args.workers * args.rounds
    model.release.set()
    await async_wait_until(
        lambda: (
            sum(e["type"] == "subagent.complete" for e in sender.events) == args.workers
        ),
        timeout=90,
        what="all children",
    )
    for i, child in sessions.items():
        rows = transcript_rows(store, child)
        assert rows[-1]["content"] == f"FINAL_{i}", str(rows[-1])[:200]
        ids = [
            r["tool_call_id"]
            for r in rows
            if r["role"] == "tool" and "hist_" not in r["tool_call_id"]
        ]
        assert ids == [
            f"call_{i}_{j}_{k}"
            for j, group in enumerate(args.plan[i])
            for k in range(len(group))
        ], ids
    peer = json.loads(Path("/w/peer.json").read_text())
    assert peer["requests"] == args.workers * (args.rounds + 1)
    if args.stage < 5:
        assert sorted(Path("/w/markers").read_text().splitlines()) == sorted(
            f"{i}_{j}_{k}"
            for i, rounds in enumerate(args.plan)
            for j, group in enumerate(rounds)
            for k, kind in enumerate(group)
            if kind == "terminal"
        )
    return dict(
        **stats,
        **extra,
        **peer,
        hub=hub,
        workers=args.workers,
        parents=args.parents,
        stage=args.stage,
        volume=sum(p.stat().st_size for p in HOME.glob("state.db*")),
    )


async def probe(args, model, device):
    import websockets
    from gateway.run import GatewayRunner
    from gateway.run_api import start_gateway_api, stop_gateway_api
    from gateway.session_authority import initialize_session_authority
    from hermes_cli import web_server
    from hermes_cli.dashboard_auth.ws_tickets import mint_ticket
    from tests.gateway.fixtures.subagent_live_peer import Viewer

    cron = None
    if args.stage >= 3:
        import cron_peer

        cron = cron_peer.setup(HOME)
    runner = GatewayRunner()
    authority = await initialize_session_authority(
        runner, profile_id="fixture", instance_id="calibration"
    )
    api = await start_gateway_api(runner)
    web_server.app.state.auth_required = True
    origin = api.api_origin.replace("http:", "ws:")
    async with contextlib.AsyncExitStack() as stack:
        stack.push_async_callback(stop_gateway_api, api)
        if cron:
            stack.callback(await cron_peer.configure_auth(api))
        viewers = []
        for i in range(1 + (args.viewers if args.stage else 1)):
            ticket = mint_ticket(
                user_id="owner" if not i else f"viewer{i}", provider="basic"
            )
            ws = await stack.enter_async_context(
                websockets.connect(
                    f"{origin}/api/ws?ticket={ticket}", max_size=32 << 20
                )
            )
            viewers.append(Viewer(ws))
        return await exercise(args, model, authority, viewers, device, api, cron)


def main():
    assert socket.if_nameindex() == [(1, "lo")] and os.sched_getaffinity(0) == set(
        range(17, 21)
    )
    cli = argparse.ArgumentParser()
    for name, default in dict(
        workers=10,
        parents=1,
        rounds=5,
        stage=0,
        viewers=4,
        history=163,
        stored=300,
        full_chats=32,
        timeout=90,
    ).items():
        cli.add_argument("--" + name.replace("_", "-"), type=int, default=default)
    cli.add_argument("--period", type=float, default=18)
    args = cli.parse_args()
    assert 1 <= args.parents <= args.workers
    args.plan = plan(args)
    os.chdir("/w")
    HOME.mkdir()
    os.environ.update(
        HERMES_HOME=str(HOME), OPENAI_API_KEY="loopback-only", TERMINAL_ENV="local"
    )
    for i, rounds in enumerate(args.plan):
        for j, group in enumerate(rounds):
            for k, case in enumerate(group):
                uid = f"{i}_{j}_{k}"
                if case == "read_file":
                    Path(f"read-{uid}").write_text(f"READ_OK_{uid}\n")
    model = Model(args)
    try:
        from tests.gateway.fixtures.local_recovery_probe import seed_offline_models_dev

        seed_offline_models_dev(HOME)
        os.environ["OPENAI_BASE_URL"] = model.url
        (HOME / "config.yaml").write_text(
            f"model:\n  default: local-live\n  provider: custom\n  api_mode: codex_responses\n  context_length: 1048576\n  base_url: {model.url}\n"
            "tools:\n  tool_search:\n    eager: [process_manage]\n"
            "streaming:\n  enabled: false\ndelegation:\n  max_spawn_depth: 1\n  max_concurrent_children: 40\n  max_concurrent_children_total: 40\n"
            "auxiliary:\n  title_generation:\n    enabled: false\n"
        )
        with contextlib.ExitStack() as stack:
            device = None
            if args.stage >= 5:
                import device_peer

                device = stack.enter_context(device_peer.install(Path("/w/device")))
            result = asyncio.run(probe(args, model, device))
        Path("metrics.json").write_text(json.dumps(result, indent=2))
        print(result["pid"], result["children"], result["wall"])
    finally:
        model.close()


if __name__ == "__main__":
    try:
        main()
    except BaseException:
        traceback.print_exc()
        os._exit(1)
    os._exit(0)
