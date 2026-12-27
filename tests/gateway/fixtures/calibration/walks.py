"""Replay t198 aggregate UI shapes rather than arch314's child log panes."""

import asyncio
from collections import Counter
import time


def seed_archive(store, sid, generations):
    from agent.context_compressor import SUMMARY_PREFIX
    from persistence.conversation.messages import NewMessage
    from session_rules.authorship import typed, user_row
    from replay import fixture_history

    for g in range(generations):
        rows = [NewMessage.from_live(user_row(f"review part {g}", typed()))]
        for row in fixture_history(200):
            if row["role"] == "tool":
                row["content"] = row["content"][:2800]
                row["tool_call_id"] += f"_g{g}"
            else:
                row["tool_calls"][0]["id"] += f"_g{g}"
            rows.append(NewMessage.from_live(row))
        store.messages.append_batch(sid, rows)
        store.messages.compact(
            sid,
            [NewMessage.from_live(user_row(f"{SUMMARY_PREFIX}\nsummary {g}", typed()))],
            carried_tail_count=0,
        )


def install(generations):
    import replay
    import viewers

    original = replay.seed

    def seed(args, authority, sid):
        seed_archive(authority.persistence, sid, generations)
        original(args, authority, sid)

    replay.seed = seed
    viewers.poll = poll


async def poll(viewers, sid, args, start):
    duration = args.period * args.rounds
    actors = viewers[1:]
    done, rows = Counter(), Counter()
    rates = {
        "session.list": 696,
        "session.transcript": 410,
        "subagent.roster": 345,
        "session.todos": 49,
        "process.list": 46,
        "session.info": 82,
        "subagent.list": 46,
    }
    schedule = sorted(
        ((i + 0.5) * 1200 / n, method, i)
        for method, n in rates.items()
        for i in range(round(duration * n / 1200))
    )
    cursor = None

    async def one(method, i):
        nonlocal cursor
        params = {"session_id": sid}
        viewer = actors[i % len(actors)]
        if method == "session.list":
            params = dict(
                scope="stored" if i % 2 == 0 else "live",
                limit=20000 if (i // 2) % 12 == 5 else 200,
                picker=True,
            )
            if i % 2:
                params["include_hidden"] = True
        elif method == "subagent.roster":
            params = {}
        elif method == "session.transcript":
            params.update(limit=500, order="latest")
            if i % 24 == 0:
                cursor = None
            if cursor:
                params["cursor"] = cursor
            viewer = actors[(i // 24) % len(actors)]
        result = await viewer.rpc(method, **params)
        assert "code" not in result, (method, str(result)[:400])
        if method == "session.transcript":
            assert result["rows"] or cursor or result["reset"], result.keys()
            rows["reset"] += int(result["reset"])
            cursor = result["next_cursor"]
            rows["latest"] += len(result["rows"])
            rows["cursor"] += int("cursor" in params)
        elif method == "session.list":
            if params["scope"] == "stored":
                assert len(result["sessions"]) >= min(args.stored, params["limit"]), (
                    len(result["sessions"])
                )
            rows[params["scope"]] += len(result["sessions"])
        done[method] += 1

    async with asyncio.TaskGroup() as group:
        for offset, method, i in schedule:
            await asyncio.sleep(max(0, start + offset - time.monotonic()))
            group.create_task(one(method, i))
    return dict(done=done, rows=rows)
