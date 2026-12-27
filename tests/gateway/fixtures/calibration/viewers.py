import asyncio
import time
from collections import Counter


RATES = {
    "session.list": 421,
    "session.transcript": 320,
    "subagent.roster": 207,
    "session.todos": 92,
    "subagent.list": 83,
    "process.list": 83,
    "session.info": 80,
}


async def poll(viewers, sid, args, start):
    duration = args.period * args.rounds
    actors = viewers[1:]
    owners = {
        e["subagent_id"]: e["session_id"]
        for e in viewers[0].subagent_frames()
        if e["type"] == "subagent.start"
    }
    children = list(owners)
    assert len(children) == args.workers
    cursors = {}
    done, rows = Counter(), Counter()
    rates = (
        RATES
        if args.stage
        else {
            "session.list": 480,
            "session.transcript": 640,
            "subagent.roster": 80,
            "session.info": 80,
            "process.list": 80,
        }
    )
    schedule = sorted(
        ((i + 0.5) * 1200 / n, method, i)
        for method, n in rates.items()
        for i in range(round(duration * n / 1200))
    )

    async def one(method, i):
        params = {"session_id": sid}
        viewer = actors[i % len(actors)]
        if method == "session.list":
            params = dict(
                scope="stored" if i % 2 == 0 else "live", limit=200, picker=True
            )
            if i % 2:
                params["include_hidden"] = True
        elif method == "subagent.roster":
            params = {}
        elif method == "session.transcript":
            if i % 8 in (0, 3, 6) if not args.stage else i % 4 == 0:
                params.update(limit=500, order="latest")
            else:
                child = children[i % len(actors)]
                params.update(
                    session_id=owners[child],
                    subagent_id=child,
                    limit=200,
                    order="oldest",
                    tool_details=8192,
                )
                if child in cursors:
                    params.update(cursor=cursors[child])
        result = await viewer.rpc(method, **params)
        assert "code" not in result, (method, str(result)[:400])
        if method == "session.transcript":
            if "subagent_id" in params:
                assert result["available"], result.keys()
                cursors[child] = result["next_cursor"]
            rows[params["order"]] += len(result["rows"])
        elif method == "session.list":
            if params["scope"] == "stored":
                assert len(result["sessions"]) == min(args.stored, 200), len(
                    result["sessions"]
                )
            rows[params["scope"]] += len(result["sessions"])
        done[method] += 1

    async with asyncio.TaskGroup() as group:
        for offset, method, i in schedule:
            await asyncio.sleep(max(0, start + offset - time.monotonic()))
            group.create_task(one(method, i))
    return dict(done=done, rows=rows)
