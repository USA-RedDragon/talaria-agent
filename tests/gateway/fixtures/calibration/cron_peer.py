"""Offline replay of one Hub user's cron viewer against a fixture GatewayRunner.

Hub internal/web/pagestream.go opens two independent, shared-per-user feeds:
Scheduled (5 runs/job) and Scheduled Chats (50). Each uses the no-profile list
then a four-wide history fanout (internal/scheduled/{service,client}.go). The
idle safety interval is 600 seconds after a feed read; changes coalesce for
150 ms. The independent notifier reads only the list at startup and every 60s
(internal/notify/notify.go). An interval override models effective backend
refreshes, not tabs or a claim about observed production traffic. Assume one
unshared backend/profile, all fixture jobs visible, no config/choices reads
or scheduler runs. The number of jobs, depth and mix are synthetic.

Setup is outside the timed gateway process; the HTTP client and its JSON
validation run in a separate PID. Only the fixture login uses POST.
"""

from __future__ import annotations

import asyncio
from collections import Counter
from contextlib import closing
from dataclasses import dataclass
from datetime import datetime, timedelta, UTC
import json
import math
import os
from pathlib import Path
import sqlite3
import sys
import time
from urllib.parse import quote, urlsplit


_JOBS = "/api/cron/jobs"
_FEEDS = {"scheduled": 5, "scheduled_chats": 50}
_FANOUT = 4
_TIMEOUT = 15.0
_USERNAME = "calibration-cron"
_PASSWORD = "fixture-only-not-a-credential"
_RECIPES = (
    (
        "Service health digest",
        "12 * * * *",
        60,
        "Summarize service health changes and list newly degraded checks.",
    ),
    (
        "Release notes watch",
        "27 */6 * * *",
        360,
        "Summarize releases since the previous report and flag breaking changes.",
    ),
    (
        "Nightly backup summary",
        "45 3 * * *",
        1440,
        "Compare backup ages and snapshot completion against the previous day.",
    ),
    (
        "Build queue report",
        "5 */2 * * *",
        120,
        "Report queue length, oldest waiting work, and recent failures by job.",
    ),
    (
        "Morning incident review",
        "10 8 * * *",
        1440,
        "Group new alerts by incident and indicate whether each has recovered.",
    ),
    (
        "Weekly inventory check",
        "20 9 * * 1",
        10080,
        "Compare resource counts and list stale or unassigned entries.",
    ),
)


@dataclass(frozen=True)
class CronSeed:
    home: Path
    runs: dict[str, list[tuple[str, str, float]]]


def setup(home, *, jobs=24, runs_per_job=36, profile_id="fixture") -> CronSeed:
    """Populate one disposable profile before starting the listener or ticker.

    ``runs_per_job`` is the nominal retained depth; some jobs are new, some
    have shorter histories, and mature jobs can carry twice this many runs.
    Output docs, ledger entries and agent session refs are written directly;
    no executable scripts, cron admissions pending on boot, or model calls.
    """
    from cron import executions, jobs as job_store
    from hermes_constants import reset_hermes_home_override, set_hermes_home_override
    from hermes_time import get_timezone
    from persistence.authority.bindings import cron_request_id, local_session_id
    from persistence.authority.vocabulary import CRON_PRINCIPAL_ID
    from persistence.conversation.messages import NewMessage
    from persistence.conversation.sessions import NewSession
    from persistence_assembly import open_persistence, profile_scope
    from session_rules.authorship import injected, user_row

    if (
        type(jobs) is not int
        or jobs < 1
        or type(runs_per_job) is not int
        or runs_per_job < 0
    ):
        raise ValueError("expected positive jobs and nonnegative runs_per_job")
    home = Path(home).resolve()
    if any(
        (home / "cron" / name).exists()
        for name in ("jobs.json", "executions.db", "output")
    ):
        raise ValueError("cron setup requires an unseeded private cron store")
    home.mkdir(parents=True, exist_ok=True)
    scope = set_hermes_home_override(home)
    manifest = {}
    records, ledger, session_times = [], [], []
    try:
        zone = get_timezone()
        now = datetime.now(UTC).replace(microsecond=0)
        with open_persistence(profile_scope(home=home)) as store:
            epoch = store.runtime.begin_epoch(instance_id="calibration-cron-history")
            for index in range(jobs):
                label, expression, period, prompt = _RECIPES[index % len(_RECIPES)]
                name = f"{label} / group {1 + index // len(_RECIPES)}"
                job_id = f"ca1b{index:08x}"
                script = index % 7 == 3
                paused = index % 9 == 7
                count = (
                    runs_per_job,
                    2 * runs_per_job,
                    runs_per_job // 3,
                    runs_per_job,
                    runs_per_job // 2,
                    0,
                )[index % 6]
                latest = now - timedelta(minutes=15 + 13 * index)
                created = latest - timedelta(minutes=period * max(1, count))
                next_run = now + timedelta(minutes=period + index + 1)
                prompt = (
                    f"{prompt} Use only the synthetic {name.lower()} input. "
                    "Give the time window, any changes that need action, and a concise status summary."
                )
                record = dict(
                    id=job_id,
                    name=name,
                    prompt=None if script else prompt,
                    script=f"calibration-{index}.py" if script else None,
                    no_agent=script,
                    schedule=job_store.parse_schedule(expression),
                    schedule_display=expression,
                    created_at=created.isoformat(),
                    next_run_at=None if paused else next_run.isoformat(),
                    enabled=not paused,
                    state="paused" if paused else "scheduled",
                    paused_at=now.isoformat() if paused else None,
                    paused_reason="Awaiting fixture review" if paused else None,
                    repeat={"times": None, "completed": count},
                    deliver="local",
                    talaria_results="hub",
                    enabled_toolsets=[],
                    last_run_at=None,
                    last_status=None,
                    last_error=None,
                    last_delivery_error=None,
                )
                out_dir = home / "cron" / "output" / job_id
                if count:
                    out_dir.mkdir(parents=True)
                manifest[job_id] = expected = []
                for run in range(count):
                    claimed = latest - timedelta(minutes=period * run)
                    started = claimed + timedelta(seconds=1)
                    finished = started + timedelta(seconds=8 + (index + run * 7) % 75)
                    doc_at = finished - timedelta(seconds=1)
                    stem = doc_at.astimezone(zone).strftime("%Y-%m-%d_%H-%M-%S")
                    execution_id = f"{index:08x}{run:024x}"
                    failed = (index + 3 * run) % 23 == 4
                    error = "Fixture input snapshot was incomplete" if failed else None
                    status = "failed" if failed else "completed"
                    outcome = "no_targets" if not failed else None
                    ledger.append(
                        (
                            execution_id,
                            job_id,
                            "scheduled",
                            "calibration-history",
                            0,
                            status,
                            claimed.isoformat(),
                            started.isoformat(),
                            finished.isoformat(),
                            error,
                            outcome,
                            claimed.isoformat(),
                        )
                    )
                    result = (
                        f"## {name}\n\nWindow ending {claimed.isoformat()}.\n\n"
                        f"- Reviewed {3 + (index + run) % 29} fixture entries.\n"
                        f"- {error or 'No new action required.'}\n"
                        "- Prior snapshot retained for the next comparison.\n"
                    )
                    (out_dir / f"{stem}.md").write_text(result, encoding="utf-8")
                    if run == 0:
                        record.update(
                            last_run_at=finished.isoformat(),
                            last_status="error" if failed else "ok",
                            last_error=error,
                            last_failure={"at": finished.isoformat(), "detail": error}
                            if failed
                            else None,
                            failure_streak=int(failed),
                        )
                    if script:
                        expected.append(
                            (
                                f"cron_output:{job_id}:{stem}",
                                "cron_output",
                                doc_at.timestamp(),
                            )
                        )
                        continue
                    request_id = cron_request_id(job_id, execution_id)
                    legacy = run % 4 == 3
                    if legacy:
                        sid = f"cron_{job_id}_{started.astimezone(zone):%Y%m%d_%H%M%S}"
                    else:
                        sid = local_session_id(
                            profile_id, CRON_PRINCIPAL_ID, request_id
                        )
                    store.sessions.create(
                        NewSession(
                            session_id=sid, source="cron", model="calibration-offline"
                        )
                    )
                    if not legacy:
                        store.admissions.admit(
                            epoch=epoch,
                            principal_id=CRON_PRINCIPAL_ID,
                            session_id=sid,
                            request_id=request_id,
                            payload={"text": prompt},
                        )
                        claim = store.admissions.claim(epoch=epoch, session_id=sid)
                        store.admissions.settle(
                            epoch=epoch,
                            admission_id=claim.admission_id,
                            generation=claim.generation,
                            outcome=status,
                        )
                    store.sessions.set_title(
                        sid, f"{name} · {started:%Y-%m-%d %H:%M} UTC"
                    )
                    store.messages.append_batch(
                        sid,
                        (
                            NewMessage.from_live(
                                user_row(
                                    prompt,
                                    injected("cron"),
                                    timestamp=started.timestamp(),
                                )
                            ),
                            NewMessage(
                                "assistant",
                                result,
                                timestamp=doc_at.timestamp(),
                                finish_reason="stop",
                            ),
                        ),
                    )
                    store.sessions.end(
                        sid, "cron_completed", activity_at=finished.timestamp()
                    )
                    session_times.append(
                        (
                            started.timestamp(),
                            finished.timestamp(),
                            400 + 89 * (run % 12),
                            45 + 17 * (index % 8),
                            sid,
                        )
                    )
                    expected.append((sid, "cron", started.timestamp()))
                records.append(record)
        with closing(sqlite3.connect(home / "state.db")) as conn, conn:
            conn.executemany(
                "UPDATE sessions SET started_at=?, ended_at=?, input_tokens=?, output_tokens=? WHERE id=?",
                session_times,
            )
        with executions._transaction() as conn:
            recent = sorted(ledger, key=lambda row: (row[6], row[0]), reverse=True)[
                : executions.MAX_TERMINAL_EXECUTIONS
            ]
            conn.executemany(
                "INSERT INTO executions (id,job_id,source,process_id,pid,status,claimed_at,started_at,"
                "finished_at,error,delivery_outcome,scheduled_instant) VALUES (?,?,?,?,?,?,?,?,?,?,?,?)",
                recent,
            )
        with job_store.use_cron_store(home):
            job_store.save_jobs(records)
    finally:
        reset_hermes_home_override(scope)
    return CronSeed(home, manifest)


def _loopback_origin(origin):
    url = urlsplit(origin)
    if (
        url.scheme != "http"
        or url.hostname not in ("127.0.0.1", "::1")
        or not url.port
        or url.username is not None
        or url.password is not None
        or url.path not in ("", "/")
        or url.query
        or url.fragment
    ):
        raise ValueError("cron replay requires a plain loopback listener origin")
    return origin.rstrip("/")


async def configure_auth(api):
    """Install fixture-only Basic login on the real listener; return its teardown."""
    from hermes_cli.dashboard_auth.registry import (
        register_provider,
        unregister_global_provider,
    )
    from plugins.dashboard_auth.basic import BasicAuthProvider, hash_password

    _loopback_origin(api.api_origin)
    if api.socket.getsockname()[0] not in ("127.0.0.1", "::1"):
        raise ValueError("cron fixture authentication requires a loopback-only bind")
    web = await api.app.ensure()
    previous = web.app.state.auth_required
    provider = BasicAuthProvider(
        username=_USERNAME,
        password_hash=hash_password(_PASSWORD),
        secret=os.urandom(32),
    )
    register_provider(provider)
    web.app.state.auth_required = True

    def teardown():
        unregister_global_provider("basic", provider)
        web.app.state.auth_required = previous

    return teardown


@dataclass
class CronPeer:
    _done: asyncio.Event
    task: asyncio.Task


def start(
    api_origin,
    seed,
    *,
    duration=None,
    start_at=None,
    offset=0.0,
    interval=600.0,
    notifier_interval=60.0,
) -> CronPeer:
    """Start the separate viewer PID; a duration bounds admission of new GETs.

    ``offset`` is the first arrival relative to monotonic ``start_at`` (which
    defaults to this call). ``interval=None`` runs only the initial feed reads;
    ``notifier_interval=None`` omits the independent notifier. Stop before
    shutting the listener down. An in-flight response may finish after the cap.
    """
    origin = _loopback_origin(api_origin)
    for name, value in {
        "interval": interval,
        "notifier_interval": notifier_interval,
        "duration": duration,
        "offset": offset,
    }.items():
        if value is None and name != "offset":
            continue
        if not math.isfinite(value) or value < 0 or (value == 0 and name != "offset"):
            raise ValueError(f"invalid cron replay {name}")
    t0 = time.monotonic() if start_at is None else start_at
    if not math.isfinite(t0):
        raise ValueError("start_at must be a finite monotonic timestamp")
    done = asyncio.Event()
    payload = dict(
        origin=origin,
        runs=seed.runs,
        home=str(seed.home),
        first=t0 + offset,
        deadline=None if duration is None else t0 + duration,
        interval=interval,
        notifier_interval=notifier_interval,
    )
    return CronPeer(
        done,
        asyncio.create_task(_client_process(payload, done), name="cron-replay-client"),
    )


async def stop(peer) -> dict:
    """Stop new requests, drain outstanding calls and return verified counters."""
    peer._done.set()
    return await asyncio.shield(peer.task)


async def _client_process(payload, done):
    process = await asyncio.create_subprocess_exec(
        sys.executable,
        str(Path(__file__).resolve()),
        "--client",
        stdin=asyncio.subprocess.PIPE,
        stdout=asyncio.subprocess.PIPE,
    )
    finished = asyncio.create_task(process.stdout.read())
    stop_requested = asyncio.create_task(done.wait())
    try:
        process.stdin.write(json.dumps(payload, separators=(",", ":")).encode() + b"\n")
        await process.stdin.drain()
        await asyncio.wait(
            (finished, stop_requested), return_when=asyncio.FIRST_COMPLETED
        )
        process.stdin.close()
        data = await asyncio.wait_for(finished, timeout=_TIMEOUT + 5)
        if await process.wait():
            raise RuntimeError(f"cron replay client exited {process.returncode}")
        return json.loads(data)
    finally:
        stop_requested.cancel()
        process.stdin.close()
        if process.returncode is None:
            try:
                process.kill()
            except ProcessLookupError:
                pass
            await process.wait()
        await asyncio.gather(stop_requested, finished, return_exceptions=True)


class _WindowClosed(Exception):
    pass


async def _drive(payload, stopped):
    import httpx

    origin = _loopback_origin(payload["origin"])
    known = payload["runs"]
    deadline = payload["deadline"]
    stats = {
        key: Counter()
        for key in (
            "list_gets",
            "run_gets",
            "run_rows",
            "response_bytes",
            "cycles",
            "partial_cycles",
        )
    }
    stats.update(
        active=0,
        max_inflight=0,
        max_inflight_per_feed=Counter(),
        rows_by_source=Counter(),
        requests_before_auth=0,
        logins=0,
        first_request=None,
        last_request=None,
    )
    active = Counter()

    def within_window():
        return not stopped.is_set() and (
            deadline is None or time.monotonic() < deadline
        )

    async def wait_at(when):
        until = when if deadline is None else min(when, deadline)
        try:
            await asyncio.wait_for(
                stopped.wait(), timeout=max(0.0, until - time.monotonic())
            )
        except TimeoutError:
            return within_window() and (deadline is None or when < deadline)
        return False

    def mark_get(feed):
        now = time.monotonic()
        if stopped.is_set() or (deadline is not None and now >= deadline):
            raise _WindowClosed
        if stats["first_request"] is None:
            stats["first_request"] = now
        stats["last_request"] = now
        active[feed] += 1
        stats["active"] += 1
        stats["max_inflight"] = max(stats["max_inflight"], stats["active"])
        stats["max_inflight_per_feed"][feed] = max(
            stats["max_inflight_per_feed"][feed], active[feed]
        )

    limits = httpx.Limits(
        max_connections=2 * _FANOUT + 1, max_keepalive_connections=2 * _FANOUT + 1
    )
    async with httpx.AsyncClient(
        base_url=origin,
        trust_env=False,
        headers={"Accept": "application/json"},
        timeout=_TIMEOUT,
        limits=limits,
    ) as client:

        async def get(feed, path, params=None):
            mark_get(feed)
            try:
                reply = await client.get(path, params=params)
                reply.raise_for_status()
            finally:
                active[feed] -= 1
                stats["active"] -= 1
            stats["response_bytes"][feed] += len(reply.content)
            return reply.json()

        async def fanout(feed, limit):
            jobs = await get(feed, _JOBS)
            stats["list_gets"][feed] += 1
            ids = [job["id"] for job in jobs]
            if len(ids) != len(known) or set(ids) != known.keys():
                raise AssertionError(
                    f"{feed} returned {len(ids)} jobs; expected exactly {len(known)} synthetic ids"
                )
            if any(job["hermes_home"] != payload["home"] for job in jobs):
                raise AssertionError(f"{feed} crossed the synthetic profile boundary")
            if limit is None:
                return

            async def worker():
                for job_id in ids_iter:
                    try:
                        answer = await get(
                            feed,
                            f"{_JOBS}/{quote(job_id, safe='')}/runs",
                            {"limit": limit},
                        )
                    except _WindowClosed:
                        return False
                    runs = answer["runs"]
                    got = [
                        [row["id"], row["source"], row["started_at"]] for row in runs
                    ]
                    if answer["limit"] != limit or got != known[job_id][:limit]:
                        raise AssertionError(
                            f"{feed} history mismatch for {job_id}: {got!r} != {known[job_id][:limit]!r}"
                        )
                    if any(
                        row["source"] == "cron"
                        and (
                            not row["message_count"]
                            or not row["preview"]
                            or row["is_active"]
                            or row["scheduler_owned"]
                        )
                        for row in runs
                    ):
                        raise AssertionError(
                            f"{feed} received incomplete settled agent history for {job_id}"
                        )
                    stats["run_gets"][feed] += 1
                    stats["run_rows"][feed] += len(runs)
                    stats["rows_by_source"].update(row["source"] for row in runs)
                return True

            ids_iter = iter(ids)
            async with asyncio.TaskGroup() as group:
                workers = [
                    group.create_task(worker()) for _ in range(min(_FANOUT, len(ids)))
                ]
            if not all(worker.result() for worker in workers):
                raise _WindowClosed

        async def repeat(feed, limit, every):
            when = payload["first"]
            while await wait_at(when):
                closed = False
                try:
                    await fanout(feed, limit)
                except* _WindowClosed:
                    closed = True
                if closed:
                    stats["partial_cycles"][feed] += 1
                    return
                stats["cycles"][feed] += 1
                if every is None:
                    return
                when = time.monotonic() + every + (0.15 if limit is not None else 0)

        if await wait_at(payload["first"]):
            mark_get("auth")
            try:
                denied = await client.get(_JOBS)
                if denied.status_code != 401:
                    raise AssertionError(
                        f"cron GET without a dashboard session returned {denied.status_code}, not 401"
                    )
                stats["requests_before_auth"] += 1
            finally:
                active["auth"] -= 1
                stats["active"] -= 1
            if within_window():
                login = await client.post(
                    "/auth/password-login",
                    json={
                        "provider": "basic",
                        "username": _USERNAME,
                        "password": _PASSWORD,
                    },
                )
                login.raise_for_status()
                stats["logins"] += 1
                async with asyncio.TaskGroup() as group:
                    for feed, limit in _FEEDS.items():
                        group.create_task(repeat(feed, limit, payload["interval"]))
                    if payload["notifier_interval"] is not None:
                        group.create_task(
                            repeat("notifier", None, payload["notifier_interval"])
                        )
    del stats["active"]
    return stats


async def _child(payload):
    stopped = asyncio.Event()
    loop = asyncio.get_running_loop()

    def request_stop():
        loop.remove_reader(sys.stdin.fileno())
        stopped.set()

    loop.add_reader(sys.stdin.fileno(), request_stop)
    try:
        results = await _drive(payload, stopped)
    finally:
        loop.remove_reader(sys.stdin.fileno())
    results["client_cpu"] = time.process_time()
    print(json.dumps(results, separators=(",", ":")))


if __name__ == "__main__":
    if sys.argv[1:] != ["--client"]:
        raise SystemExit("cron_peer is a fixture module; use setup/start/stop")
    asyncio.run(_child(json.loads(sys.stdin.buffer.readline())))
