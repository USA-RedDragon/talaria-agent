"""``gateway.restart_turn_handoff_per_turn`` (false = off): each running turn moves to the next gateway at its
own step boundary, while the next gateway already serves everything else.

``gateway.restart_turn_handoff_boundary`` (0131) waits on the old gateway until every running turn reached a
boundary, then the next gateway takes the profile over and resumes them all at once: a turn that reached its
boundary early waits for the slowest one (up to ``restart_turn_handoff_wait_seconds``), and new input and API
runs wait for the takeover. With this key both gateways serve for a while:

The old gateway (the *carrier*), at the restart:

* asks every running turn to stop at its next step boundary, hands a turn parked on its own clarify or
  approval over at once (0131's withdraw), closes admission and asks the tool workers of the running turns to
  yield (a foreground terminal command moves to the background, so the process handoff takes it along);
* hands background subagents and processes over as a restart stop does (while a carried turn runs a tool call,
  each process goes to the next gateway at once and this gateway only relays its output, exit and kill until the
  real handoff, ``tools/process_registry_relay.py``), stops cron, and records itself as
  the carrier of its claims in state.db (``runtime.begin_turn_carry``, its runtime epoch and turns) and
  holds ``$HERMES_HOME/.turn-carry.lock`` (flock) for the rest of its life;
* then releases the profile (PID file, lock, host role, socket tickets) and relays its listeners to the next
  gateway (``gateway.restart_listener_relay_seconds``; the API server's port too, for the whole carry), while
  it keeps running only the turns it had claimed;
* each of those turns ends at its own boundary: it is handed off with the carried epoch fence
  (``_epoch(..., carried=True)``: only the carrier, only its own claims) and the next gateway resumes it at
  once; a turn whose model call is the last one completes here and is settled here; an API run finishes here
  on its open HTTP connection. Every frame those turns publish is written to
  ``$HERMES_HOME/.turn-carry/<epoch>.events`` for the next gateway to relay;
* ``gateway.restart_turn_carry_ceiling_seconds`` after the restart, a turn still running is stopped the
  0048 way (``restart_turn_handoff``); then the stop runs as before and the process exits.

The next gateway:

* boots as soon as the profile is released; its startup recovery leaves the carrier's started claims alone
  (``recover_session_inputs(keep_epoch=...)``) while the carrier's lock is held, and its claims never take a
  session whose claim is still started, so it never runs a turn the carrier runs;
* relays the carrier's frames to its own viewers (the hub's socket now talks to it): the turn shows as
  running, its deltas, tool calls and prompts arrive as if it ran here, a prompt it raised is answerable here
  (the answer goes to the carrier), and Stop and steer reach the carrier's turn
  (``$HERMES_HOME/.turn-carry/<epoch>.control``);
* within ``POLL_S`` of a handoff claims the requeued admission and resumes the turn (0131's resume record);
* once the carrier exited (its lock is free) it settles what the carrier left the 0048 way, reattaches the
  processes the carrier handed over late, and drops the carry record.
"""
from __future__ import annotations

import asyncio
import contextlib
import json
import logging
import os
import threading
import time
from pathlib import Path

from agent.phase_cpu import async_phase, enabled as phase_cpu_enabled, phase_function, snapshot as phase_cpu_snapshot
from gateway.phase_cpu_report import log_carry_completion

logger = logging.getLogger(__name__)

LOCK_NAME = ".turn-carry.lock"
RELAY_DIR = ".turn-carry"
# How often the next gateway reads the carrier's frames and its handoffs, and the carrier its controls.
POLL_S = 0.05
# How long the frames of a turn that ended on the carrier are still relayed after its settlement.
ENDING_RELAY_S = 5.0
# The frame the carrier writes once it handed its background processes over during the carry: the next gateway
# reattaches them at once (``_reattach_processes``).
PROCESSES_HANDED = "turn_carry.processes_handed"
# The frame with the background subagents the carrier still runs (``_publish_subagents``): the next gateway lists them
# for their parent chats and forwards a steer or stop of one here (``tools/delegate_tool_carried.py``).
SUBAGENTS = "turn_carry.subagents"
# How often the carrier looks for a change of that roster.
ROSTER_CHECK_S = 0.5
# The frame naming the background units the carrier handed over since its last one (``_announce_handed_units``):
# the next gateway reattaches their processes and resumes them at once, while the carrier still carries the others.
UNITS_HANDED = "turn_carry.units_handed"
# Platforms whose running turns can be carried: their viewers reach the next gateway (LOCAL) or their run
# finishes on its own HTTP connection here (API_SERVER). A turn of any other platform makes the restart fall back
# to restart_turn_handoff_boundary's single handover.
_CARRIED_PLATFORMS = ("local", "api_server")

_released = False


@phase_function("gateway.restart_carry.worker")
def _run_carry_worker(fn, /, *args, **kwargs):
    return fn(*args, **kwargs)


async def _in_carry_worker(fn, /, *args, **kwargs):
    return await asyncio.to_thread(_run_carry_worker, fn, *args, **kwargs)


def released() -> bool:
    """This process released the profile to the next gateway and only carries its in-flight turns: nothing
    of the profile's process-level state (PID file, runtime status, markers) is its to write any more."""
    return _released


def configured(runner) -> bool:
    cfg = getattr(runner, "config", None)
    return bool(getattr(cfg, "restart_turn_handoff", False) and getattr(cfg, "restart_turn_handoff_boundary", False)
                and getattr(cfg, "restart_turn_handoff_per_turn", False))


def enabled(runner) -> bool:
    from gateway import turn_boundary
    return bool(turn_boundary.enabled(runner) and configured(runner))


def ceiling_seconds(runner) -> float:
    try:
        return max(0.0, float(getattr(getattr(runner, "config", None), "restart_turn_carry_ceiling_seconds", 1080.0)))
    except (TypeError, ValueError):
        return 1080.0


def _home_of(store) -> Path:
    return Path(store.scope.profile_dir).resolve()


def lock_path(home) -> Path:
    return Path(home) / LOCK_NAME


def events_path(home, epoch) -> Path:
    return Path(home) / RELAY_DIR / f"{int(epoch)}.events"


def control_path(home, epoch) -> Path:
    return Path(home) / RELAY_DIR / f"{int(epoch)}.control"


@phase_function("gateway.restart_carry.alive")
def carrier_alive(home) -> bool:
    """Whether a carrier holds ``.turn-carry.lock`` in *home* (a flock: it ends with that process)."""
    import fcntl
    path = lock_path(home)
    try:
        fd = os.open(path, os.O_RDONLY)
    except FileNotFoundError:
        return False
    except OSError:
        return True  # unreadable: never treat a live carrier's claims as lost
    try:
        try:
            fcntl.flock(fd, fcntl.LOCK_EX | fcntl.LOCK_NB)
        except BlockingIOError:
            return True
        except OSError:
            return True
        fcntl.flock(fd, fcntl.LOCK_UN)
        return False
    finally:
        os.close(fd)


def live_carrier_pid(home) -> int | None:
    """The pid a live carrier recorded in *home*'s state.db, or None (no carrier, or it exited). The pid is the one
    its own process sees, as on the rows it owns, even when it runs in another pod."""
    if not carrier_alive(home):
        return None
    import sqlite3
    path = Path(home) / "state.db"
    if not path.exists():
        return None
    from persistence.sqlite.authority._runtime import CARRY_KEY
    try:
        conn = sqlite3.connect(f"file:{path}?mode=ro", uri=True, timeout=2.0)
        try:
            row = conn.execute("SELECT value FROM state_meta WHERE key=?", (CARRY_KEY,)).fetchone()
        finally:
            conn.close()
        record = json.loads(row[0]) if row is not None else None
    except (sqlite3.Error, TypeError, ValueError):
        return None
    pid = record.get("pid") if isinstance(record, dict) else None
    return pid if type(pid) is int else None


def defers_delegations(runner, home) -> bool:
    """At startup: whether the handed-off background subagents wait for the carrier's process handoff instead of
    being adopted now. The carrier hands its subagents over at the restart but its background processes only once
    no carried turn is in a tool round (a carried foreground command keeps the device's connection); a subagent
    adopted before that finds no record of the process it waits on and ends as if it were lost. The watch adopts
    them right after it reattached the processes (``PROCESSES_HANDED``), or once the carrier exited."""
    return configured(runner) and carrier_alive(home)


# The successor resumes the carrier's subagents this long after its watch began (it serves by then): every hub
# client reconnects and re-reads its sessions in the first seconds, and resuming a dozen subagents in the same
# second doubled the new gateway's CPU. What the carrier hands over earlier is adopted together then.
ADOPT_SETTLE_S = 8.0


def _adoption_due(remote, now: float) -> bool:
    started = getattr(remote, "watch_started", None)
    return started is None or now - started >= ADOPT_SETTLE_S


def _adopt_delegations(only=None) -> None:
    """Resume the background units the carrier handed off (only those of *only* when given)."""
    try:
        from tools.delegate_tool_handoff import resume_handed_off_delegations
        resumed = resume_handed_off_delegations() if only is None else resume_handed_off_delegations(only)
    except Exception:
        logger.warning("Could not resume the background delegations the carrier handed off", exc_info=True)
        return
    if resumed:
        logger.info("Resumed %d background delegation(s) handed off by the carrying gateway", resumed)


def live_carry_epoch(store) -> int | None:
    """At startup: the runtime epoch of a carrier that still runs its claims, or None (*store* is the storage
    interface handle)."""
    record = store.runtime.turn_carry_record()
    if not record or type(record.get("epoch")) is not int:
        return None
    return record["epoch"] if carrier_alive(_home_of(store)) else None


# ── the carrier (the gateway that restarts) ──────────────────────────────────────────────────────────────


class _Carry:
    def __init__(self, runner, authority, turns, home):
        self.runner, self.authority, self.home = runner, authority, home
        self.epoch = authority.epoch
        self.turns = {t.admission_id: t for t in turns}
        self.done: set[str] = set()
        self.started = time.monotonic()
        self.events = None
        self.control_offset = 0
        self.lock_fd = None
        self.api_relay = None
        self.api_stop = asyncio.Event()  # set when the API port may close (finish_api_relay)
        self.unready_at = None  # monotonic: the listener relay ended, so this pod's readiness fails from here
        # Set once the background processes went to the next gateway; until then the device connections they and
        # the carried turns' foreground commands use stay open here.
        self.processes_handed = asyncio.Event()
        self.processes_deferred = False
        self.replacement_checks = []
        self.replacement_deadline = 0.0
        self.replacement_monitor: asyncio.Task | None = None
        # Processes relayed to the next gateway before the real handoff (tools/process_registry_relay.py), and
        # whether the next gateway was told to reattach them.
        self.relayed: set[str] = set()
        self.relay_announced = False
        self.relay_checked = 0.0
        # The background subagents carried to their own step boundaries (``_carry_subagents``), while they run.
        self.subagents = None
        # Their roster as last published to the next gateway (``_publish_subagents``), and when it was last read.
        self.roster = None
        self.roster_checked = 0.0
        # The units already named to the next gateway as handed over (``_announce_handed_units``).
        self.units_announced: set[str] = set()


def _platform(turn) -> str:
    source = getattr(turn.live, "source", None)
    platform = getattr(source, "platform", None)
    return str(getattr(platform, "value", platform) or "")


# Why a restart waits before it decides whether it can carry its turns: a turn claimed a moment ago still builds its
# agent (an API request, a message), so it is not among the turns yet. It is carried with them once it has its
# agent; it used to read as a managed worker's turn, and the whole restart fell back to the single handover.
STARTING = "a turn is still starting"
PREVIOUS_CARRIER = "the previous restart is still carrying its turns"
# How long a restart waits for such turns.
STARTING_TURN_WAIT_S = 5.0


def _other_turns(runner, turns) -> tuple[list, list]:
    """``(starting, workers)``: the claimed turns not among *turns*: those whose agent is still being built here,
    and those a managed worker runs."""
    from gateway import turn_handoff
    from gateway.session_authorities import all_authorities
    from gateway.turn_boundary import _in_process
    carried = {t.admission_id for t in turns}
    authorities = {getattr(a, "profile_id", None): a for a in all_authorities(runner)}
    cron = _cron_admissions()
    starting, workers = [], []
    for item in turn_handoff.running_turns(runner):
        if item["admission_id"] in carried or item["admission_id"] in cron:
            continue  # a cron admission running here is carried as a cron run (``_cron_runs``), never "starting"
        authority = authorities.get(item["profile_id"])
        generation, agent = (getattr(authority, "adopted", None) or {}).get(item["session_id"], (None, None))
        if generation == item["generation"] and agent is not None and not _in_process(agent):
            workers.append(item)
        else:
            starting.append(item)
    return starting, workers


def _ineligible(runner, turns) -> str | None:
    """Why this restart cannot carry its turns (it then hands them over the 0131 way), or None."""
    from gateway.session_authorities import all_authorities
    if len(all_authorities(runner)) != 1:
        return "the gateway serves several profiles"
    # The previous carrier holds the lock until it exits, and the lock is how the next gateway tells its claims
    # from lost ones: a second carrier cannot take it. Waiting on it froze the event loop until the shutdown
    # watchdog killed this gateway, and the turn it had just resumed was lost. These turns hand over the 0131 way.
    from gateway.run import get_hermes_home
    if carrier_alive(get_hermes_home()):
        return PREVIOUS_CARRIER
    starting, workers = _other_turns(runner, turns)
    if workers:
        return "a turn runs in a managed worker"
    if starting:
        return STARTING
    # A cron run in this process is carried too (``_cron_runs``): it runs to its end here, as before the release,
    # while the next gateway serves everything else. Falling back to the single handover for it held every new turn
    # of the profile until the stop's cron drain had waited for the run and then interrupted it.
    for turn in turns:
        if _platform(turn) not in _CARRIED_PLATFORMS:
            return f"a turn runs on {_platform(turn) or 'an unknown platform'}"
    # A turn with no canonical session (``_outside_runs``) is not a reason to fall back: the fallback hands turns over
    # at their boundaries and cannot reach it, so the stop drained for its whole budget before it released the profile.
    return None


def _outside_runs(runner, turns=()) -> list[tuple[str, object]]:
    """``(key, agent)`` of the turns this process runs that no canonical session carries: a chat whose session the
    authority does not hold live (its agent was never adopted), so no boundary can hand it over. It runs on to its end
    here, like a cron run, while the next gateway serves everything else."""
    from gateway.run import _AGENT_PENDING_SENTINEL
    carried = {id(t.agent) for t in turns}
    items = getattr(runner, "_running_agent_items", None)
    return [(key, agent) for key, agent in (items() if callable(items) else [])
            if agent is not None and agent is not _AGENT_PENDING_SENTINEL and id(agent) not in carried]


async def carry_restart(runner) -> bool:
    """The restart wait with the key: release the profile now and carry the running turns to their own
    boundaries. False when this restart cannot carry them (the caller falls back to 0131)."""
    if not phase_cpu_enabled():
        return await _carry_restart(runner)
    started, previous = time.monotonic(), phase_cpu_snapshot()
    try:
        return await async_phase("gateway.restart_carry", _carry_restart(runner))
    finally:
        if released():
            log_carry_completion(previous, started)


async def _carry_restart(runner) -> bool:
    from gateway import turn_boundary
    from gateway.session_authorities import all_authorities
    from agent import turn_boundary_handoff as boundary
    deadline = time.monotonic() + STARTING_TURN_WAIT_S
    while True:
        turns = turn_boundary._turns(runner)
        reason = _ineligible(runner, turns)
        if reason != STARTING or time.monotonic() >= deadline:
            break
        await asyncio.sleep(POLL_S)  # it has its agent within moments; nothing else waits on this
    if reason is not None:
        logger.info("Restart: turns not carried (%s); handing them over at their boundaries first "
                    "(gateway.restart_turn_handoff_per_turn)", reason)
        return False
    authority = all_authorities(runner)[0]
    from gateway.run import get_hermes_home
    outside = _outside_runs(runner, turns)
    if outside:
        logger.info("Restart: %d turn(s) outside a canonical session run on here to their ends: %s", len(outside),
                    ", ".join(f"{key} ({type(agent).__name__})" for key, agent in outside))
    carry = _Carry(runner, authority, turns, get_hermes_home())
    runner._turn_carry = carry
    global _carrying
    _carrying = True  # API requests wait for the release, then go to the next gateway (api_forward_middleware)
    for turn in turns:
        if _platform(turn) != "api_server":  # an API turn finishes here, on its own HTTP connection
            boundary.request(turn.agent)
    for turn in turns:
        if turn_boundary._parked_prompts(turn):
            try:
                await turn_boundary._withdraw(turn)
            except Exception:
                logger.warning("Could not hand off the parked turn of %s", turn.session_id, exc_info=True)
    from gateway.drain_control import begin_restart_drain
    begin_restart_drain(runner)
    # A foreground tool call of a carried turn runs on to its end here (terminal.auto_background_seconds still
    # applies), so its result is the real one. Background processes go to the next gateway once no carried turn is
    # in a tool round (``_hand_off_processes_when_idle``): a device command and the next gateway cannot share one
    # device connection, and the process handoff ends it.
    try:
        # Commit the ownership fence before mutating the delegation ledger or closing
        # device legs. A busy writer can refuse this write; until it succeeds the old
        # gateway is still the only one that can serve a reconnect.
        await _record(carry)
        await _hand_off_background(runner)
        await _stop_cron(runner)
        await _disconnect_messaging(runner)
        _mirror(carry)
        carry.replacement_checks = _replacement_checks(runner)
        await _hand_off_processes_when_idle(carry)
        await _release(carry)
        await _carry_turns(carry)
    finally:
        _carrying = False
        if carry.replacement_monitor is not None and not carry.replacement_monitor.done():
            carry.replacement_monitor.cancel()
            await asyncio.wait({carry.replacement_monitor})
        if not _released:
            # Bootstrap still holds the profile. The fallback stop is not a carrier:
            # the successor must not wait for a relay that will never start.
            runner._turn_carry = None
            try:
                if carry.events is not None:
                    for turn in carry.turns.values():
                        stream = turn.live.event_stream
                        with stream.lock:
                            stream.mirror = None
                    carry.events.close()
            finally:
                if carry.lock_fd is not None:
                    os.close(carry.lock_fd)
                    carry.lock_fd = None
    return True


def _cron_admissions() -> frozenset[str]:
    """The cron admissions an agent cron job runs in this process (``session_cron.execute``): a scheduled fire or a
    manual ``cronjob(action='run')`` of an agent job is a claimed turn of its own cron session whose agent the
    authority never adopts. 0144 counted only the scheduler's in-flight jobs, so such a claim read as a turn still
    starting, and the restart fell back to the single handover: the stop's cron drain held the profile, then
    interrupted the run and its result was discarded as stale."""
    try:
        from gateway.session_cron import running_admissions
        return running_admissions()
    except Exception:
        return frozenset()


def _cron_runs(runner) -> int:
    """The cron runs in this process (a restart-safe external worker outlives it and is not counted)."""
    try:
        jobs = max(0, int(runner._active_cron_job_count()) - int(runner._restart_safe_cron_count()))
    except Exception:
        jobs = 0
    return max(jobs, len(_cron_admissions()))


def _in_tool_round(carry) -> bool:
    """Whether a carried turn still runs a tool call here, or a cron run runs here: its tool calls are not visible
    and it never stops at a boundary, so it holds the device connections (and the process handoff that closes them)
    until it ends. The device plugin serves the next gateway over them meanwhile."""
    if _cron_runs(carry.runner) or subagents_carried(carry) or _outside_runs(carry.runner, carry.turns.values()):
        return True
    return any(aid not in carry.done and getattr(t.agent, "_executing_tools", False) for aid, t in carry.turns.items())


def subagents_carried(carry) -> bool:
    """Whether background subagents still run here on to their step boundaries (``_carry_subagents``). Until they
    stopped, nothing tells the next gateway to adopt them (``PROCESSES_HANDED``): it would run them a second time."""
    task = getattr(carry, "subagents", None)
    return task is not None and not task.done()


# How often a busy carrier looks for background processes to relay (new ones, or one a tool call stopped waiting on).
RELAY_CHECK_S = 0.5


def relay_dir(home, epoch) -> Path:
    return Path(home) / RELAY_DIR / f"{int(epoch)}.proc"


async def _relay_processes(carry) -> None:
    """While the real handoff waits: every background process no tool call here waits on becomes the next gateway's
    at once, and this gateway only relays its output, exit and kill (``ProcessRelayMixin``)."""
    if time.monotonic() - carry.relay_checked < RELAY_CHECK_S:
        return
    carry.relay_checked = time.monotonic()
    from tools.process_registry_restart_handoff import configured_handoff_backends
    try:
        from tools.process_registry import process_registry
        backends = configured_handoff_backends()
        relayed = await _in_carry_worker(process_registry.relay_to_successor, relay_dir(carry.home, carry.epoch),
                                         str(lock_path(carry.home)), backends) if backends else []
    except Exception:
        logger.warning("Relay of the background processes to the next gateway failed", exc_info=True)
        return
    if relayed:
        carry.relayed.update(relayed)
        carry.relay_announced = False
    _announce_relay(carry)


def _announce_relay(carry) -> None:
    if subagents_carried(carry):
        return  # the frame also has the next gateway adopt the subagents; announced once they stopped here
    if carry.relayed and not carry.relay_announced and carry.events is not None:
        carry.relay_announced = True
        # The next gateway reattaches them (the relay kind) and adopts the subagents that wait on them.
        _write_frame(carry, {"type": PROCESSES_HANDED, "session_id": ""})


REPLACEMENT_GRACE_S = 15.0


def _replacement_checks(runner):
    names = getattr(getattr(runner, "config", None), "restart_wait_plugin_sockets", None) or ()
    if not names:
        return []
    from tools.process_registry import process_registry
    providers = getattr(process_registry, "_reattach_providers", None) or {}
    return [(name, check, getattr(providers[name], 'replacement_counts', None)) for name in names
            if callable(check := getattr(providers.get(name), 'replacements_ready', None))]


def _replacement_status(checks):
    ready, acknowledged = True, {}
    for name, check, counts in checks:
        ready = bool(check()) and ready
        if callable(counts):
            try:
                count, total = counts()
                acknowledged[name] = f'{count:d}/{total:d}'
            except Exception:
                acknowledged[name] = 'unknown'
    return ready, acknowledged


async def _watch_replacements(carry, started: float) -> None:
    acknowledged = {}
    deadline = carry.replacement_deadline
    grace = asyncio.timeout(max(0.0, deadline - time.monotonic()))
    try:
        async with grace:
            while time.monotonic() < deadline:
                ready, acknowledged = await _in_carry_worker(_replacement_status, carry.replacement_checks)
                if ready:
                    break
                await asyncio.sleep(POLL_S)
    except Exception:
        if not grace.expired():
            logger.warning("Could not check replacement device connections", exc_info=True)
            carry.replacement_checks.clear()
            return
    now = time.monotonic()
    for name, _, _ in carry.replacement_checks:
        if acknowledged.get(name) == 'unknown':
            logger.warning("Could not count standby acknowledgments for %s", name)
        logger.info("Restart: standby wait plugin=%s acknowledged=%s grace_expired=%s elapsed_ms=%d",
                    name, acknowledged.get(name, 'unknown'), now >= deadline, (now - started) * 1000)


async def _waiting_for_replacements(carry) -> bool:
    if not carry.replacement_checks:
        return False
    if not _released:
        return True
    monitor = carry.replacement_monitor
    if monitor is None:
        return False
    left = carry.replacement_deadline - time.monotonic()
    if left <= 0:
        await monitor
        return False
    if not monitor.done():
        return True
    grace = asyncio.timeout(left)
    try:
        async with grace:
            return not await _in_carry_worker(lambda: all(check() for _, check, _ in carry.replacement_checks))
    except Exception:
        if not grace.expired():
            logger.warning("Could not check replacement device connections", exc_info=True)
            carry.replacement_checks.clear()
        return False


async def _hand_off_processes_when_idle(carry) -> bool:
    """Hand the background processes (``terminal.process_handoff_backends``) to the next gateway, unless a carried
    turn is in a tool round: its foreground command may run on a device whose one connection the handoff closes.
    Until then each process is relayed to the next gateway (``_relay_processes``). The carry loop retries at each
    poll. True once handed off (or nothing was to hand off)."""
    if carry.processes_handed.is_set():
        return True
    if _in_tool_round(carry) and time.monotonic() < carry.started + ceiling_seconds(carry.runner):
        if not carry.processes_deferred:
            carry.processes_deferred = True
            logger.info("Restart: background processes are relayed to the next gateway and handed over once the "
                        "carried turns' tool calls end (gateway.restart_turn_handoff_per_turn)")
        await _relay_processes(carry)
        return False
    if await _waiting_for_replacements(carry):
        return False
    from gateway.run_shutdown import GatewayShutdownMixin
    try:
        await GatewayShutdownMixin._stop_hand_off_processes(carry.runner)
    except Exception:
        logger.warning("Background process handoff during the carry failed", exc_info=True)
    carry.processes_handed.set()
    if carry.events is not None:
        # The next gateway reattaches what was handed over now instead of once this process exited.
        _write_frame(carry, {"type": PROCESSES_HANDED, "session_id": ""})
    return True


async def _disconnect_messaging(runner) -> None:
    """Platform connections (a bot's polling, its token lock) belong to the next gateway now. The local adapter
    (the carried turns deliver through it) and the API server (its open runs finish here) stay."""
    from gateway.config import Platform
    for platform, adapter in list((getattr(runner, "adapters", None) or {}).items()):
        if platform in (Platform.LOCAL, Platform.API_SERVER):
            continue
        try:
            await runner._bounded_adapter_teardown(adapter, platform)
        except Exception:
            logger.warning("Could not disconnect %s before the carry", platform, exc_info=True)
        runner.adapters.pop(platform, None)


# How long, at most, the carried subagents leave of the carry ceiling for the stop that follows a child that never
# reached its boundary: the yield and its settle (``delegate_tool_handoff.YIELD_SETTLE_SECONDS``) and the record.
SUBAGENT_STOP_RESERVE_S = 60.0


def carries_subagents(runner) -> bool:
    """Whether a restart with no turn running still carries (``carry_restart``): the key is on and background
    subagents run that ``delegation.restart_handoff`` hands to the next gateway. A carry with no turn releases the
    profile at once and only runs the subagents on to their step boundaries here (``_carry_subagents``)."""
    if not enabled(runner):
        return False
    from tools.delegate_tool_config import _get_restart_handoff
    if not _get_restart_handoff():
        return False
    try:
        from tools.async_delegation import active_count
        return active_count() > 0
    except Exception:
        return False


async def _carry_subagents(carry) -> bool:
    """Carry the background subagents like the turns (``delegation.restart_handoff``): each runs on to its next step
    boundary here. Finish started tool rounds; abort uncommitted model requests for replay on the next gateway
    from the stored transcript. Runs alongside the carry; returns once every unit is recorded as handed off.
    False when there is nothing to carry this way."""
    from tools.delegate_tool_config import _get_restart_handoff
    if not getattr(carry.runner, "_restart_requested", False) or not _get_restart_handoff():
        return False
    from tools.async_delegation import hand_off_for_restart
    from tools.delegate_tool_handoff import YIELD_SETTLE_SECONDS
    from gateway.run_shutdown import GatewayShutdownMixin
    boundary_s = max(0.0, ceiling_seconds(carry.runner) - SUBAGENT_STOP_RESERVE_S)
    settle = YIELD_SETTLE_SECONDS + GatewayShutdownMixin._DELEGATION_HANDOFF_SETTLE_S
    marked = threading.Event()

    def run() -> int:
        try:
            return hand_off_for_restart(0.0, settle, boundary_seconds=boundary_s, marked=marked)
        finally:
            marked.set()

    carry.subagents = asyncio.ensure_future(_in_carry_worker(run))
    # The units are handed off in the ledger before the profile is released, as at a stop.
    await asyncio.to_thread(marked.wait, 30.0)
    return True


async def _end_subagent_carry(carry) -> None:
    task = getattr(carry, "subagents", None)
    if task is None:
        return
    try:
        handed = await task
    except Exception:
        logger.warning("Carrying the background subagents failed; the next gateway resumes them from their "
                       "stored transcripts", exc_info=True)
        return
    if handed:
        logger.info("Restart: %d background delegation(s) carried to their step boundaries and handed to the next "
                    "gateway after %.1fs", handed, time.monotonic() - carry.started)


async def _hand_off_background(runner) -> None:
    carry = getattr(runner, "_turn_carry", None)
    if carry is not None:
        try:
            if await _carry_subagents(carry):
                return
        except Exception:
            logger.warning("Carrying the background subagents failed; stopping them now", exc_info=True)
    from gateway.run_shutdown import GatewayShutdownMixin
    ctx = GatewayShutdownMixin._StopContext(deferred_count=lambda: 0)
    ctx.started_at = time.monotonic()
    try:
        await GatewayShutdownMixin._stop_hand_off_delegations(runner, ctx)
    except Exception:
        logger.warning("Subagent handoff before the carry failed", exc_info=True)


async def _stop_cron(runner) -> None:
    stop = getattr(runner, "_cron_stop_event", None)
    if stop is not None:
        stop.set()
    provider = getattr(runner, "_cron_provider", None)
    if provider is not None:
        from gateway.run import _stop_cron_provider
        await _in_carry_worker(_stop_cron_provider, provider)


async def _record(carry) -> None:
    import fcntl
    from gateway.session_persistence import authority_persistence
    path = lock_path(carry.home)
    fd = os.open(path, os.O_RDWR | os.O_CREAT, 0o600)
    # Never blocks the loop: ``_ineligible`` refused the carry while another carrier held it.
    carry.lock_fd = fd
    fcntl.flock(fd, fcntl.LOCK_EX | fcntl.LOCK_NB)  # held until this process exits
    (Path(carry.home) / RELAY_DIR).mkdir(mode=0o700, exist_ok=True)
    for path in (events_path(carry.home, carry.epoch), control_path(carry.home, carry.epoch)):
        os.close(os.open(path, os.O_WRONLY | os.O_CREAT | os.O_TRUNC, 0o600))
    carry.events = os.fdopen(os.open(events_path(carry.home, carry.epoch), os.O_WRONLY | os.O_APPEND | os.O_CREAT, 0o600), "a", encoding="utf-8")
    if carry.processes_handed.is_set():
        # Handed before the release: the next gateway adopts the handed-off subagents once it reads this frame
        # (``defers_delegations``), after the processes they wait on were reattached.
        _write_frame(carry, {"type": PROCESSES_HANDED, "session_id": ""})
        carry.relay_announced = True
    _announce_relay(carry)
    record = {"pid": os.getpid(), "since": time.time(),
              "turns": {aid: {"session_id": t.session_id, "generation": t.generation}
                        for aid, t in carry.turns.items()}}
    await _in_carry_worker(authority_persistence(carry.authority).runtime.begin_turn_carry, epoch=carry.epoch,
                           record=record)


@phase_function("gateway.restart_carry.frame_write")
def _write_frame(carry, params) -> None:
    line = json.dumps(params, ensure_ascii=False, default=str)
    carry.events.write(line + "\n")
    carry.events.flush()


def _mirror(carry) -> None:
    """Every frame of a carried session goes to the events file; the prompts already open go first."""
    for turn in carry.turns.values():
        stream = turn.live.event_stream
        with stream.lock:
            stream.mirror = lambda params, _c=carry: _write_frame(_c, params)
            for _pid, (_route, prompt) in list(turn.live.controls.pending.items()):
                _write_frame(carry, {"type": prompt["kind"] + ".request", "session_id": turn.session_id,
                                     "payload": prompt, "background": _pid in turn.live.controls.background})


@phase_function("gateway.restart_carry.listing_verdicts")
def _carry_listing_verdicts(runner) -> None:
    """Leave the stored listing's row verdicts for the next gateway: the hub re-reads every chat list the moment it
    reconnects, and judging those rows again cold was the takeover's CPU peak. Never stops the release."""
    try:
        from gateway.session_authorities import all_authorities
        from gateway.session_listing import export_listing_memo
        count = export_listing_memo(all_authorities(runner))
        logger.info("Restart: left %d stored-listing verdict(s) for the next gateway", count)
    except Exception:
        logger.debug("Listing verdict export failed", exc_info=True)


async def _release(carry) -> None:
    """Give the profile to the next gateway: PID file, tickets, lock, host role; then the listeners relay."""
    global _released
    runner = carry.runner
    from gateway.run_bootstrap import _export_tickets_for_successor, _listener_relay_target
    from gateway.status import remove_pid_file
    relay_to = _listener_relay_target_for(runner, _listener_relay_target)
    successor = _successor_listener(runner)
    _export_tickets_for_successor(runner)
    _carry_listing_verdicts(runner)
    await _stop_api_listening(runner, carry)
    remove_pid_file()
    from gateway.lifecycle_ledger import mark_handed_over
    mark_handed_over()  # before the lock is free: the next life must not read this running claim as a death
    from gateway.runtime_ownership import process_ownership
    for home in process_ownership.homes:
        process_ownership.release(home)
    _released = True
    released_at = time.monotonic()
    try:
        from gateway import host_rendezvous as hr
        hr.release_role(hr.ROLE_GATEWAY)
    except Exception:
        logger.debug("Host gateway role release failed", exc_info=True)
    logger.info("Restart: profile released to the next gateway; carrying %d running turn(s) to their step "
                "boundaries (gateway.restart_turn_handoff_per_turn)", len(carry.turns))
    if successor is not None and carry.replacement_checks:
        carry.replacement_deadline = min(carry.started + ceiling_seconds(runner), released_at + REPLACEMENT_GRACE_S)
        carry.replacement_monitor = asyncio.create_task(_watch_replacements(carry, released_at))
    _announce_successor(successor)
    from gateway.run_shutdown import GatewayShutdownMixin
    GatewayShutdownMixin._begin_listener_handover(runner)
    if getattr(runner, "_listener_handover", None):
        ctx = GatewayShutdownMixin._StopContext(deferred_count=lambda: 0)
        ctx.started_at = time.monotonic()
        if relay_to is None:
            _ready_probe(runner)
        await GatewayShutdownMixin._stop_end_listener_reads(runner, ctx)
        runner._carry_listener_task = asyncio.ensure_future(runner.stop_handover_listener(relay_to))
        # The listener stops accepting (its health probe too) when its relay window ends, at once without one;
        # the pod is unready from then, while the connections it kept may still run.
        window = float(getattr(getattr(runner, "config", None), "restart_listener_relay_seconds", 0) or 0)
        _mark_unready(carry, time.monotonic() + (window if relay_to is not None else 0.0))
        runner._carry_listener_task.add_done_callback(lambda _t, _c=carry: _mark_unready(_c))


def _successor_listener(runner) -> tuple[str, int] | None:
    """Where the next gateway's listener accepts: the waiting standby's address when it runs in another network
    namespace (the new pod of a rolling update), else this listener's own address, which the next gateway binds once
    this one stops accepting. Read before the release: the standby removes its marker once it took over."""
    try:
        from gateway.listener_relay import successor_target
        from gateway.run import get_hermes_home
        from gateway.run_bootstrap import STANDBY_MARKER, standby_marker_is_fresh
        marker = get_hermes_home() / STANDBY_MARKER
        if standby_marker_is_fresh(marker):
            target = successor_target(marker)
            if target is not None:
                return target
    except Exception:
        logger.debug("No standby listener address", exc_info=True)
    try:
        from gateway.webapp_listener import dial_host
        host, port = runner.session_api.socket.getsockname()[:2]
        return dial_host(host), int(port)
    except Exception:
        return None


def _announce_successor(target) -> None:
    """Tell each reattach provider (the device plugin) where the next gateway listens, so that it can serve the next
    gateway's calls over the connections this carrier keeps (``keeps_socket``) until the processes are handed over:
    a device has one connection, and a turn on the next gateway must not wait for the carried turns to end."""
    if target is None:
        return
    try:
        from tools.process_registry import process_registry
        providers = dict(getattr(process_registry, "_reattach_providers", None) or {})
    except Exception:
        return
    for name, provider in providers.items():
        hook = getattr(provider, "carry_released", None)
        if not callable(hook):
            continue
        try:
            hook(target)
        except Exception:
            logger.warning("Reattach provider %s could not reach the next gateway", name, exc_info=True)


def carrying(runner) -> bool:
    """This gateway carries its turns for the next gateway (from the restart until it exits)."""
    return getattr(runner, "_turn_carry", None) is not None


def keeps_socket(runner, scope) -> bool:
    """A WebSocket of a plugin in ``gateway.restart_wait_plugin_sockets`` (the device plugin's exec legs) stays open
    on the carrier until its background processes were handed over: a carried turn's foreground command, or a
    process not handed over yet, still runs on it."""
    carry = getattr(runner, "_turn_carry", None)
    if carry is None or carry.processes_handed.is_set() or (scope or {}).get("type") != "websocket":
        return False
    names = getattr(getattr(runner, "config", None), "restart_wait_plugin_sockets", None) or ()
    path = str(scope.get("path") or "")
    return any(path.startswith(f"/api/plugins/{name}/") for name in names)


# How long past the relay window a WebSocket the carrier's listener relays may stay open waiting to be idle before it
# is closed anyway (between two frames).
IDLE_CLOSE_MAX_S = 120.0


def listener_keep(runner):
    """``(keep_until, idle_until)`` for the carrier's listener stop: an awaitable that completes once the background
    processes were handed over (None when they were), and the loop time up to which a relayed WebSocket waits to be
    idle before its close. ``(None, None)`` outside a carry."""
    carry = getattr(runner, "_turn_carry", None)
    if carry is None or not _released:
        return None, None
    left = max(0.0, carry.started + ceiling_seconds(runner) - time.monotonic())
    api = getattr(getattr(runner, "session_api", None), "api", None)

    def kept_open() -> bool:
        from gateway.run_api import KEPT_SCOPE_KEY
        return any((scope.get(KEPT_SCOPE_KEY) is not None and scope[KEPT_SCOPE_KEY].is_set())
                   for scope in list((getattr(api, "scopes", None) or {}).values()))

    async def kept():
        deadline = time.monotonic() + left
        try:
            await asyncio.wait_for(carry.processes_handed.wait(), left)
        except TimeoutError:
            pass
        # The kept sockets end once the next gateway is ready and they are idle; the listener serves them until then.
        while kept_open() and time.monotonic() < deadline:
            await asyncio.sleep(POLL_S)
    keep = asyncio.ensure_future(kept())
    window = float(getattr(getattr(runner, "config", None), "restart_listener_relay_seconds", 0) or 0)
    return keep, asyncio.get_running_loop().time() + min(left, window + IDLE_CLOSE_MAX_S)


def _ready_probe(runner) -> None:
    """Same network namespace (no relay): the next gateway binds this listener's own address; the close gate of the
    kept sockets waits for it to answer ready there."""
    handle = getattr(runner, "session_api", None)
    api = getattr(handle, "api", None)
    if api is None or getattr(api, "ready_probe", None) is not None:
        return
    try:
        host, port = handle.socket.getsockname()[:2]
        from gateway.webapp_listener import dial_host
        api.ready_probe = (dial_host(host), int(port))
    except Exception:
        logger.debug("No address to probe the next gateway at", exc_info=True)


def _listener_relay_target_for(runner, read):
    try:
        if not getattr(runner, "_listener_handover", None):
            from gateway.run_shutdown import GatewayShutdownMixin
            GatewayShutdownMixin._begin_listener_handover(runner)
        return read(runner)
    except Exception:
        logger.debug("No listener relay target", exc_info=True)
        return None


async def _stop_api_listening(runner, carry) -> None:
    """The API server stops accepting here; the requests and runs already open finish on their own connections,
    and every new request (a new connection, or one more request on a kept-alive connection) goes to the next
    gateway's API server (``api_forward_middleware``). When the next gateway runs in another network namespace
    (the new pod of a rolling update) the port keeps accepting and relays new connections to it, so a client the
    Service still routes here is served there; on the same host the next gateway binds the port itself."""
    import socket
    global _api_target
    from gateway.config import Platform
    adapter = (getattr(runner, "adapters", None) or {}).get(Platform.API_SERVER)
    site = getattr(adapter, "_site", None)
    if site is None:
        return
    port = int(getattr(adapter, "_port", 0) or 0)
    successor = None
    try:
        from gateway.listener_relay import successor_api_target, successor_target
        from gateway.run import get_hermes_home
        from gateway.run_bootstrap import STANDBY_MARKER
        marker = get_hermes_home() / STANDBY_MARKER
        # The API port the standby opened (its pod's address), else its listener's address with this API port.
        successor = successor_api_target(marker)
        if successor is None:
            listener = successor_target(marker)
            successor = (listener[0], port) if listener is not None else None
    except Exception:
        logger.debug("No API relay target", exc_info=True)
    if port:
        host = getattr(adapter, "_host", None) or "127.0.0.1"
        _api_target = successor if successor is not None else (
            "127.0.0.1" if host in ("0.0.0.0", "", "::") else host, port)
    sock = None
    if successor is not None and port:
        try:
            listening = list(getattr(getattr(site, "_server", None), "sockets", None) or ())
            if listening:
                sock = socket.socket(fileno=os.dup(listening[0].fileno()))
        except Exception:
            logger.debug("API listener could not be kept for the relay", exc_info=True)
            sock = None
    try:
        await site.stop()
        adapter._site = None
    except Exception:
        logger.warning("API server did not stop accepting before the carry", exc_info=True)
    if sock is not None:
        from gateway.listener_relay import relay_api_listener
        sock.setblocking(False)
        carry.api_relay = asyncio.ensure_future(relay_api_listener(
            sock, _api_target, carry.api_stop, connect_timeout=API_FORWARD_CONNECT_S, drain_seconds=API_DRAIN_S))
        logger.info("API port relays new connections to the next gateway at %s:%d", *_api_target)


_api_target: tuple[str, int] | None = None
# Set when the carry begins: from then on new API requests are the next gateway's, so one that arrives before the
# release waits for it (at most API_RELEASE_WAIT_S) instead of the 503 draining answer.
_carrying = False
API_RELEASE_WAIT_S = 30.0
# How long a forwarded API request waits for the next gateway's API server to listen.
API_FORWARD_CONNECT_S = 30.0
# The API port closes this long after the listener relay ended (the pod's readiness fails from there): two failed
# probes a second apart and the endpoint update, with room to spare (finish_api_relay).
API_ENDPOINTS_MARGIN_S = 10.0
# Then each relayed request in flight gets up to this long to finish (the relay timeouts are 30 s).
API_DRAIN_S = 30.0
_HOP_HEADERS = frozenset({"connection", "keep-alive", "proxy-authenticate", "proxy-authorization", "te", "trailers",
                          "transfer-encoding", "upgrade", "host", "content-length"})


def _local_run(request) -> bool:
    """A request about a run this carrier still runs (its events, status or stop) stays here."""
    parts = request.path.strip("/").split("/")
    if len(parts) >= 3 and parts[0] == "v1" and parts[1] == "runs":
        from gateway.config import Platform
        from gateway.run import _gateway_runner_ref
        runner = _gateway_runner_ref()
        adapter = (getattr(runner, "adapters", None) or {}).get(Platform.API_SERVER) if runner else None
        statuses = getattr(adapter, "_run_statuses", None) or {}
        return parts[2] in statuses
    return False


async def _forward(request, target):
    import aiohttp
    from aiohttp import web
    url = f"http://{target[0]}:{target[1]}{request.rel_url}"
    headers = {k: v for k, v in request.headers.items() if k.lower() not in _HOP_HEADERS}
    body = await request.read()
    loop = asyncio.get_running_loop()
    deadline = loop.time() + API_FORWARD_CONNECT_S
    session = aiohttp.ClientSession(timeout=aiohttp.ClientTimeout(total=None, sock_connect=2))
    try:
        while True:
            try:
                upstream = await session.request(request.method, url, headers=headers, data=body,
                                                 allow_redirects=False)
                break
            except aiohttp.ClientConnectorError:
                if loop.time() >= deadline:
                    raise
                await asyncio.sleep(0.1)
        async with upstream:
            response = web.StreamResponse(status=upstream.status, reason=upstream.reason)
            for key, value in upstream.headers.items():
                if key.lower() not in _HOP_HEADERS:
                    response.headers.add(key, value)
            await response.prepare(request)
            async for chunk in upstream.content.iter_any():
                await response.write(chunk)
            await response.write_eof()
            return response
    finally:
        await session.close()


def api_forward_middleware():
    """``gateway.restart_turn_handoff_per_turn``: on a carrier, every API request but those about its own open
    runs is served by the next gateway, so API clients succeed throughout the restart (a kept-alive connection
    to the old gateway included)."""
    from aiohttp import web

    @web.middleware
    async def forward(request, handler):
        if _carrying and not _released and not _local_run(request):
            loop = asyncio.get_running_loop()
            deadline = loop.time() + API_RELEASE_WAIT_S
            while _carrying and not _released and loop.time() < deadline:
                await asyncio.sleep(POLL_S)
        target = _api_target
        if not _released or target is None or _local_run(request):
            return await handler(request)
        try:
            return await _forward(request, target)
        except Exception:
            logger.warning("Could not forward an API request to the next gateway", exc_info=True)
            return await handler(request)
    return forward


def _api_live(runner) -> int:
    try:
        return int(runner._active_api_run_count())
    except Exception:
        return 0


async def _carry_turns(carry) -> None:
    """Run until every carried turn handed off or ended (and every open API run finished), or the ceiling."""
    from agent import turn_boundary_handoff as boundary
    from gateway import turn_boundary
    from gateway.session_authority import admission_row
    from gateway.session_persistence import authority_persistence
    runner = carry.runner
    deadline = carry.started + ceiling_seconds(runner)
    last_log = 0.0
    while True:
        await async_phase("gateway.restart_carry.controls", _apply_controls(carry))
        await _announce_handed_units(carry)
        _publish_subagents(carry)
        handed_processes = await _hand_off_processes_when_idle(carry)
        # Admission is sealed. No need to walk the entire session registry
        # while only background handoffs remain.
        remaining = carry.turns.keys() - carry.done
        for turn in turn_boundary._turns(runner) if remaining else ():
            if turn.admission_id in remaining and turn_boundary._parked_prompts(turn):
                try:
                    await turn_boundary._withdraw(turn)
                except Exception:
                    logger.warning("Could not hand off the parked turn of %s", turn.session_id, exc_info=True)
        for aid in remaining:
            row = admission_row(await _in_carry_worker(
                authority_persistence(carry.authority).admissions.get, admission_id=aid))
            if row is None or row["status"] != "started" or row["owner_epoch"] != carry.epoch:
                carry.done.add(aid)
                # Queued for the next gateway, or already claimed there (it picks a handoff up within a poll).
                handed = row is not None and (row["status"] == "queued" or (
                    row["status"] == "started" and row["owner_epoch"] != carry.epoch))
                logger.info("Carried turn of %s %s after %.1fs", carry.turns[aid].session_id,
                            "handed over" if handed else "ended", time.monotonic() - carry.started)
                if handed:
                    _end_kept_sockets(runner)  # its viewers get the resumed turn's frames from the next gateway
        left = set(carry.turns) - carry.done
        api = _api_live(runner)
        cron = _cron_runs(runner)
        subagents = subagents_carried(carry)
        outside = len(_outside_runs(runner, carry.turns.values()))
        now = time.monotonic()
        foreground = bool(left or api or cron or outside)
        if not foreground and not subagents:
            if handed_processes is False and now < deadline:
                await asyncio.sleep(POLL_S)
                continue
            break
        if now >= deadline or now - last_log >= 30.0:
            from tools.async_delegation import pending_handoff_count
            pending = (f"{len(left)} turn(s), {api} API run(s), {cron} cron run(s), {outside} outside run(s), "
                       f"{int(subagents)} subagent handoff task(s) "
                       f"({pending_handoff_count() if subagents else 0} pending delegation(s))")
            if now >= deadline:
                logger.warning("Restart: %s still running at the ceiling of %.0fs; stopping them "
                               "(gateway.restart_turn_carry_ceiling_seconds)", pending, ceiling_seconds(runner))
                for aid in left:
                    boundary.cancel(carry.turns[aid].agent)
                break
            logger.info("Restart: carrying %s", pending)
            last_log = now
        if not foreground:
            # Wake immediately on handoff completion. Otherwise service controls,
            # roster changes and process relays at the background relay cadence.
            await asyncio.wait({carry.subagents}, timeout=min(RELAY_CHECK_S, deadline - now))
        else:
            await asyncio.sleep(POLL_S)
    carry.done.update(carry.turns)
    if not subagents_carried(carry):
        await _end_subagent_carry(carry)
    carry.roster_checked = 0.0
    _publish_subagents(carry)
    await _hand_off_processes_when_idle(carry)
    _end_kept_sockets(runner, now=True)
    # The listeners relay to the next gateway for their window (gateway.restart_listener_relay_seconds), so a
    # client routed here before the new pod is ready still reaches it; the API port relays as long.
    listener = getattr(runner, "_carry_listener_task", None)
    if listener is not None:
        if not listener.done():
            logger.info("Restart: carry ended; waiting for 1 listener relay task")
        try:
            await listener
        except Exception:
            logger.debug("Listener relay ended with an error", exc_info=True)
    # The API port relays on through the stop, up to the end of the process (finish_api_relay).
    _mark_unready(carry)


def _mark_unready(carry, at: float | None = None) -> None:
    """From *at* (monotonic, default now) on, this pod's readiness probe fails: the earliest time given wins."""
    at = time.monotonic() if at is None else at
    if carry.unready_at is None or at < carry.unready_at:
        carry.unready_at = at


async def finish_api_relay(runner) -> None:
    """The last step of a carrier's process (``gateway.restart_turn_handoff_per_turn``): close the API port that
    relays to the next gateway and let the requests in flight on it finish (``listener_relay.relay_api_listener``).

    Not before :data:`API_ENDPOINTS_MARGIN_S` past the moment the listener stopped accepting (the end of its relay
    window): the pod's readiness probe on the listener fails from then, and a load balancer (the Service) stops
    sending it new connections only a probe period or two and an endpoint update later. Clients in this process's
    container (a tool's ``curl``, a ``kubectl exec``) reach the port up to here and end with it; where the gateway
    is the pod's sidecar, the other containers stopped before it exits, so no client in the pod outlives the port."""
    carry = getattr(runner, "_turn_carry", None)
    relay = getattr(carry, "api_relay", None)
    if not isinstance(relay, asyncio.Future):
        return
    carry.api_relay = None
    if not relay.done():
        since = carry.unready_at if carry.unready_at is not None else time.monotonic()
        wait = since + API_ENDPOINTS_MARGIN_S - time.monotonic()
        if wait > 0:
            logger.info("API port relays %.0fs more before it closes (the Service may still route here)", wait)
            await asyncio.sleep(wait)
        carry.api_stop.set()
    try:
        relayed, unrelayed = await asyncio.wait_for(asyncio.shield(relay), API_DRAIN_S + 5.0)
        logger.info("API port closed: it relayed %d connection(s) to the next gateway (%d not reached)",
                    relayed, unrelayed)
    except Exception:
        relay.cancel()
        await asyncio.gather(relay, return_exceptions=True)
        logger.debug("API relay ended with an error", exc_info=True)


def _end_kept_sockets(runner, now: bool = False) -> None:
    """End the Webapp sockets kept past the seal (``run_api.GatewayAPI.keep_until_idle``): once the next gateway is
    ready, or *now* (the carry is over; their close frames still wait for the next gateway to be ready)."""
    api = getattr(getattr(runner, "session_api", None), "api", None)
    try:
        if now and hasattr(api, "end_kept_now"):
            api.end_kept_now()
        elif hasattr(api, "end_kept"):
            api.end_kept()
    except Exception:
        logger.debug("Could not end the kept sockets", exc_info=True)


async def _apply_controls(carry) -> None:
    """Stop, steer and prompt answers the next gateway forwarded for a carried turn."""
    path = control_path(carry.home, carry.epoch)
    try:
        with os.fdopen(os.open(path, os.O_RDONLY), encoding="utf-8") as fh:
            fh.seek(carry.control_offset)
            chunk = fh.read()
    except OSError:
        return
    if not chunk:
        return
    complete = chunk[:chunk.rfind("\n") + 1]
    carry.control_offset += len(complete.encode("utf-8"))
    for line in complete.splitlines():
        try:
            op = json.loads(line)
            _apply(carry, op)
        except Exception:
            logger.warning("Could not apply a forwarded control", exc_info=True)


def _carried_turn(carry, session_id, generation=None):
    for turn in carry.turns.values():
        if turn.session_id == session_id and (generation is None or turn.generation == generation):
            return turn
    return None


async def _announce_handed_units(carry) -> None:
    """Name the background units that reached their step boundaries and were handed over since the last frame, once
    the processes their subagents wait on were relayed to the next gateway: it resumes each of them at once. It
    used to resume handed-over units only when the carrier had handed over every unit (``PROCESSES_HANDED``), so a
    subagent that reached its boundary at once (one waiting on its process) sat in neither gateway for the carry."""
    if getattr(carry, "events", None) is None:
        return
    from tools.async_delegation import handed_off_units
    handed = handed_off_units() - carry.units_announced
    if not handed:
        return
    carry.relay_checked = 0.0
    await _relay_processes(carry)  # what the stopped subagents wait on is the next gateway's first
    carry.units_announced |= handed
    _write_frame(carry, {"type": UNITS_HANDED, "session_id": "", "delegation_ids": sorted(handed)})


def _publish_subagents(carry) -> None:
    """Tell the next gateway which background subagents still run here, with their status, whenever that changes:
    their parent chats run there, and without it they listed no running subagent and spawned the work again."""
    if getattr(carry, "events", None) is None or time.monotonic() - carry.roster_checked < ROSTER_CHECK_S:
        return
    carry.roster_checked = time.monotonic()
    from tools.delegate_tool_carried import snapshot
    rows = snapshot()
    if rows != carry.roster:
        carry.roster = rows
        _write_frame(carry, {"type": SUBAGENTS, "session_id": "", "subagents": rows})


def _apply(carry, op) -> None:
    if op.get("op") in ("subagent_steer", "subagent_stop"):
        from tools.delegate_tool_carried import apply
        apply(op)  # a background subagent this gateway still carries
        return
    turn = _carried_turn(carry, op.get("session_id"))
    if turn is None:
        return
    kind = op.get("op")
    if kind == "interrupt" and op.get("generation") == turn.generation:
        from agent.interrupt_compat import request_hard_interrupt
        from agent import turn_boundary_handoff as boundary
        boundary.cancel(turn.agent)  # a Stop ends the turn here; it is not handed over
        request_hard_interrupt(turn.agent)
    elif kind in ("steer", "redirect") and op.get("generation") == turn.generation:
        method = getattr(turn.agent, kind, None)
        if callable(method) and kind == "steer":
            from agent.authorship import UNATTRIBUTED, call_steer, injected, normalize
            call_steer(method, str(op.get("text") or ""), normalize(op.get("authorship")) or injected(UNATTRIBUTED))
        elif callable(method):
            method(str(op.get("text") or ""))
    elif kind == "respond":
        field = "answer" if op.get("kind") == "clarify" else "choice"
        turn.live.controls.respond(turn.session_id, turn.generation, op.get("prompt_id"),
                                   {field: op.get("value")}, kind=op.get("kind") or "approval",
                                   prune_generation=turn.generation)


# ── the next gateway ─────────────────────────────────────────────────────────────────────────────────────


class _Remote:
    """The next gateway's view of a carrier: its turns, the frames read so far and the controls it sends."""

    def __init__(self, runner, authority, record, home):
        self.runner, self.authority, self.home = runner, authority, home
        self.epoch = record["epoch"]
        self.turns = {aid: dict(t) for aid, t in (record.get("turns") or {}).items()}
        self.offset = 0
        self.pending = b""
        self.open = {aid for aid in self.turns}
        # A turn that ended on the carrier: its last frames (the reply's message.complete is published right
        # after the settlement commits) are still relayed for a moment.
        self.ending: dict[str, float] = {}
        self.prompts: dict[str, set] = {}
        self.reattach = False
        # Units the carrier handed over during the carry, to resume here now (``UNITS_HANDED``).
        self.units: set[str] = set()

    def session_turn(self, session_id, *, ending=False):
        for aid in (*self.open, *(self.ending if ending else ())):
            if self.turns[aid]["session_id"] == session_id:
                return aid, self.turns[aid]
        return None, None

    @phase_function("gateway.restart_carry.control_write")
    def send(self, op: dict) -> None:
        line = json.dumps(op, ensure_ascii=False, default=str) + "\n"
        fd = os.open(control_path(self.home, self.epoch), os.O_WRONLY | os.O_APPEND | os.O_CREAT, 0o600)
        try:
            os.write(fd, line.encode("utf-8"))
        finally:
            os.close(fd)


def runner_of(remote: _Remote):
    return remote.runner


def _remote(authority) -> _Remote | None:
    return getattr(authority, "_turn_carrier", None)


def start_watch(runner) -> bool:
    """After the startup recovery: watch a live carrier's turns (no-op without one). True when watching."""
    from gateway.session_authorities import serving_authorities
    from gateway.session_persistence import authority_persistence
    if not configured(runner):
        return False
    for authority in serving_authorities(runner):
        store = authority_persistence(authority)
        record = store.runtime.turn_carry_record()
        home = _home_of(store)
        if not record or type(record.get("epoch")) is not int or record["epoch"] == authority.epoch:
            continue
        remote = _Remote(runner, authority, record, home)
        authority._turn_carrier = remote
        task = asyncio.ensure_future(_watch(remote))
        retain = getattr(runner, "_retain_background_task", None)
        if callable(retain):
            retain(task)
        logger.info("Carrying gateway (epoch %d) still runs %d turn(s); relaying them here "
                    "(gateway.restart_turn_handoff_per_turn)", remote.epoch, len(remote.open))
        return True
    return False


async def _watch(remote: _Remote) -> None:
    loop = asyncio.get_running_loop()
    remote.watch_started = loop.time()
    adopt_all, pending = False, set()
    try:
        for aid in list(remote.open):
            _live(remote.authority, remote.turns[aid]["session_id"])
        while True:
            await _relay_frames(remote)
            if remote.reattach:
                remote.reattach = False
                await _reattach_processes(runner_of(remote))
                adopt_all = True  # the processes they wait on are here now
            if remote.units:
                pending |= remote.units
                remote.units = set()
                await _reattach_processes(runner_of(remote))  # relayed before the frame was written
            if (adopt_all or pending) and _adoption_due(remote, loop.time()):
                if adopt_all:
                    adopt_all, pending = False, set()
                    await _in_carry_worker(_adopt_delegations)
                else:
                    units, pending = pending, set()
                    await _in_carry_worker(_adopt_delegations, units)
            await _pick_up(remote)
            if not await asyncio.to_thread(carrier_alive, remote.home):
                await _relay_frames(remote)
                await _pick_up(remote)
                await _finish(remote)
                return
            await asyncio.sleep(POLL_S)
    except asyncio.CancelledError:
        raise
    except Exception:
        logger.exception("Relay of the carrying gateway's turns failed")


def _live(authority, session_id):
    live = (getattr(authority, "sessions", None) or {}).get(session_id)
    if live is not None:
        return live
    try:
        from gateway.session_local_recovery import restore_local_session
        restore_local_session(authority, session_id)
    except Exception:
        logger.debug("Carried session %s not restored here yet", session_id, exc_info=True)
    return (getattr(authority, "sessions", None) or {}).get(session_id)


@phase_function("gateway.restart_carry.read")
def _read_from(path, offset: int) -> bytes:
    with open(path, "rb") as fh:
        fh.seek(offset)
        return fh.read()


async def _relay_frames(remote: _Remote) -> None:
    await async_phase("gateway.restart_carry.relay", _relay_frames_inner(remote))


async def _relay_frames_inner(remote: _Remote) -> None:
    path = events_path(remote.home, remote.epoch)
    try:
        chunk = await asyncio.to_thread(_read_from, path, remote.offset)
    except OSError:
        return
    if not chunk:
        return
    data = remote.pending + chunk
    remote.offset += len(chunk)
    cut = data.rfind(b"\n") + 1
    remote.pending = data[cut:]
    for line in data[:cut].splitlines():
        try:
            params = json.loads(line)
        except ValueError:
            continue
        if params.get("type") == PROCESSES_HANDED:
            remote.reattach = True  # _watch reattaches them now
            continue
        if params.get("type") == SUBAGENTS:
            _mirror_subagents(remote, params.get("subagents"))
            continue
        if params.get("type") == UNITS_HANDED:
            remote.units.update(i for i in params.get("delegation_ids") or () if isinstance(i, str))
            continue
        try:
            if params.get("type") == "session.info":
                from gateway.session_contract import SessionRef
                authority = remote.authority
                sid = params.get("session_id")
                if remote.session_turn(sid, ending=True)[1] is not None and _live(authority, sid) is not None:
                    await authority.publish_pending(SessionRef(authority.profile_id, sid))
            else:
                _relay_one(remote, params)
        except Exception:
            logger.debug("Could not relay a carried frame", exc_info=True)


def _mirror_subagents(remote: _Remote, rows) -> None:
    from gateway.session_persistence import authority_persistence
    from tools.delegate_tool_carried import sync
    sync(str(remote.epoch), rows if isinstance(rows, list) else [], remote.send, authority_persistence(remote.authority))


def _relay_one(remote: _Remote, params: dict) -> None:
    authority = remote.authority
    session_id = params.get("session_id")
    event_type = params.get("type")
    payload = params.get("payload") if isinstance(params.get("payload"), dict) else {}
    aid, turn = remote.session_turn(session_id, ending=True)
    if turn is None:
        return
    running = aid in remote.open
    live = _live(authority, session_id)
    if live is None:
        return
    generation = turn["generation"]
    stream, controls = live.event_stream, live.controls
    # A frame the carrier published first names it (``carried_from``): a client that moved its socket from the carrier
    # drops the ones it got there. A session.info is this gateway's own pending list, not the carrier's frame.
    origin = None
    if isinstance(params.get("replay_epoch"), str) and type(params.get("seq")) is int:
        origin = {"replay_epoch": params["replay_epoch"], "seq": params["seq"]}
    with stream.lock:
        stream.origin = origin
        try:
            if event_type in ("approval.request", "clarify.request"):
                pid = payload.get("prompt_id")
                if not pid:
                    return
                if _listed_here(controls, remote, session_id, pid):
                    # A prompt the carrier handed over with its turn (0131's withdraw) and mirrored before the
                    # release: this gateway lists it itself (``turn_boundary.show_record``) and the resumed call
                    # waits on it here. Taking it over would forward answers to a carrier that no longer runs the
                    # turn, and the turn's pick-up (``_clear_remote``) would then drop the card altogether.
                    return
                controls.pending[pid] = (None, dict(payload))
                controls.background.add(pid)  # answerable whatever generation this gateway reads as running
                controls.remote_responders[pid] = _forward_answer(remote, session_id, generation)
                remote.prompts.setdefault(session_id, set()).add(pid)
                if hasattr(controls, "announce"):
                    controls.announce(session_id, dict(payload), event_type)
                else:
                    stream.publish(session_id, payload, event_type=event_type)
                return
            if event_type in ("approval.settled", "clarify.settled"):
                pid = payload.get("prompt_id")
                if _listed_here(controls, remote, session_id, pid):
                    return  # the carrier's copy of a prompt this gateway answers: its card stays
                if pid in controls.pending and pid in controls.remote_responders:
                    controls.pending.pop(pid, None)
                    controls.background.discard(pid)
                    controls.remote_responders.pop(pid, None)
                remote.prompts.get(session_id, set()).discard(pid)
                getattr(controls, "announced", {}).pop(pid, None)
                stream.publish(session_id, payload, event_type=event_type)
                return
            execution = {k: params[k] for k in ("authority_epoch", "execution_generation", "admission_id") if k in params}
            if execution:
                # Served by this gateway now: its viewers check frames against the epoch they attached under.
                execution["authority_epoch"] = authority.epoch
            if running and execution.get("execution_generation") == generation and execution.get("admission_id") == aid:
                stream.execution = execution
                stream.note_progress(generation, event_type, payload)
                stream.publish(session_id, payload, event_type=event_type, execution=execution)
                stream.note_reply(generation, event_type, payload)
                stream.note_turn(generation, event_type, payload)
            else:
                stream.publish(session_id, payload, event_type=event_type, execution=execution or None)
        finally:
            stream.origin = None


def _listed_here(controls, remote, session_id, prompt_id) -> bool:
    """Whether this gateway answers *prompt_id* itself: it lists the prompt with its own waiter (not a relayed copy),
    or the prompt is one a restart handed over to this process (``tools.prompt_handoff``)."""
    entry = controls.pending.get(prompt_id)
    if entry is not None and prompt_id not in controls.remote_responders:
        return True  # a waiter here lists it (a resumed call re-raised it), whatever the carrier relayed before
    if prompt_id in remote.prompts.get(session_id, ()):
        return False  # the carrier's own prompt, relayed
    from tools import prompt_handoff
    return prompt_handoff.handed_here(prompt_id)


def _forward_answer(remote, session_id, generation):
    def respond(kind, prompt_id, value):
        remote.send({"op": "respond", "session_id": session_id, "generation": generation,
                     "prompt_id": prompt_id, "kind": kind, "value": value})
    return respond


async def _pick_up(remote: _Remote) -> None:
    """A carried turn the carrier handed off is claimed here now; one that ended clears its running state."""
    await async_phase("gateway.restart_carry.pick_up", _pick_up_inner(remote))


async def _pick_up_inner(remote: _Remote) -> None:
    from gateway import turn_boundary
    from gateway.session_contract import SessionRef
    from gateway.session_authority import admission_row
    from gateway.session_persistence import authority_persistence
    authority = remote.authority
    now = time.monotonic()
    for aid, until in list(remote.ending.items()):
        if now >= until:
            del remote.ending[aid]
    for aid in list(remote.open):
        row = admission_row(await _in_carry_worker(authority_persistence(authority).admissions.get, admission_id=aid))
        if row is not None and row["status"] == "started" and row["owner_epoch"] == remote.epoch:
            continue
        remote.open.discard(aid)
        if row is None or row["status"] != "queued":
            remote.ending[aid] = now + ENDING_RELAY_S
        session_id = remote.turns[aid]["session_id"]
        live = _live(authority, session_id)
        _clear_remote(remote, live, session_id)
        if live is None:
            continue
        ref = SessionRef(authority.profile_id, session_id)
        if row is not None and row["status"] not in ("started", "queued", "unknown"):
            with live.event_stream.lock:
                live.event_stream.retire_turn(remote.turns[aid]["generation"])
        if row is not None and row["status"] == "queued":
            record = await _in_carry_worker(authority_persistence(authority).admissions.resume_record, admission_id=aid)
            if isinstance(record, dict):
                turn_boundary._resuming.add(aid)
                for prompt in record.get("prompts") or []:
                    turn_boundary._register_waiter(prompt)
                turn_boundary.show_record(authority, session_id, record)
            logger.info("Carried turn of %s handed over; resuming it here", session_id)
        try:
            await authority.publish_pending(ref)
        except Exception:
            logger.debug("Pending publish after a carried turn failed", exc_info=True)
        authority._schedule(ref)


def _clear_remote(remote: _Remote, live, session_id) -> None:
    if live is None:
        return
    with live.event_stream.lock:
        stamp = live.event_stream.execution
        # The carrier's stamp only: its handed-over turn is claimed again under the same admission id, and the claim
        # this gateway made first (a newer generation) is a running turn of its own, not the carrier's relayed one.
        if any(stamp.get("admission_id") == aid and stamp.get("execution_generation") in (None, t.get("generation"))
               for aid, t in remote.turns.items()):
            live.event_stream.execution = {}
        for pid in remote.prompts.pop(session_id, set()):
            if pid in live.controls.remote_responders:
                live.controls.pending.pop(pid, None)
                live.controls.background.discard(pid)
                live.controls.remote_responders.pop(pid, None)


async def _finish(remote: _Remote) -> None:
    """The carrier exited: what it left running is lost work, continued the 0048 way; the processes it
    handed over late are reattached here; the carry record goes."""
    from gateway.session_contract import SessionRef
    from gateway.session_persistence import authority_persistence
    authority, runner = remote.authority, remote.runner
    left = list(remote.open)
    for aid in left:
        session_id = remote.turns[aid]["session_id"]
        _clear_remote(remote, _live(authority, session_id), session_id)
    await _in_carry_worker(authority_persistence(authority).admissions.recover, epoch=authority.epoch)
    try:
        from gateway import turn_handoff
        await turn_handoff.continue_handed_off_turns(runner, remote.home)
    except Exception:
        logger.warning("Continuation of the turns the carrier left failed", exc_info=True)
    for aid in left:
        try:
            authority._schedule(SessionRef(authority.profile_id, remote.turns[aid]["session_id"]))
        except Exception:
            logger.debug("Schedule after the carrier left failed", exc_info=True)
    await _reattach_processes(runner)
    from tools.delegate_tool_carried import clear
    clear(str(remote.epoch))  # it runs no subagent any more; those it handed over resume here
    await _in_carry_worker(_adopt_delegations)
    with contextlib.suppress(OSError):
        relay_dir(remote.home, remote.epoch).rmdir()  # once its relayed processes were read (they remove their files)
    await _in_carry_worker(authority_persistence(authority).runtime.end_turn_carry, epoch=remote.epoch)
    for path in (events_path(remote.home, remote.epoch), control_path(remote.home, remote.epoch)):
        path.unlink(missing_ok=True)
    authority._turn_carrier = None
    logger.info("Carrying gateway exited (%d turn(s) left to the 0048 continuation)", len(left))


async def _reattach_processes(runner) -> None:
    try:
        from tools.process_registry import process_registry
        recovered = await _in_carry_worker(process_registry.recover_from_checkpoint)
        watchers = process_registry.pending_watchers
        process_registry.pending_watchers = []
        for watcher in watchers:
            runner._spawn_supervised(lambda w=watcher: runner._run_process_watcher(w),
                                     f"process_watcher:{watcher.get('session_id')}", restart=False)
        if recovered:
            logger.info("Reattached %d process(es) the carrying gateway handed over", recovered)
    except Exception:
        logger.warning("Reattach of the carrier's late process handoff failed", exc_info=True)


def forward_interrupt(authority, ref, generation) -> bool:
    """A Stop for a turn the carrier runs goes to it; True when forwarded."""
    remote = _remote(authority)
    if remote is None:
        return False
    _aid, turn = remote.session_turn(ref.session_id)
    if turn is None or turn["generation"] != generation:
        return False
    remote.send({"op": "interrupt", "session_id": ref.session_id, "generation": generation})
    return True


class _RemoteAgent:
    """What ``steer_agent`` returns for a turn the carrier runs: its steer goes to the carrier."""

    def __init__(self, remote, session_id, generation):
        self._remote, self._session_id, self._generation = remote, session_id, generation

    def steer(self, text, *, authorship=None) -> bool:
        self._remote.send({"op": "steer", "session_id": self._session_id, "generation": self._generation,
                           "text": text, **({"authorship": dict(authorship)} if authorship else {})})
        return True

    def redirect(self, text) -> bool:
        self._remote.send({"op": "redirect", "session_id": self._session_id, "generation": self._generation,
                           "text": text})
        return True


def remote_agent(authority, ref, generation):
    remote = _remote(authority)
    if remote is None:
        return None
    _aid, turn = remote.session_turn(ref.session_id)
    if turn is None or turn["generation"] != generation:
        return None
    return _RemoteAgent(remote, ref.session_id, generation)
