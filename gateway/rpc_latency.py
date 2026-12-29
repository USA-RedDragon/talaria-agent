"""How long the gateway takes to answer each WebSocket RPC, by method.

Every request's wall time (from the frame's dispatch to its answer) is recorded. A request slower than ``SLOW_S``
logs one INFO line with its method and time; every ``SUMMARY_EVERY_S`` one INFO line gives count, p50, p95 and max
per method for the window. A slow line also names the request's shape (which parameters it carried, its scope, limit and id count), never a value.
"""

from __future__ import annotations

import concurrent.futures
import contextlib
import contextvars
import logging
import math
import sys
import threading
import time
from typing import Iterator

from agent.phase_cpu import callable_phase, phase
from session_rules.transcript_metrics import current

logger = logging.getLogger(__name__)

SLOW_S = 1.0
# A request at least this slow that noted stages (``note_stage``) logs its slow line too, naming them.
STAGES_S = 0.25
SUMMARY_EVERY_S = 300.0
# Methods whose summary also counts each request shape apart (the hub's stored picker vs the live feeds).
_SPLIT_BY_SHAPE = frozenset({"session.list", "session.resume", "session.transcript"})
_MAX_PER_WINDOW = 20000  # per method; a window past it keeps its first samples

_lock = threading.Lock()
_window_start: float | None = None
_samples: dict[str, list[float]] = {}
# Per split shape: [requests, {stage: summed value}], for the window's mean stages (``rpc stages`` line).
_stage_sums: dict[str, list] = {}
# The stages the current request noted: {stage: seconds}. ``asyncio.to_thread`` copies the context, so a
# worker thread adds to its request's dict.
_stages: contextvars.ContextVar[dict[str, float] | None] = contextvars.ContextVar("rpc_stages", default=None)
EXECUTOR_CPU_METHODS = 64
_cpu_lock = threading.Lock()
_executor_cpu: dict[str, list[int]] = {}


class _RequestCharge:
    __slots__ = ("closed", "method", "worker_phase")

    def __init__(self, method: str, worker_phase: str | None):
        self.method = method
        self.worker_phase = worker_phase
        self.closed = False


_request_charge: contextvars.ContextVar[_RequestCharge | None] = contextvars.ContextVar("rpc_charge", default=None)


def _active_charge() -> _RequestCharge | None:
    charge = _request_charge.get()
    return charge if charge is not None and not charge.closed else None


def capture_worker_phase() -> str | None:
    """Capture attribution at submission; inherited task contexts expire with the request."""
    charge = _active_charge()
    return charge.worker_phase if charge is not None else None


def charge_executor_cpu(method: str, ns: int) -> None:
    """Add one executor job's thread CPU (*ns*) to *method*; past ``EXECUTOR_CPU_METHODS`` names, to ``other``."""
    with _cpu_lock:
        entry = _executor_cpu.get(method)
        if entry is None:
            if len(_executor_cpu) >= EXECUTOR_CPU_METHODS:
                method = "other"
            entry = _executor_cpu.setdefault(method, [0, 0, 0])
        entry[0] += 1
        entry[1] += ns
        entry[2] = max(entry[2], ns)


def drain_executor_cpu() -> dict[str, list[int]]:
    """The executor CPU charged since the last drain, by method (``[jobs, ns, max ns]``); starts a new table."""
    global _executor_cpu
    with _cpu_lock:
        drained, _executor_cpu = _executor_cpu, {}
    return drained


def run_worker_phase(name, fn, /, *args, **kwargs):
    """Time actual worker work using the label captured when the job was submitted."""
    if name is None:
        return fn(*args, **kwargs)
    with phase(name):
        return fn(*args, **kwargs)


def _charged(method, name, fn, args, kwargs):
    started = time.thread_time_ns() if method is not None else 0
    try:
        return run_worker_phase(name, fn, *args, **kwargs)
    finally:
        if method is not None:
            charge_executor_cpu(method, time.thread_time_ns() - started)


def _transcript_job(read, *job):
    start = time.thread_time_ns()
    try:
        return _charged(*job)
    finally:
        read['worker_cpu_ns'] += time.thread_time_ns() - start
        read['jobs'] += 1


class ChargingExecutor(concurrent.futures.ThreadPoolExecutor):
    """Charge RPC work on the worker, not on the loop waiting for it."""

    sample_cpu = True

    def submit(self, fn, /, *args, **kwargs):
        charge = _active_charge()
        method = charge.method if charge is not None and self.sample_cpu else None
        name = charge.worker_phase if charge is not None else None
        if name == 'gateway.rpc.session.transcript.worker' and (read := current.get()) is not None:
            return super().submit(_transcript_job, read, method, name, fn, args, kwargs)
        if not name:
            name = callable_phase('gateway.executor.background', fn, args)
        return super().submit(_charged, method, name, fn, args, kwargs)


def install_executor(loop, *, sample_cpu: bool = True) -> None:
    """Make *loop*'s default executor (``asyncio.to_thread``, ``run_in_executor(None, ...)``) charge RPC CPU."""
    old = getattr(loop, "_default_executor", None)
    if isinstance(old, ChargingExecutor):
        old.sample_cpu = sample_cpu
        return
    executor = ChargingExecutor(thread_name_prefix="asyncio")
    executor.sample_cpu = sample_cpu
    loop.set_default_executor(executor)
    if old is not None:
        old.shutdown(wait=False)


def note_stage(stage: str, seconds: float) -> None:
    """Add *seconds* to the current request's *stage*; nothing outside a request."""
    stages = _stages.get()
    if stages is not None:
        stages[stage] = stages.get(stage, 0.0) + seconds


@contextlib.contextmanager
def stage(name: str) -> Iterator[None]:
    """Note the wall time of the ``with`` body as the current request's *name* stage (nothing outside a request)."""
    started = time.perf_counter()
    try:
        yield
    finally:
        note_stage(name, time.perf_counter() - started)


def note_count(name: str, count: int) -> None:
    """Add *count* to the current request's count *name* (rows listed, requests in flight); printed as is, not as
    a time. Nothing outside a request."""
    stages = _stages.get()
    if stages is not None:
        stages[name] = int(stages.get(name, 0)) + int(count)


_PAGE_MISSES = frozenset({
    'cold', 'cursor', 'limit', 'projection', 'revision', 'policy', 'capacity', 'refit', 'unstable',
    'evicted', 'untracked', 'visibility', 'audience', 'targeted', 'lineage', 'route', 'other',
})


def note_page_hit(hit: bool, reason: str = 'other') -> None:
    """One final outcome per request, including a retried read or a generation miss rescued by a revision."""
    if (read := current.get()) is not None:
        read.page(hit, reason if reason in _PAGE_MISSES else 'other')
    stages = _stages.get()
    if stages is None:
        return
    if 'page_hit_pct' in stages:
        for key in tuple(stages):
            if key.startswith('miss_'):
                del stages[key]
    stages['page_hit_pct'] = 100 if hit else 0
    if not hit:
        stages['miss_' + (reason if reason in _PAGE_MISSES else 'other')] = 1


def _shown(value: float) -> int:
    """A stage's value on a log line: a count as is, seconds as milliseconds."""
    return value if isinstance(value, int) else int(value * 1000)


def current_stages() -> dict[str, float]:
    stages = _stages.get()
    return dict(stages) if stages else {}


def reset() -> None:
    global _window_start
    with _lock:
        _window_start = None
        _samples.clear()
        _stage_sums.clear()


def _pct(values: list[float], p: float) -> float:
    """Nearest-rank percentile of sorted ``values``."""
    return values[max(0, math.ceil(len(values) * p) - 1)]


def _summary(samples: dict[str, list[float]]) -> str:
    parts = []
    for method, values in sorted(samples.items(), key=lambda item: -len(item[1])):
        values = sorted(values)
        parts.append(f"{method} n={len(values)} p50={_pct(values, .5) * 1000:.0f}ms "
                     f"p95={_pct(values, .95) * 1000:.0f}ms max={values[-1] * 1000:.0f}ms")
    return "; ".join(parts)


_SHAPE_FLAGS = ("picker", "include_hidden", "workspace", "query", "cursor", "title", "audience", "source",
                "omit_messages", "display_projection", "lazy", "defer_history")


def shape(params: object) -> str:
    """The parameter shape of a request: its flags, ``scope``, ``limit`` and ``session_ids`` count; no other value."""
    if not isinstance(params, dict):
        return ""
    parts = [flag for flag in _SHAPE_FLAGS if params.get(flag)]
    for key in ("scope", "limit"):
        if isinstance(params.get(key), (str, int)) and not isinstance(params.get(key), bool):
            parts.append(f"{key}={str(params[key])[:12]}")
    if isinstance(params.get("session_ids"), list):
        parts.append(f"ids={len(params['session_ids'])}")
    return ",".join(parts)


def _transcript_shape(params: object) -> str:
    if not isinstance(params, dict):
        return 'other'
    order = params.get('order', 'oldest')
    parts = [order if order in ('oldest', 'latest') else 'other']
    for name, flag in (('subagent_id', 'child'), ('cursor', 'cursor'), ('tool_details', 'details')):
        if params.get(name):
            parts.append(flag)
    limit = params.get('limit', 100)
    parts.append(f'limit={limit}' if type(limit) is int and limit in (100, 200, 500) else 'limit=other')
    return ','.join(parts)


def _summary_shape(params: object) -> str:
    """``shape`` without the id count, so the summary keeps one entry per kind of request."""
    return ",".join("ids" if part.startswith("ids=") else part for part in shape(params).split(",") if part)


def _stage_summary(sums: dict[str, list]) -> str:
    """Each shape's mean stages: ``key n=N stage:mean,...`` (counts as is, times in ms)."""
    parts = []
    for key, (count, summed) in sorted(sums.items(), key=lambda item: -item[1][0]):
        def shown(stage, total):
            if stage.startswith('miss_'):
                return total
            return _shown(total // count if isinstance(total, int) else total / count)

        values = ','.join(f'{stage}:{shown(stage, total)}' for stage, total in summed.items())
        parts.append(f"{key} n={count} {values}")
    return "; ".join(parts)


def record(method: str, seconds: float, params: object = None, stages: dict[str, float] | None = None) -> None:
    """Record one answered request; flushes the window's summary once it is ``SUMMARY_EVERY_S`` old.
    *stages*: where its time went (``note_stage``), named on its slow line and in the window's mean stages."""
    global _window_start
    now = time.monotonic()
    flushed = stage_sums = None
    with _lock:
        if _window_start is None:
            _window_start = now
        elif now - _window_start >= SUMMARY_EVERY_S:
            flushed, elapsed = dict(_samples), now - _window_start
            stage_sums = dict(_stage_sums)
            _samples.clear()
            _stage_sums.clear()
            _window_start = now
        keys = [method]
        if method in _SPLIT_BY_SHAPE:
            label = _transcript_shape(params) if method == "session.transcript" else _summary_shape(params)
            keys.append(f"{method}[{label}]")
            if stages:
                held = _stage_sums.setdefault(keys[-1], [0, {}])
                held[0] += 1
                for stage, spent in stages.items():
                    held[1][stage] = held[1].get(stage, 0) + spent
        for key in keys:
            bucket = _samples.setdefault(key, [])
            if len(bucket) < _MAX_PER_WINDOW:
                bucket.append(seconds)
    if flushed:
        logger.info("rpc latency (last %.0fs): %s", elapsed, _summary(flushed))
    if stage_sums:
        # The GIL switch interval bounds each wait for the GIL back (gateway/switch_interval.py).
        logger.info("rpc stages (last %.0fs, switch %gms): %s", elapsed, sys.getswitchinterval() * 1000,
                    _stage_summary(stage_sums))
    if seconds >= SLOW_S or (stages and seconds >= STAGES_S):
        detail = _transcript_shape(params) if method == "session.transcript" else shape(params)
        noted = ",".join(f"{stage}:{_shown(spent)}" for stage, spent in (stages or {}).items())
        logger.info("slow rpc method=%s ms=%d%s%s", method, int(seconds * 1000), f" shape={detail}" if detail else "",
                    f" stages={noted}" if noted else "")
    if seconds >= SLOW_S:
        # Which threads used the CPU meanwhile (the GIL a slow worker waited for): written by the sampler thread.
        from gateway import cpu_sampler
        cpu_sampler.note_slow_request(method, seconds)


async def timed_in_worker(fn, *args, **kwargs):
    """``asyncio.to_thread(fn, ...)``, noting its stages: ``pool`` (waiting for a worker), ``run`` and ``cpu``
    (the worker's wall and CPU time: the gap is the GIL or I/O), ``proc`` (the whole process's CPU meanwhile: other
    threads' Python work there held the GIL), ``peers`` (requests in flight as it began, itself included) and
    ``back`` (waiting for the loop afterwards)."""
    import asyncio
    from gateway import stall_watchdog
    submitted = time.perf_counter()
    ended = [submitted]
    note_count("peers", sum(stall_watchdog.inflight_counts().values()))

    def work():
        began, cpu, proc = time.perf_counter(), time.thread_time(), time.process_time()
        note_stage("pool", began - submitted)
        try:
            return fn(*args, **kwargs)
        finally:
            ended[0] = time.perf_counter()
            note_stage("run", ended[0] - began)
            note_stage("cpu", time.thread_time() - cpu)
            note_stage("proc", time.process_time() - proc)
    try:
        return await asyncio.to_thread(work)
    finally:
        note_stage("back", max(0.0, time.perf_counter() - ended[0]))


@contextlib.contextmanager
def observe(method: object, params: object = None, *, worker_phase: str | None = None) -> Iterator[None]:
    """Time one request and count it in flight for the stall watchdog's reports."""
    name = method if isinstance(method, str) and method else "?"
    from gateway import stall_watchdog
    started = time.monotonic()
    stages: dict[str, float] = {}
    token = _stages.set(stages)
    charge = _RequestCharge(name, worker_phase)
    charge_token = _request_charge.set(charge)
    try:
        with stall_watchdog.track_request(name):
            yield
    finally:
        charge.closed = True
        _request_charge.reset(charge_token)
        _stages.reset(token)
        record(name, time.monotonic() - started, params, stages)
