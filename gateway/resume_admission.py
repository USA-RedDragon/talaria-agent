"""Admission for the work a restart carries over: the turns and background units the previous gateway handed off.

A takeover adopted every carried turn and unit at once (sixty units and thirty turns in one roll): each one's first
steps ran together, held the new gateway near two cores and failed its health checks for minutes. A carried item now
waits for a slot before it runs: ``TURNS_AT_ONCE`` turns and ``DELEGATIONS_AT_ONCE`` units, first come first served,
a person's turn ahead of automation. A slot frees when its item ends or ``HOLD_S`` after it started, whichever comes
first, so a long or waiting item never holds back the rest and every carried item runs. Background housekeeping
(leftovers and disk-footprint refreshes) waits while carried work is being admitted and ``QUIET_S`` after.
"""
from __future__ import annotations

import asyncio
import contextlib
import heapq
import itertools
import threading
import time
from typing import Any, Callable, Optional

TURNS_AT_ONCE = 4
DELEGATIONS_AT_ONCE = 8
HOLD_S = 20.0
QUIET_S = 30.0
PERSON, AUTOMATION = 0, 1


class Slot:
    """One admitted item's place; ``release`` is idempotent."""

    def __init__(self, gate: ResumeGate, expires: float):
        self._gate, self.expires, self.released = gate, expires, False

    def release(self) -> None:
        self._gate._release(self)


class _Waiter:
    def __init__(self, priority: int, seq: int, wake: Callable[[], None]):
        self.key, self.wake = (priority, seq), wake
        self.slot: Optional[Slot] = None
        self.cancelled = False

    def __lt__(self, other: _Waiter) -> bool:
        return self.key < other.key


class ResumeGate:
    def __init__(self, limit: int, hold_s: float = HOLD_S, clock: Callable[[], float] = time.monotonic):
        self.limit, self.hold_s, self._clock = limit, hold_s, clock
        self._lock = threading.Lock()
        self._held: list[Slot] = []
        self._waiting: list[_Waiter] = []
        self._seq = itertools.count()
        self.peak = 0
        self.admitted = 0
        self.last_active = float("-inf")

    def busy(self) -> bool:
        with self._lock:
            self._expire(self._clock())
            return bool(self._held or self._waiting)

    def _expire(self, now: float) -> None:
        for slot in [s for s in self._held if s.expires <= now]:
            slot.released = True
            self._held.remove(slot)

    def _grant(self) -> list[Callable[[], None]]:
        now = self._clock()
        self._expire(now)
        woken = []
        while self._waiting and len(self._held) < self.limit:
            waiter = heapq.heappop(self._waiting)
            if waiter.cancelled:
                continue
            waiter.slot = Slot(self, now + self.hold_s)
            self._held.append(waiter.slot)
            self.admitted += 1
            self.peak = max(self.peak, len(self._held))
            self.last_active = now
            woken.append(waiter.wake)
        return woken

    def _next_expiry(self) -> Optional[float]:
        return min((s.expires for s in self._held), default=None)

    def _release(self, slot: Slot) -> None:
        with self._lock:
            if not slot.released:
                slot.released = True
                if slot in self._held:
                    self._held.remove(slot)
            self.last_active = self._clock()
            woken = self._grant()
        for wake in woken:
            wake()

    def _enqueue(self, priority: int, wake: Callable[[], None]) -> tuple[_Waiter, list[Callable[[], None]]]:
        waiter = _Waiter(priority, next(self._seq), wake)
        heapq.heappush(self._waiting, waiter)
        return waiter, self._grant()

    def _cancel(self, waiter: _Waiter) -> None:
        with self._lock:
            slot, waiter.cancelled = waiter.slot, True
        if slot is not None:
            slot.release()

    def acquire(self, priority: int = PERSON, stopped: Callable[[], bool] = lambda: False,
                waker: Optional[list] = None) -> Optional[Slot]:
        """Block until admitted; None when *stopped* turned true. ``waker`` receives a callable that wakes the
        wait early (a stop calls it)."""
        event = threading.Event()
        with self._lock:
            waiter, woken = self._enqueue(priority, event.set)
        for wake in woken:
            wake()
        if waker is not None:
            waker.append(event.set)
        while True:
            with self._lock:
                if waiter.slot is not None and not stopped():
                    return waiter.slot
                expiry = self._next_expiry()
            if stopped():
                self._cancel(waiter)
                return None
            event.wait(None if expiry is None else max(0.0, expiry - self._clock()) + 0.01)
            event.clear()
            with self._lock:
                woken = self._grant()
            for wake in woken:
                wake()

    async def acquire_async(self, priority: int = PERSON) -> Slot:
        loop = asyncio.get_running_loop()
        ready = asyncio.Event()

        def wake() -> None:
            loop.call_soon_threadsafe(ready.set)

        with self._lock:
            waiter, woken = self._enqueue(priority, wake)
        for each in woken:
            each()
        try:
            while True:
                with self._lock:
                    if waiter.slot is not None:
                        return waiter.slot
                    expiry = self._next_expiry()
                try:
                    timeout = None if expiry is None else max(0.0, expiry - self._clock()) + 0.01
                    await asyncio.wait_for(ready.wait(), timeout)
                except TimeoutError:
                    pass
                ready.clear()
                with self._lock:
                    woken = self._grant()
                for each in woken:
                    each()
        except BaseException:
            self._cancel(waiter)
            raise


turns = ResumeGate(TURNS_AT_ONCE)
delegations = ResumeGate(DELEGATIONS_AT_ONCE)
_takeover_at = float("-inf")


def reset() -> None:
    global turns, delegations, _takeover_at
    turns, delegations, _takeover_at = ResumeGate(TURNS_AT_ONCE), ResumeGate(DELEGATIONS_AT_ONCE), float("-inf")


def mark_takeover() -> None:
    global _takeover_at
    _takeover_at = time.monotonic()


def deferring() -> bool:
    """True while carried work is being admitted, and ``QUIET_S`` after the takeover or the last admission."""
    now = time.monotonic()
    if now - _takeover_at < QUIET_S:
        return True
    return any(g.busy() or now - g.last_active < QUIET_S for g in (turns, delegations))


def resuming() -> bool:
    """True while either gate holds or queues carried work."""
    return turns.busy() or delegations.busy()


def turn_priority(row: Any) -> int:
    from gateway.session_unattended_unknown import is_unattended
    try:
        return AUTOMATION if is_unattended(row) else PERSON
    except Exception:
        return PERSON


def turn_waits(live: Any, head: Optional[dict]) -> bool:
    """The queued *head* is a carried turn that has no slot yet: the drain takes one before it claims the head, so
    a turn waiting here stays queued and goes on with the next owner if this one restarts too."""
    if head is None:
        return False
    from gateway import turn_boundary
    if not turn_boundary.is_resuming(head["admission_id"]):
        return False
    held = getattr(live, "resume_slot", None)
    return not (held and held[0] == head["admission_id"])


async def admit_turn(live: Any, head: dict) -> None:
    release_turn(live)
    slot = await turns.acquire_async(turn_priority(head))
    live.resume_slot = (head["admission_id"], slot)


def release_turn(live: Any) -> None:
    held = getattr(live, "resume_slot", None)
    if held:
        live.resume_slot = None
        held[1].release()


def gated_unit(runner: Callable[[], Any], interrupt_fn: Optional[Callable], handoff_fn: Optional[Callable],
               waiting: Any = None):
    """*runner* of an adopted unit run once it is admitted; a stop or a handoff while it waits runs it at once,
    which then ends or hands off without starting its children. *waiting*, a context manager, is held while it waits."""
    stop = threading.Event()
    wakers: list = []

    def wake() -> None:
        stop.set()
        for each in wakers:
            each()

    def run() -> Any:
        with waiting if waiting is not None else contextlib.nullcontext():
            slot = delegations.acquire(stopped=stop.is_set, waker=wakers)
        try:
            return runner()
        finally:
            if slot is not None:
                slot.release()

    def interrupt(*args: Any, **kwargs: Any) -> Any:
        wake()
        return interrupt_fn(*args, **kwargs) if callable(interrupt_fn) else None

    def hand_off(*args: Any, **kwargs: Any) -> Any:
        wake()
        return handoff_fn(*args, **kwargs)

    return run, (interrupt if callable(interrupt_fn) else None), (hand_off if callable(handoff_fn) else None)
