"""Client-side admission queue for a self-hosted judge: at most as many reviews on the server as it has slots.

A review's deadline (``approval_automode.REVIEW_BUDGET_S``) is for the judge to *generate*. Sent beyond its slots,
the extra requests sit in llama-server's own queue inside that deadline, so with 20 subagents starting at once
requests 17 and up timed out and went to the user as cards (2026-12-16: 34 "no verdict within 15 s"). Here they wait
on the client instead: ``admit`` lets ``slots`` calls through at once and holds the rest, and the time a call waited
is added to its review's deadline (``Waited``) so only generation counts against it. The wait has its own bound
(``QUEUE_WAIT_S``); past it ``QueueTimeout`` makes the review ask the user, and ``is_free`` lets the held card
re-check once the judge has room again.

Order: first come, first served within a chat, and chats take turns, so one chat's burst cannot hold up the others.
Instances sharing one judge each cap themselves, so together they could still overfill it. A call therefore also
waits, with a short jittered backoff, until the server's own ``/slots`` shows an idle slot (``idle_slots``), which
counts every instance's requests; what this process sent in the last ``GRACE_S`` is subtracted, as the server may
not show it yet. A server without ``/slots`` (hosted API) is gated by the in-process cap alone.
"""

from __future__ import annotations

import collections
import contextvars
import json
import random
import threading
import time
import urllib.request
from contextlib import contextmanager
from typing import Callable, Iterator, Optional

#: Default for ``approvals.judge_queue_wait_s``: the longest a review waits for a judge slot before it asks the user.
QUEUE_WAIT_S = 120.0

#: How long a dispatched request is assumed not yet visible in the server's ``/slots``.
GRACE_S = 0.3
BACKOFF_S = (0.03, 0.1)

Gate = Callable[[], Optional[int]]  # idle slots on the server right now; None when it does not say


class QueueTimeout(RuntimeError):
    """The judge had no free slot within the queue bound. Not a judge timeout: nothing was sent to it."""


class _Ticket:
    __slots__ = ("event", "granted")

    def __init__(self) -> None:
        self.event = threading.Event()
        self.granted = False


class Waited:
    """The time one review has spent queued, ongoing wait included. Shared by the threads of the review."""

    def __init__(self) -> None:
        self._lock = threading.Lock()
        self._total = 0.0
        self._waiting = 0
        self._since = 0.0

    def begin(self) -> None:
        with self._lock:
            if self._waiting == 0:
                self._since = time.monotonic()
            self._waiting += 1

    def end(self) -> None:
        with self._lock:
            self._waiting -= 1
            if self._waiting == 0:
                self._total += time.monotonic() - self._since

    def seconds(self) -> float:
        with self._lock:
            return self._total + (time.monotonic() - self._since if self._waiting else 0.0)


current_waited: contextvars.ContextVar[Optional[Waited]] = contextvars.ContextVar("approval_judge_waited", default=None)


class Queue:
    """One process's admission queue: fair order and a cap of ``slots`` requests in flight from this process."""

    def __init__(self) -> None:
        self._lock = threading.Lock()
        self._active = 0
        self._cap = 0
        self._waiting: dict[str, collections.deque] = {}
        self._order: collections.deque = collections.deque()
        self._sent: list[float] = []

    def reset(self) -> None:
        with self._lock:
            self._active = self._cap = 0
            self._waiting.clear()
            self._order.clear()
            self._sent.clear()

    def _grant(self) -> None:
        while self._active < self._cap and self._order:
            chat = self._order.popleft()
            queue = self._waiting[chat]
            ticket = queue.popleft()
            if queue:
                self._order.append(chat)
            else:
                del self._waiting[chat]
            ticket.granted = True
            self._active += 1
            ticket.event.set()

    def _acquire(self, chat: str, cap: int, deadline: float) -> None:
        ticket = _Ticket()
        with self._lock:
            self._cap = cap
            if self._active < cap and not self._order:
                self._active += 1
                return
            if chat not in self._waiting:
                self._waiting[chat] = collections.deque()
                self._order.append(chat)
            self._waiting[chat].append(ticket)
            self._grant()
        ticket.event.wait(max(0.0, deadline - time.monotonic()))
        with self._lock:
            if ticket.granted:
                return
            queue = self._waiting.get(chat)
            if queue is not None and ticket in queue:
                queue.remove(ticket)
                if not queue:
                    del self._waiting[chat]
                    self._order.remove(chat)
        raise QueueTimeout("no judge slot was free in time")

    def _release(self) -> None:
        with self._lock:
            self._active -= 1
            self._grant()

    def _take_idle(self, gate: Gate) -> bool:
        """True (and the dispatch noted) when the server has an idle slot beyond what this process just sent."""
        idle = gate()
        with self._lock:
            now = time.monotonic()
            self._sent = [t for t in self._sent if now - t < GRACE_S]
            if idle is not None and idle - len(self._sent) <= 0:
                return False
            self._sent.append(now)
            return True

    def _await_idle(self, gate: Gate, deadline: float) -> None:
        if self._take_idle(gate):
            return
        waited = current_waited.get()
        if waited is not None:
            waited.begin()
        try:
            while not self._take_idle(gate):
                if time.monotonic() >= deadline:
                    raise QueueTimeout("the judge had no idle slot in time")
                time.sleep(random.uniform(*BACKOFF_S))
        finally:
            if waited is not None:
                waited.end()

    @contextmanager
    def admit(self, chat: str, slots: int, bound: float = QUEUE_WAIT_S, gate: Optional[Gate] = None) -> Iterator[None]:
        """Hold one of ``slots`` places for the block. Waits (up to ``bound`` s in all) while this process's places
        are taken, then, with a ``gate``, until the server itself has an idle slot (other instances count)."""
        deadline = time.monotonic() + bound
        waited = current_waited.get()
        if waited is not None:
            waited.begin()
        try:
            self._acquire(chat, slots, deadline)
        finally:
            if waited is not None:
                waited.end()
        try:
            if gate is not None:
                self._await_idle(gate, deadline)
            yield
        finally:
            self._release()

    def is_free(self) -> bool:
        with self._lock:
            return self._cap == 0 or (self._active < self._cap and not self._order)

    def queued(self) -> int:
        with self._lock:
            return sum(len(q) for q in self._waiting.values())


_default = Queue()


def reset() -> None:
    _default.reset()
    _idle.clear()


admit = _default.admit
is_free = _default.is_free
queued = _default.queued


_probed: dict[str, tuple[float, Optional[int]]] = {}
_PROBE_OK_S, _PROBE_FAIL_S = 300.0, 30.0


def _root(base_url: str) -> str:
    return base_url.rstrip("/").removesuffix("/v1")


def _get_json(url: str, api_key: str):
    req = urllib.request.Request(url, headers={"Authorization": f"Bearer {api_key}"} if api_key else {})
    with urllib.request.urlopen(req, timeout=2) as resp:
        return json.load(resp)


_idle: dict[str, tuple[float, Optional[int]]] = {}
_IDLE_TTL_S, _SLOTS_FAIL_S = 0.05, 30.0


def idle_slots(base_url: str, api_key: str = "") -> Optional[int]:
    """How many slots of a llama-server are not processing (its ``/slots`` ``is_processing``), whoever sent the
    requests; None when it does not say (hosted API, ``--no-slots``). Read at most every ``_IDLE_TTL_S``; a failed
    read is retried after ``_SLOTS_FAIL_S``."""
    root = _root(base_url)
    now = time.monotonic()
    hit = _idle.get(root)
    if hit and now < hit[0]:
        return hit[1]
    value: Optional[int] = None
    try:
        data = _get_json(root + "/slots", api_key)
        if isinstance(data, list) and data:
            value = sum(1 for slot in data if isinstance(slot, dict) and not slot.get("is_processing"))
    except Exception:
        value = None
    _idle[root] = (now + (_IDLE_TTL_S if value is not None else _SLOTS_FAIL_S), value)
    return value


def probe_slots(base_url: str, api_key: str = "") -> Optional[int]:
    """The ``--parallel`` of a llama-server (its ``/props`` ``total_slots``); None when it does not say. Cached;
    a failed read is tried again after ``_PROBE_FAIL_S``."""
    root = _root(base_url)
    now = time.monotonic()
    hit = _probed.get(root)
    if hit and now < hit[0]:
        return hit[1]
    value: Optional[int] = None
    try:
        total = _get_json(root + "/props", api_key).get("total_slots")
        value = total if isinstance(total, int) and not isinstance(total, bool) and total > 0 else None
    except Exception:
        value = None
    _probed[root] = (now + (_PROBE_OK_S if value else _PROBE_FAIL_S), value)
    return value
