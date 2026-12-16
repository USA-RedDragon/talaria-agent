"""Client-side admission queue for a self-hosted judge: at most as many reviews on the server as it has slots.

A review's deadline (``approval_automode.REVIEW_BUDGET_S``) is for the judge to *generate*. Sent beyond its slots,
the extra requests sit in llama-server's own queue inside that deadline, so with 20 subagents starting at once
requests 17 and up timed out and went to the user as cards (2026-12-16: 34 "no verdict within 15 s"). Here they wait
on the client instead: ``admit`` lets ``slots`` calls through at once and holds the rest, and the time a call waited
is added to its review's deadline (``Waited``) so only generation counts against it. The wait has its own bound
(``QUEUE_WAIT_S``); past it ``QueueTimeout`` makes the review ask the user, and ``is_free`` lets the held card
re-check once the judge has room again.

Order: first come, first served within a chat, and chats take turns, so one chat's burst cannot hold up the others.
Counted in this process; another instance's requests are not visible to it.
"""

from __future__ import annotations

import collections
import contextvars
import json
import threading
import time
import urllib.request
from contextlib import contextmanager
from typing import Iterator, Optional

#: Default for ``approvals.judge_queue_wait_s``: the longest a review waits for a judge slot before it asks the user.
QUEUE_WAIT_S = 120.0

_lock = threading.Lock()
_active = 0
_cap = 0  # the slot count of the last call, for ``is_free``
_waiting: dict[str, collections.deque] = {}
_order: collections.deque = collections.deque()  # chats with waiting tickets, in turn order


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


def reset() -> None:
    global _active, _cap
    with _lock:
        _active, _cap = 0, 0
        _waiting.clear()
        _order.clear()


def _grant() -> None:
    """Hand free capacity to waiting tickets, chats in turn (caller holds ``_lock``)."""
    global _active
    while _active < _cap and _order:
        chat = _order.popleft()
        queue = _waiting[chat]
        ticket = queue.popleft()
        if queue:
            _order.append(chat)
        else:
            del _waiting[chat]
        ticket.granted = True
        _active += 1
        ticket.event.set()


def _acquire(chat: str, cap: int, bound: float) -> None:
    global _active, _cap
    ticket = _Ticket()
    with _lock:
        _cap = cap
        if _active < cap and not _order:
            _active += 1
            return
        if chat not in _waiting:
            _waiting[chat] = collections.deque()
            _order.append(chat)
        _waiting[chat].append(ticket)
        _grant()
    waited = current_waited.get()
    if waited is not None:
        waited.begin()
    try:
        ticket.event.wait(bound)
    finally:
        if waited is not None:
            waited.end()
    with _lock:
        if ticket.granted:
            return
        queue = _waiting.get(chat)
        if queue is not None and ticket in queue:
            queue.remove(ticket)
            if not queue:
                del _waiting[chat]
                _order.remove(chat)
    raise QueueTimeout(f"no judge slot was free within {bound:.0f} s")


def _release() -> None:
    global _active
    with _lock:
        _active -= 1
        _grant()


@contextmanager
def admit(chat: str, slots: int, bound: float = QUEUE_WAIT_S) -> Iterator[None]:
    """Hold one of ``slots`` places on the judge for the block; waits (up to ``bound`` s) while all are taken."""
    _acquire(chat, slots, bound)
    try:
        yield
    finally:
        _release()


def is_free() -> bool:
    """True when a new request would be served at once: a place is free and nobody waits."""
    with _lock:
        return _cap == 0 or (_active < _cap and not _order)


def queued() -> int:
    with _lock:
        return sum(len(q) for q in _waiting.values())


_probed: dict[str, tuple[float, Optional[int]]] = {}
_PROBE_OK_S, _PROBE_FAIL_S = 300.0, 30.0


def probe_slots(base_url: str, api_key: str = "") -> Optional[int]:
    """The ``--parallel`` of a llama-server (its ``/props`` ``total_slots``); None when it does not say."""
    root = base_url.rstrip("/")
    root = root.removesuffix("/v1")
    now = time.monotonic()
    hit = _probed.get(root)
    if hit and now < hit[0]:
        return hit[1]
    value: Optional[int] = None
    try:
        req = urllib.request.Request(root + "/props", headers={"Authorization": f"Bearer {api_key}"} if api_key else {})
        with urllib.request.urlopen(req, timeout=2) as resp:
            total = json.load(resp).get("total_slots")
        value = total if isinstance(total, int) and not isinstance(total, bool) and total > 0 else None
    except Exception:
        value = None
    _probed[root] = (now + (_PROBE_OK_S if value else _PROBE_FAIL_S), value)
    return value
