"""Slot choice for a multi-slot self-hosted judge (``approvals.judge_slots`` = llama-server ``--parallel``).

Every slot's cache holds the same long rules prefix once it has served one review, so a slot that is idle is as
good as any other for that part; the chat's own transcript is the only chat-specific part. A chat therefore
prefers its home slot (``crc32(chat) % slots``) and takes the next idle slot after it only while the home slot
is busy with a review of this process, so concurrent reviews (parallel tool calls, subagents sharing the
chat key) run side by side instead of queueing behind one another. With every slot busy, a review queues on
its home slot. Busy is counted in this process; another instance's reviews are not visible to it."""

from __future__ import annotations

import threading
import zlib
from contextlib import contextmanager
from typing import Iterator

_lock = threading.Lock()
_inflight: dict[int, int] = {}


def home_slot(key: str, slots: int) -> int:
    return zlib.crc32(key.encode("utf-8")) % slots


def pick(key: str, slots: int, busy: set[int]) -> int:
    home = home_slot(key, slots)
    for i in range(slots):
        slot = (home + i) % slots
        if slot not in busy:
            return slot
    return home


@contextmanager
def claim(key: str, slots: int) -> Iterator[int]:
    """The slot for one review, counted as busy until the block ends (also on an error)."""
    with _lock:
        slot = pick(key, slots, {s for s, n in _inflight.items() if n > 0})
        _inflight[slot] = _inflight.get(slot, 0) + 1
    try:
        yield slot
    finally:
        with _lock:
            _inflight[slot] -= 1
