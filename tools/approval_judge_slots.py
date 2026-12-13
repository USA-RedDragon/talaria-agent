"""Slot choice for a multi-slot self-hosted judge (``approvals.judge_slots`` = llama-server ``--parallel``).

llama-server reuses a slot's cached prompt up to the first token that differs, and a chat's consecutive reviews
repeat most of their prompt (``bound_transcript``). A review therefore goes back to the slot that served this
chat's last review, while that slot is idle and no other chat has used it since. Otherwise it takes the idle slot
used least recently, so a slot another chat is still coming back to is evicted last; a fixed ``crc32`` home slot
put several busy chats on one slot, where they evicted each other's cache (2026-12-13: one slot ran 47 reviews in
12 minutes while others sat idle). Concurrent reviews (parallel tool calls, subagents sharing the chat key) run
side by side on distinct idle slots. With every slot busy, a review queues on its own slot (or its home slot when
it has none). Busy and last use are counted in this process; another instance's reviews are not visible to it.
"""

from __future__ import annotations

import hashlib
import itertools
import threading
import zlib
from contextlib import contextmanager
from typing import Iterator

_lock = threading.Lock()
_inflight: dict[int, int] = {}
#: slot -> the chat key it served last, and when (a counter, not a clock)
_owner: dict[int, str] = {}
_last_use: dict[int, int] = {}
_tick = itertools.count(1)


def reset() -> None:
    with _lock:
        _inflight.clear()
        _owner.clear()
        _last_use.clear()


def slot_key(chat: str, goal: str = "") -> str:
    """The cache owner of a review: the chat, or for a subagent the chat and its delegated goal. Subagents share
    their chat's session key but each has its own transcript, so one key for all of them put different prompts
    on one slot, where they evicted each other (2026-12-13: two slots served ~70 of 106 reviews, the rest idle)."""
    return f"{chat}#{hashlib.sha1(goal.encode('utf-8')).hexdigest()[:12]}" if goal else chat


def home_slot(key: str, slots: int) -> int:
    return zlib.crc32(key.encode("utf-8")) % slots


def pick(key: str, slots: int, busy: set[int]) -> int:
    own = [s for s, k in _owner.items() if k == key and s < slots]
    own.sort(key=lambda s: -_last_use.get(s, 0))
    for slot in own:
        if slot not in busy:
            return slot
    idle = [s for s in range(slots) if s not in busy]
    if idle:
        home = home_slot(key, slots)
        return min(idle, key=lambda s: (_last_use.get(s, 0), (s - home) % slots))
    return own[0] if own else home_slot(key, slots)


@contextmanager
def claim(key: str, slots: int) -> Iterator[int]:
    """The slot for one review, counted as busy until the block ends (also on an error)."""
    with _lock:
        slot = pick(key, slots, {s for s, n in _inflight.items() if n > 0})
        _inflight[slot] = _inflight.get(slot, 0) + 1
        _owner[slot] = key
        _last_use[slot] = next(_tick)
    try:
        yield slot
    finally:
        with _lock:
            _inflight[slot] -= 1
            _last_use[slot] = next(_tick)
