"""A chat's reviews return to the slot whose cache holds its prompt; another chat takes the least recently used one.

A fixed crc32 home slot put several busy chats on one slot (2026-12-13: one slot launched 47 reviews in 12 minutes
while others idled), and each evicted the other's cached transcript.
"""

from __future__ import annotations

import pytest

from tools import approval_judge_slots as S


@pytest.fixture(autouse=True)
def _fresh():
    S.reset()
    yield
    S.reset()


def test_a_chat_returns_to_the_slot_it_used_last():
    with S.claim("chat-a", 8) as first:
        pass
    for other in ("chat-b", "chat-c", "chat-d"):
        with S.claim(other, 8):
            pass
    with S.claim("chat-a", 8) as again:
        assert again == first


def test_chats_whose_home_slots_collide_get_their_own_slots():
    slots = 8
    a = "chat-a"
    b = next(f"chat-{i}" for i in range(1000) if f"chat-{i}" != a and S.home_slot(f"chat-{i}", slots) == S.home_slot(a, slots))
    with S.claim(a, slots) as sa:
        pass
    with S.claim(b, slots) as sb:
        pass
    assert sa != sb
    with S.claim(a, slots) as sa2, S.claim(b, slots) as sb2:
        assert (sa2, sb2) == (sa, sb)


def test_a_new_chat_takes_the_least_recently_used_slot():
    used = []
    for i in range(8):
        with S.claim(f"chat-{i}", 8) as s:
            used.append(s)
    assert sorted(used) == list(range(8))
    with S.claim("chat-0", 8):  # chat-0's slot is fresh again; chat-1's is now the oldest
        pass
    with S.claim("chat-new", 8) as s:
        assert s == used[1]


def test_a_busy_own_slot_spreads_to_another_idle_slot():
    with S.claim("chat-a", 8) as first, S.claim("chat-a", 8) as second:
        assert first != second
