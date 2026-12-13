"""Concurrent reviews from one chat spread over idle judge slots; an idle judge keeps a chat on its home slot."""

from __future__ import annotations

import threading

import pytest

from tools import approval_judge_slots as S


@pytest.fixture(autouse=True)
def _fresh():
    S.reset()
    yield
    S.reset()


def test_idle_chat_stays_on_its_home_slot():
    for _ in range(3):
        with S.claim("chat-a", 8) as slot:
            assert slot == S.home_slot("chat-a", 8)


def test_concurrent_checks_of_one_chat_take_distinct_slots():
    held, taken = [], []
    for _ in range(8):
        cm = S.claim("chat-a", 8)
        taken.append(cm.__enter__())
        held.append(cm)
    assert sorted(taken) == list(range(8))
    for cm in held:
        cm.__exit__(None, None, None)


def test_overflow_is_deterministic_and_starts_at_home():
    home = S.home_slot("chat-a", 8)
    with S.claim("chat-a", 8) as a, S.claim("chat-a", 8) as b:
        assert a == home and b == (home + 1) % 8


def test_all_slots_busy_queues_a_new_chat_on_its_home_slot():
    cms = [S.claim("chat-a", 4) for _ in range(4)]
    for cm in cms:
        cm.__enter__()
    with S.claim("chat-b", 4) as slot:
        assert slot == S.home_slot("chat-b", 4)
    for cm in cms:
        cm.__exit__(None, None, None)


def test_slot_is_released_after_an_error():
    try:
        with S.claim("chat-a", 8):
            raise RuntimeError("judge down")
    except RuntimeError:
        pass
    with S.claim("chat-a", 8) as slot:
        assert slot == S.home_slot("chat-a", 8)


def test_threads_never_share_a_slot_while_one_is_idle():
    barrier, seen, lock = threading.Barrier(6), [], threading.Lock()

    def run():
        with S.claim("chat-a", 8) as slot:
            with lock:
                seen.append(slot)
            barrier.wait(timeout=5)

    ts = [threading.Thread(target=run) for _ in range(6)]
    [t.start() for t in ts]
    [t.join() for t in ts]
    assert len(set(seen)) == 6
