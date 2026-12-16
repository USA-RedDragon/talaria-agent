"""The judge admission queue: capacity, fair order, its own wait bound, and the held card's re-check."""

from __future__ import annotations

import threading
import time

import pytest

from tools import approval_judge_queue as Q


@pytest.fixture(autouse=True)
def _fresh():
    Q.reset()
    yield
    Q.reset()


def test_calls_up_to_the_slot_count_pass_at_once():
    cms = [Q.admit("a", 3) for _ in range(3)]
    t0 = time.monotonic()
    for cm in cms:
        cm.__enter__()
    assert time.monotonic() - t0 < 0.2
    assert not Q.is_free()
    for cm in cms:
        cm.__exit__(None, None, None)
    assert Q.is_free()


def test_the_next_call_waits_for_a_release_and_the_wait_is_counted():
    hold = Q.admit("a", 1)
    hold.__enter__()
    waited = Q.Waited()
    token = Q.current_waited.set(waited)
    got = []

    def run():
        ctx_token = Q.current_waited.set(waited)
        try:
            with Q.admit("b", 1, bound=5):
                got.append(time.monotonic())
        finally:
            Q.current_waited.reset(ctx_token)

    t = threading.Thread(target=run)
    t.start()
    time.sleep(0.3)
    assert not got and waited.seconds() >= 0.25  # an ongoing wait counts
    hold.__exit__(None, None, None)
    t.join(5)
    Q.current_waited.reset(token)
    assert got and 0.25 <= waited.seconds() < 2


def test_past_its_bound_a_wait_raises_queue_timeout_and_leaves_the_queue():
    hold = Q.admit("a", 1)
    hold.__enter__()
    with pytest.raises(Q.QueueTimeout):
        with Q.admit("b", 1, bound=0.1):
            pass
    assert Q.queued() == 0
    hold.__exit__(None, None, None)
    with Q.admit("c", 1, bound=0.1):  # nothing is stuck
        pass


def test_chats_take_turns_and_each_chat_is_first_come_first_served():
    hold = Q.admit("x", 1)
    hold.__enter__()
    served, lock, threads = [], threading.Lock(), []

    def run(chat, n):
        with Q.admit(chat, 1, bound=10):
            with lock:
                served.append((chat, n))

    for chat, n in [("a", 0), ("a", 1), ("a", 2), ("b", 0), ("b", 1), ("c", 0)]:
        t = threading.Thread(target=run, args=(chat, n))
        t.start()
        threads.append(t)
        time.sleep(0.03)
    assert Q.queued() == 6
    hold.__exit__(None, None, None)
    for t in threads:
        t.join(5)
    assert served == [("a", 0), ("b", 0), ("c", 0), ("a", 1), ("b", 1), ("a", 2)]


def test_a_released_place_is_given_up_when_the_call_raises():
    with pytest.raises(RuntimeError):
        with Q.admit("a", 1):
            raise RuntimeError("judge down")
    assert Q.is_free()


def test_the_slot_count_can_be_read_from_the_servers_props(monkeypatch):
    import io
    import json

    seen = []

    def fake_open(req, timeout):
        seen.append(req.full_url)
        return io.BytesIO(json.dumps({"total_slots": 16}).encode())

    monkeypatch.setattr(Q.urllib.request, "urlopen", fake_open)
    Q._probed.clear()
    assert Q.probe_slots("http://judge:8080/v1") == 16
    assert Q.probe_slots("http://judge:8080/v1") == 16  # cached
    assert seen == ["http://judge:8080/props"]


def test_an_unreachable_props_is_none_and_not_asked_again_at_once(monkeypatch):
    calls = []

    def boom(req, timeout):
        calls.append(1)
        raise OSError("refused")

    monkeypatch.setattr(Q.urllib.request, "urlopen", boom)
    Q._probed.clear()
    assert Q.probe_slots("http://down:8080/v1") is None
    assert Q.probe_slots("http://down:8080/v1") is None
    assert len(calls) == 1
