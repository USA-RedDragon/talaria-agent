"""A burst of reviews wider than the judge's slots queues and finishes; it does not become manual cards.

2026-12-16, Katelyn's instance: 20 subagents started at once; the self-hosted judge (``-np 16``) served 16 and the
rest waited for a slot inside the review's 15 s deadline, so 17 and up timed out and went to the user as cards.
Waiting for a slot is not a slow judge: the wait gets its own bound and only generation counts against the deadline.
Real review path and slot choice; only the model call (``call_llm``) is a fake server with a fixed slot count.
Times are scaled down (0.4 s of generation, a 0.9 s deadline) with the same shape: 40 requests on 16 slots take three
waves, so the last wave waits longer than the deadline.
"""

from __future__ import annotations

import re
import threading
import time
from types import SimpleNamespace

import pytest

from tools import approval_automode as A
from tools import approval_judge_slots
from tools.approval_context import reset_current_session_key, set_current_session_key

SLOTS, GENERATION_S, DEADLINE_S = 16, 0.4, 0.9


class FakeJudge:
    """llama-server in miniature: ``slots`` requests generate at once, the rest wait for a slot."""

    def __init__(self, slots: int = SLOTS, generation_s: float = GENERATION_S, error: Exception | None = None):
        self.slots, self.busy, self.peak = slots, 0, 0
        self.free = threading.Semaphore(slots)
        self.generation_s, self.error = generation_s, error
        self.lock = threading.Lock()
        self.started: list[tuple[str, int]] = []  # (chat, n) in the order a slot began serving

    def idle(self) -> int:
        """What ``/slots`` shows: the slots not generating."""
        with self.lock:
            return max(0, self.slots - min(self.busy, self.slots))

    def __call__(self, **kwargs):
        if self.error is not None:
            raise self.error
        from tools.approval_context import get_current_session_key
        text = " ".join(m["content"] for m in kwargs["messages"])
        n = int(re.findall(r"echo (\d+)", text)[-1])
        with self.lock:
            self.busy += 1
            self.peak = max(self.peak, self.busy)
        try:
            with self.free:
                with self.lock:
                    self.started.append((get_current_session_key(default=""), n))
                time.sleep(self.generation_s)
        finally:
            with self.lock:
                self.busy -= 1
        return SimpleNamespace(choices=[SimpleNamespace(message=SimpleNamespace(content="<block>no</block>"))],
                               usage=None)


@pytest.fixture
def server(monkeypatch):
    import agent.auxiliary_client as aux

    fake = FakeJudge()
    monkeypatch.setattr(aux, "call_llm", fake)
    monkeypatch.setattr(A, "_config", lambda: {"judge_slots": SLOTS})
    monkeypatch.setattr(A, "_self_hosted_target", lambda route: None)
    monkeypatch.setattr(A, "_served_window", lambda route: ("m", 786432))
    monkeypatch.setattr(A, "_stage_route", lambda stage: {"provider": "custom", "model": "m", "base_url": "http://j/v1"})
    monkeypatch.setattr(A, "_check_not_truncated", lambda *a, **k: None)
    monkeypatch.setattr(A.approval_judge_route, "note_used", lambda route: None)
    monkeypatch.setattr(A, "REVIEW_BUDGET_S", DEADLINE_S)
    monkeypatch.setattr(A, "REVIEW_RETRY_BACKOFF_S", 0.05)
    monkeypatch.setattr(A, "_local_falls_back", lambda: False)
    A.set_complete_override(None)
    approval_judge_slots.reset()
    try:
        from tools import approval_judge_queue
        approval_judge_queue.reset()
    except ImportError:
        pass
    yield fake
    approval_judge_slots.reset()


def _burst(plan: list[tuple[str, int]]) -> list:
    """Start one review per (chat, n), in order, all at once; the verdicts in the same order."""
    out: list = [None] * len(plan)

    def run(i: int, chat: str, n: int) -> None:
        review = A.build_input("terminal", {"command": f"echo {n}"}, messages=[], root_messages=None,
                               delegated_goal=None, cwd=None)
        token = set_current_session_key(chat)
        try:
            out[i] = A.review_input(review)
        finally:
            reset_current_session_key(token)

    threads = []
    for i, (chat, n) in enumerate(plan):
        t = threading.Thread(target=run, args=(i, chat, n))
        t.start()
        threads.append(t)
        time.sleep(0.01)  # arrival order is the plan's order
    for t in threads:
        t.join(30)
    return out


def test_a_burst_of_40_reviews_on_16_slots_finishes_with_no_card(server, caplog):
    caplog.set_level("WARNING")
    plan = [(f"chat-{i % 3}", i) for i in range(40)]
    verdicts = _burst(plan)
    assert all(v is not None for v in verdicts)
    asked = [v for v in verdicts if v.decision == "unsure"]
    assert not asked, f"{len(asked)} of 40 reviews went to the user: {asked[0].reason if asked else ''}"
    assert all(v.decision == "allow" for v in verdicts)
    assert not [r for r in caplog.records if "no verdict within" in r.getMessage()], "a wait for a slot was a timeout"
    assert len(server.started) == 40


def test_no_more_than_16_requests_are_on_the_judge_at_once(server, monkeypatch):
    """No more than 16 requests are on the server at once; the others wait on the client."""
    peak, now, lock = [0], [0], threading.Lock()
    inner = server.__call__

    def counting(**kw):
        with lock:
            now[0] += 1
            peak[0] = max(peak[0], now[0])
        try:
            return inner(**kw)
        finally:
            with lock:
                now[0] -= 1

    import agent.auxiliary_client as aux
    monkeypatch.setattr(aux, "call_llm", counting)
    _burst([(f"chat-{i % 3}", i) for i in range(40)])
    assert peak[0] <= SLOTS


def test_chats_share_the_judge_fairly_one_lane_cannot_starve_the_others(server):
    """Chat A sends 24 reviews first, B and C send 8 each right after. A's first 16 fill the judge; of the 24 that
    wait, the chats take turns, so B and C start in the first turn of the queue (a plain FIFO would start B at
    position 24, after all of A's)."""
    plan = [("chat-a", i) for i in range(24)] + [("chat-b", 100 + i) for i in range(8)] \
        + [("chat-c", 200 + i) for i in range(8)]
    verdicts = _burst(plan)
    assert all(v.decision == "allow" for v in verdicts)
    order = server.started
    second_wave = [c for c, _n in order[SLOTS:2 * SLOTS]]  # served by the queue's turns, not by arrival
    assert second_wave.count("chat-b") >= 4 and second_wave.count("chat-c") >= 4, second_wave


def test_a_judge_that_is_really_down_still_asks_the_user_promptly(monkeypatch, server):
    server.error = ConnectionError("connection refused")
    t0 = time.monotonic()
    verdicts = _burst([("chat-a", 1)])
    assert verdicts[0].decision == "unsure"
    assert verdicts[0].detail.get("unavailable") == "transient"
    assert time.monotonic() - t0 < 2.0


def test_a_wait_past_the_queue_bound_says_why_and_is_not_a_judge_timeout(monkeypatch, server, caplog):
    """A judge saturated for longer than the queue bound: the card names the queue, not a slow judge."""
    caplog.set_level("WARNING")
    server.generation_s = 0.6
    server.free = threading.Semaphore(2)
    monkeypatch.setattr(A, "_config", lambda: {"judge_slots": 2, "judge_queue_wait_s": 0.3})
    verdicts = _burst([("chat-a", 1), ("chat-a", 2), ("chat-b", 3)])
    waits = [v for v in verdicts if v.decision == "unsure"]
    assert len(waits) == 1
    assert waits[0].detail.get("unavailable") == "queue"
    assert "queue" in waits[0].reason and "checked again" in waits[0].reason
    assert not [r for r in caplog.records if "no verdict within" in r.getMessage()]
    assert sorted(v.decision for v in verdicts) == ["allow", "allow", "unsure"]


def test_a_held_card_from_a_full_queue_re_reviews_once_the_judge_has_room(monkeypatch, server):
    from tools import approval_judge_queue as Q

    calls = []
    verdict = A.Verdict("allow", stage=1)
    monkeypatch.setattr(A, "review", lambda *a, **k: calls.append(1) or verdict)
    watch = A.HeldReview("terminal", {"command": "echo 1"}, agent=None, cwd=None, recheck_when_free=True)
    watch.RECHECK_S = 0.0
    hold = Q.admit("chat-a", 1)
    hold.__enter__()  # the judge is full
    assert watch.tick() is False and not calls
    hold.__exit__(None, None, None)  # it has room again
    deadline = time.monotonic() + 5
    while not watch.tick() and time.monotonic() < deadline:
        time.sleep(0.02)
    assert watch.cleared is verdict and calls == [1]


def test_a_held_card_of_any_other_kind_does_not_poll_the_judge(monkeypatch, server):
    calls = []
    monkeypatch.setattr(A, "review", lambda *a, **k: calls.append(1))
    watch = A.HeldReview("terminal", {"command": "echo 1"}, agent=None, cwd=None)
    watch.RECHECK_S = 0.0
    for _ in range(3):
        assert watch.tick() is False
        time.sleep(0.02)
    assert not calls


def _serve(monkeypatch, fake, *, props_slots=SLOTS):
    """No ``approvals.judge_slots`` at all: the judge is a self-hosted llama-server whose /props and /slots are fake."""
    from tools import approval_judge_queue as Q

    monkeypatch.setattr(A, "_config", dict)
    monkeypatch.setattr(A, "_self_hosted_target", lambda route: ("http://judge:8080/v1", "m", "", "custom"))
    Q._probed.clear()

    def get_json(url, api_key):
        if url.endswith("/props"):
            return {"total_slots": props_slots}
        if url.endswith("/slots"):
            return [{"id": i, "is_processing": i >= fake.idle()} for i in range(props_slots)]
        raise OSError(url)

    monkeypatch.setattr(Q, "_get_json", get_json)


def test_with_no_config_the_slot_count_comes_from_the_servers_props(monkeypatch, server, caplog):
    caplog.set_level("WARNING")
    _serve(monkeypatch, server)
    verdicts = _burst([(f"chat-{i % 3}", i) for i in range(40)])
    assert [v.decision for v in verdicts] == ["allow"] * 40
    assert not [r for r in caplog.records if "no verdict within" in r.getMessage()]
    assert server.peak <= SLOTS


def test_a_server_that_does_not_say_gets_the_conservative_default(monkeypatch, server):
    from tools import approval_judge_queue as Q

    monkeypatch.setattr(A, "_config", dict)
    monkeypatch.setattr(A, "_self_hosted_target", lambda route: None)
    monkeypatch.setattr(Q, "_get_json", lambda *a: (_ for _ in ()).throw(OSError("no /props")))
    assert A._judge_capacity({}, None) == (A.DEFAULT_JUDGE_PARALLEL, False)
    assert A._judge_capacity({}, ("http://x/v1", "m", "", "custom")) == (A.DEFAULT_JUDGE_PARALLEL, False)
    monkeypatch.setattr(A, "_config", lambda: {"judge_slots": 4})
    assert A._judge_capacity({}, None) == (4, False)
    assert A._judge_capacity({}, ("http://x/v1", "m", "", "custom")) == (4, True)


def test_two_instances_sharing_one_16_slot_judge_never_overfill_it(monkeypatch, server):
    """Jacob's and Katelyn's gateways: each its own queue (cap 16 apiece) on one judge. The server's /slots
    keeps the sum at 16, so no request waits inside the server and none is a card."""
    from tools import approval_judge_queue as Q

    queues = [Q.Queue(), Q.Queue()]
    gate = lambda: server.idle()
    verdicts, lock = [], threading.Lock()

    def one(i):
        with queues[i % 2].admit(f"chat-{i % 3}", SLOTS, 30, gate=gate):
            server(messages=[{"content": f"echo {i}"}])
        with lock:
            verdicts.append(i)

    threads = [threading.Thread(target=one, args=(i,)) for i in range(40)]
    for t in threads:
        t.start()
    for t in threads:
        t.join(60)
    assert len(verdicts) == 40
    assert server.peak <= SLOTS, server.peak
