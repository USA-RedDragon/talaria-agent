"""A self-hosted judge with several slots gets each chat's reviews on one slot (``approvals.judge_slots``), so a
chat's reviews share their cached prompt prefix and a busy chat cannot spread over every slot."""

from __future__ import annotations

from types import SimpleNamespace

import pytest

from tools import approval_automode as A
from tools.approval_context import reset_current_session_key, set_current_session_key


@pytest.fixture
def calls(monkeypatch):
    import agent.auxiliary_client as aux

    seen = []

    def call_llm(**kwargs):
        seen.append(kwargs)
        return SimpleNamespace(choices=[SimpleNamespace(message=SimpleNamespace(content="ok"))], usage=None)

    monkeypatch.setattr(aux, "call_llm", call_llm)
    monkeypatch.setattr(A, "_stage_route", lambda stage: {"provider": "custom", "model": "m", "base_url": "http://j/v1"})
    monkeypatch.setattr(A, "_check_not_truncated", lambda *a, **k: None)
    monkeypatch.setattr(A.approval_judge_route, "note_used", lambda route: None)
    A.set_complete_override(None)
    return seen


def _ask(session_key, cfg, monkeypatch, *, self_hosted=True):
    monkeypatch.setattr(A, "_config", lambda: cfg)
    monkeypatch.setattr(A, "_served_window", lambda route: ("m", 24576) if self_hosted else None)
    token = set_current_session_key(session_key)
    try:
        A._complete(1, "sys", "user", 16)
    finally:
        reset_current_session_key(token)


def test_a_chat_always_gets_the_same_slot_within_range(calls, monkeypatch):
    for _ in range(3):
        _ask("chat-a", {"judge_slots": 8}, monkeypatch)
    slots = {c["extra_body"]["id_slot"] for c in calls}
    assert len(slots) == 1 and 0 <= slots.pop() < 8


def test_chats_spread_over_all_slots(calls, monkeypatch):
    for i in range(200):
        _ask(f"chat-{i}", {"judge_slots": 8}, monkeypatch)
    assert {c["extra_body"]["id_slot"] for c in calls} == set(range(8))


def test_off_by_default(calls, monkeypatch):
    _ask("chat-a", {}, monkeypatch)
    assert "id_slot" not in (calls[0].get("extra_body") or {})


def test_no_pin_without_a_session(calls, monkeypatch):
    _ask("", {"judge_slots": 8}, monkeypatch)
    assert "id_slot" not in (calls[0].get("extra_body") or {})


def test_hosted_judge_gets_no_slot(calls, monkeypatch):
    _ask("chat-a", {"judge_slots": 8}, monkeypatch, self_hosted=False)
    assert "id_slot" not in (calls[0].get("extra_body") or {})


@pytest.mark.parametrize("bad", ["x", -3, None, True])
def test_a_bad_setting_means_no_pin(calls, monkeypatch, bad):
    _ask("chat-a", {"judge_slots": bad}, monkeypatch)
    assert "id_slot" not in (calls[0].get("extra_body") or {})


def test_concurrent_reviews_of_one_chat_use_different_slots(calls, monkeypatch):
    import threading
    gate, lock = threading.Barrier(4), threading.Lock()
    import agent.auxiliary_client as aux

    def call_llm(**kwargs):
        with lock:
            calls.append(kwargs)
        gate.wait(timeout=5)
        return SimpleNamespace(choices=[SimpleNamespace(message=SimpleNamespace(content="ok"))], usage=None)

    monkeypatch.setattr(aux, "call_llm", call_llm)
    monkeypatch.setattr(A, "_config", lambda: {"judge_slots": 8})
    monkeypatch.setattr(A, "_served_window", lambda route: ("m", 24576))

    def run():
        token = set_current_session_key("chat-a")
        try:
            A._complete(1, "sys", "user", 16)
        finally:
            reset_current_session_key(token)

    ts = [threading.Thread(target=run) for _ in range(4)]
    [t.start() for t in ts]
    [t.join() for t in ts]
    assert len({c["extra_body"]["id_slot"] for c in calls}) == 4
