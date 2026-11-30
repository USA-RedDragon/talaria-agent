"""A gateway turn that still ends on a transient provider error after the agent's retry window is resumed
automatically (a queued continuation in the chat's FIFO), a bounded number of times, instead of waiting for
the user to type again. Non-transient failures and finished turns schedule nothing."""
from __future__ import annotations

import asyncio
from types import SimpleNamespace

import pytest

from agent.transient_resume import RESUME_TEXT
from gateway.config import Platform

TRANSIENT = {"failed": True, "failure_reason": "timeout", "failure_retryable": True, "messages": []}
OVERLOADED = {"failed": True, "failure_reason": "overloaded", "failure_retryable": True, "messages": []}
AUTH = {"failed": True, "failure_reason": "auth_permanent", "failure_retryable": False, "messages": []}
OK = {"failed": False, "final_response": "done", "messages": []}


class _Runner:
    def __init__(self, attempts=3, delay=60.0):
        self.adapter = SimpleNamespace(supports_async_delivery=True)
        self._transient_resume_settings = (attempts, delay)

    def _adapter_for_source(self, source):
        return self.adapter


def _source(platform=Platform.TELEGRAM):
    return SimpleNamespace(platform=platform, chat_id="c1", thread_id=None)


def _event(text="hello", internal=False):
    return SimpleNamespace(text=text, internal=internal)


@pytest.fixture()
def wakes(monkeypatch):
    calls, sleeps = [], []
    from gateway import session_automation, transient_turn_resume

    async def fake_admit(runner, adapter, source, text, producer, metadata=None):
        calls.append((text, producer, metadata))
        return True

    async def fake_sleep(seconds):
        sleeps.append(seconds)

    monkeypatch.setattr(session_automation, "admit_route_wake", fake_admit)
    monkeypatch.setattr(transient_turn_resume, "_sleep", fake_sleep)
    return SimpleNamespace(calls=calls, sleeps=sleeps)


async def _settle(runner):
    for task in list(getattr(runner, "_transient_resume_tasks", {}).values()):
        await task


def test_transient_failure_schedules_one_resume_that_runs(wakes):
    from gateway.transient_turn_resume import note_turn_end

    async def go():
        runner = _Runner()
        wait = note_turn_end(runner, _event(), _source(), "k1", TRANSIENT)
        assert wait == 60.0
        await _settle(runner)
        return runner

    asyncio.run(go())
    assert wakes.sleeps == [60.0]
    assert len(wakes.calls) == 1
    text, producer, metadata = wakes.calls[0]
    assert text == RESUME_TEXT and producer == "transient-resume"
    assert metadata["display_kind"] == "internal_notification"


def test_resumes_are_bounded_and_back_off(wakes):
    from gateway.transient_turn_resume import note_turn_end

    async def go():
        runner = _Runner(attempts=3, delay=60.0)
        waits = [note_turn_end(runner, _event(), _source(), "k1", TRANSIENT)]
        await _settle(runner)
        for _ in range(3):
            waits.append(note_turn_end(runner, _event(RESUME_TEXT, internal=True), _source(), "k1", OVERLOADED))
            await _settle(runner)
        return waits

    waits = asyncio.run(go())
    assert waits == [60.0, 120.0, 240.0, None]
    assert len(wakes.calls) == 3


def test_a_human_message_or_a_success_resets_the_budget(wakes):
    from gateway.transient_turn_resume import note_turn_end

    async def go():
        runner = _Runner(attempts=1, delay=10.0)
        first = note_turn_end(runner, _event(), _source(), "k1", TRANSIENT)
        await _settle(runner)
        spent = note_turn_end(runner, _event(RESUME_TEXT, internal=True), _source(), "k1", TRANSIENT)
        human = note_turn_end(runner, _event("Hello?"), _source(), "k1", TRANSIENT)
        await _settle(runner)
        note_turn_end(runner, _event(RESUME_TEXT, internal=True), _source(), "k1", OK)
        after_ok = note_turn_end(runner, _event(RESUME_TEXT, internal=True), _source(), "k1", TRANSIENT)
        await _settle(runner)
        return first, spent, human, after_ok

    assert asyncio.run(go()) == (10.0, None, 10.0, 10.0)


def test_non_transient_and_successful_turns_schedule_nothing(wakes):
    from gateway.transient_turn_resume import note_turn_end

    async def go():
        runner = _Runner()
        out = [note_turn_end(runner, _event(), _source(), "k1", AUTH),
               note_turn_end(runner, _event(), _source(), "k1", OK),
               note_turn_end(runner, _event(), _source(), "k1", {**TRANSIENT, "interrupted": True}),
               note_turn_end(runner, _event(), _source(Platform.API_SERVER), "k2", TRANSIENT),
               note_turn_end(_Runner(attempts=0), _event(), _source(), "k3", TRANSIENT)]
        await _settle(runner)
        return out

    assert asyncio.run(go()) == [None] * 5
    assert wakes.calls == []


def test_a_new_turn_end_cancels_a_pending_resume(wakes, monkeypatch):
    from gateway import transient_turn_resume
    from gateway.transient_turn_resume import note_turn_end

    async def go():
        runner = _Runner()
        gate = asyncio.Event()

        async def blocking_sleep(seconds):
            await gate.wait()
        monkeypatch.setattr(transient_turn_resume, "_sleep", blocking_sleep)
        note_turn_end(runner, _event(), _source(), "k1", TRANSIENT)
        pending = runner._transient_resume_tasks["k1"]
        await asyncio.sleep(0)
        note_turn_end(runner, _event("new question"), _source(), "k1", OK)
        await asyncio.sleep(0)
        return pending.cancelled()

    assert asyncio.run(go()) is True
    assert wakes.calls == []


def test_classic_route_falls_back_to_an_internal_event(monkeypatch):
    from gateway import session_automation, transient_turn_resume, wake
    from gateway.transient_turn_resume import note_turn_end
    admitted = []

    async def no_route(*a, **k):
        return False

    async def fake_internal(adapter, event):
        admitted.append(event)

    async def no_sleep(seconds):
        return None

    monkeypatch.setattr(session_automation, "admit_route_wake", no_route)
    monkeypatch.setattr(wake, "admit_internal_event", fake_internal)
    monkeypatch.setattr(transient_turn_resume, "_sleep", no_sleep)

    async def go():
        runner = _Runner()
        note_turn_end(runner, _event(), _source(), "k1", TRANSIENT)
        await _settle(runner)

    asyncio.run(go())
    assert len(admitted) == 1 and admitted[0].text == RESUME_TEXT and admitted[0].internal is True


def test_run_turn_hands_every_finished_turn_to_the_resume_scheduler():
    import inspect
    from gateway import run_turn
    src = inspect.getsource(run_turn)
    assert "note_turn_end(" in src
