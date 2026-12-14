"""The hub's Stop reaches the owning agent through the gateway's ``process.kill`` handler.

The hub calls ``gateway.session_ancillary.kill_process``, not the TUI handler. That handler used to call the
registry's plain ``kill_process``, which marks the completion read, so the agent that owned the job was never told.
Real registry and a real process; the handler's session lookup is the only stub.
"""

import asyncio
import queue
import time
from types import SimpleNamespace

import pytest

from gateway import session_ancillary
from tests.tools.test_delegate_child_wait import _clean_state, _completions, seams
from tests.tools.test_hub_stop_notice import (
    KEY, SID, _assert_stop_text, _empty_queue, _job, _published, _queued,
)
from tools.process_registry import process_registry
from tools.process_registry_notifications import format_process_notification

pytestmark = [pytest.mark.platforms("linux"), pytest.mark.live_system_guard_bypass]


def _hub_stop(monkeypatch, session):
    """What the hub's Activity Stop sends: process.kill for one process of the chat."""
    monkeypatch.setattr(session_ancillary, "_owned_targets",
                        lambda connection, ref, params, *, select: (process_registry, [session.id]))
    monkeypatch.setattr(session_ancillary, "_tell_chat_of_stop", lambda authority, ref, event: told.append(event))
    ref = SimpleNamespace(session_id="chat")
    connection = SimpleNamespace(authority=SimpleNamespace())
    return asyncio.run(session_ancillary.kill_process(connection, ref, {"session_id": "chat", "process_id": session.id}))


told = []  # what the gateway is handed to tell the chat (tests/gateway/test_hub_stop_turn.py runs the real delivery)


@pytest.fixture(autouse=True)
def _no_told():
    told.clear()


def test_user_stop_of_a_notify_on_complete_job_notifies_the_idle_owner_once(monkeypatch):
    session = _job()
    result = _hub_stop(monkeypatch, session)
    assert result["status"] == "killed"
    assert result["termination_source"] == "the user from the hub"
    events = list(told)
    assert len(events) == 1 and events[0]["owner_task_id"] == KEY
    assert process_registry.is_completion_consumed(session.id)  # the gateway delivers it, no watcher repeats it
    text = format_process_notification(events[0])
    _assert_stop_text(text, ran="0s")
    assert text.startswith(f"[IMPORTANT: Background process {session.id} stopped by the user from the hub")
    time.sleep(1.0)
    assert _queued(session) == []  # once


def test_user_stop_of_a_job_without_notify_on_complete_still_notifies(monkeypatch):
    session = _job(notify=False)
    _hub_stop(monkeypatch, session)
    events = list(told)
    assert len(events) == 1 and events[0]["completion_reason"] == "killed"


def test_an_agents_own_kill_does_not_notify_it():
    session = _job()
    result = process_registry.kill_process(session.id)
    assert result["termination_source"] == "process.kill"
    time.sleep(1.0)
    assert _queued(session) == []


def test_user_stop_of_a_handed_off_job_wakes_the_parent(monkeypatch):
    session = _job(owner=SID)
    process_registry.keep_for_parent(session.id, from_owner=SID, to_owner=KEY, to_task_id=KEY, to_session_key=KEY,
                                     note="left running by subagent; kept for you")
    _hub_stop(monkeypatch, session)
    events = list(told)
    assert len(events) == 1 and events[0]["owner_task_id"] == KEY
    text = format_process_notification(events[0])
    assert "Handed off to you by a subagent" in text
    _assert_stop_text(text, ran="0s")


def test_a_process_the_chat_does_not_own_is_refused(monkeypatch):
    session = _job()
    monkeypatch.setattr(session_ancillary, "_owned_targets", lambda *a, **k: (process_registry, []))
    with pytest.raises(session_ancillary.AuthorityRefusal):
        asyncio.run(session_ancillary.kill_process(None, SimpleNamespace(session_id="chat"),
                                                   {"session_id": "chat", "process_id": session.id}))
    process_registry.kill_process(session.id)
