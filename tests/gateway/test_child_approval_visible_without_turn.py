"""A background child of a local chat asks while no turn runs: its card shows in the hub and an answer unblocks it.

Real owner pieces as in ``test_subagent_approval_outlives_turn``; the lease is the real dispatch lease, the
resolver is the gateway's. Before, the child got "no approval channel ... Do NOT retry" at once.
"""
import threading
from types import SimpleNamespace

import pytest

from gateway.session_authority import LiveSession, SessionAuthority
from gateway.session_contract import SessionActor, SessionRef
from tests.fixtures.storage_seed import seed_session
from tests.gateway.fixtures.storage_handles import storage_handle
from tools import approval, async_delegation as ad
from tools.approval_context import reset_current_session_key, set_current_session_key

CHAT = "local-chat-1"
KEY = f"agent:main:local:dm:{CHAT}"


@pytest.fixture()
def hub(tmp_path, monkeypatch):
    approval._gateway_queues.clear()
    monkeypatch.setenv("HERMES_HOME", str(tmp_path))
    monkeypatch.setattr(approval.approval_context, "_get_approval_mode", lambda: "manual")
    monkeypatch.setattr(approval.approval_context, "_get_approval_timeout", lambda: 5)
    monkeypatch.setattr(approval, "_presence", lambda cb=None: (None, False, True, False))
    persistence = storage_handle(tmp_path)
    ad._reset_for_tests()
    with persistence:
        seed_session(persistence, CHAT, "test")
        epoch = persistence.runtime.begin_epoch(instance_id="current")
        authority = SessionAuthority(SimpleNamespace(_draining=False), profile_id="owned",
                                     instance_id="current", epoch=epoch, persistence=persistence)
        authority.sessions[CHAT] = LiveSession(None, KEY)
        events = []
        authority.sessions[CHAT].event_stream.publish = lambda sid, payload, event_type=None: events.append(
            (event_type, payload))
        from gateway.session_approval_transport import resolver_for
        approval.set_session_transport_resolver(resolver_for(SimpleNamespace(session_authority=authority)))
        yield SimpleNamespace(authority=authority, events=events)
    approval.set_session_transport_resolver(None)
    ad.interrupt_all()
    ad._reset_for_tests()
    approval._gateway_queues.clear()


def _child_asking_after_the_turn(out, asked, done):
    def child():
        assert asked.wait(5)
        token = set_current_session_key(KEY)
        try:
            out.append(approval.check_execute_code_guard("print('safe test')", "local"))
        finally:
            reset_current_session_key(token)
            done.set()
        return {"status": "completed"}
    return child


def _dispatch(child):
    token = set_current_session_key(KEY)
    try:
        approval.register_gateway_notify(KEY, lambda data: None)  # the parent's turn, with no background transport
        assert ad.dispatch_async_delegation(goal="g", context=None, toolsets=None, role="leaf", model=None,
                                            session_key=KEY, runner=child)["status"] == "dispatched"
        approval.unregister_gateway_notify(KEY)  # the turn is over
    finally:
        reset_current_session_key(token)


def _wait(predicate, what):
    pause = threading.Event()
    for _ in range(100):
        if predicate():
            return
        pause.wait(0.05)
    raise AssertionError(what)


@pytest.mark.asyncio
async def test_the_card_shows_in_the_hub_and_an_answer_unblocks_the_child(hub):
    out, asked, done = [], threading.Event(), threading.Event()
    _dispatch(_child_asking_after_the_turn(out, asked, done))
    asked.set()
    _wait(lambda: any(t == "approval.request" for t, _ in hub.events), "the card must reach the chat's viewers")
    (_, prompt), = [e for e in hub.events if e[0] == "approval.request"]
    assert prompt["kind"] == "approval"
    assert not done.is_set()

    ref, actor = SessionRef("owned", CHAT), SessionActor(
        "human", "owned", frozenset({"session:read", "session:approve"}), "viewer")
    await hub.authority.attach(actor, ref)
    from gateway.session_persistence import authority_persistence
    generation = authority_persistence(hub.authority).sessions.get(CHAT).runtime_generation
    result = await hub.authority.respond(actor, ref, generation, prompt["prompt_id"], {"choice": "once"})
    assert result["status"] == "resolved"
    assert done.wait(5)
    assert out[0]["approved"] is True


def test_an_unanswered_card_expires_as_a_retryable_timeout(hub, monkeypatch):
    monkeypatch.setattr(approval.approval_context, "_get_approval_timeout", lambda: 0.3)
    out, asked, done = [], threading.Event(), threading.Event()
    _dispatch(_child_asking_after_the_turn(out, asked, done))
    asked.set()
    assert done.wait(5)
    assert any(t == "approval.request" for t, _ in hub.events)
    assert out[0]["outcome"] == "timeout"
    assert "not a denial" in out[0]["message"] and "may retry" in out[0]["message"]
