"""``companion.*`` RPCs over the real handlers, and the Companion chat's refusal of prompt turns."""
from __future__ import annotations

import asyncio
from datetime import datetime
from zoneinfo import ZoneInfo

import pytest

from cron import companion, companion_chat
from hermes_constants import get_hermes_home


@pytest.fixture
def server():
    from tui_gateway import server
    return server


@pytest.fixture
def note_id():
    home = get_hermes_home()
    store_dir = home / "companion"
    store = companion.load_store(store_dir)
    store["items"]["a1"] = {
        "id": "a1", "kind": "open_loop", "description": "Ship the RF board order", "session_id": "s1",
        "title": "RF board", "first_seen": "2026-11-29T10:00:00-06:00", "last_seen": "2026-11-29T10:00:00-06:00",
        "end_date": "2026-12-30", "status": "open"}
    companion.save_store(store_dir, store)
    return companion_chat.deliver_note(home, "Order the board. [ref a1]\nWhy: you said so.",
                                       now=datetime(2026, 12, 5, 12, tzinfo=ZoneInfo("America/Chicago")))


def _call(server, method, **params):
    return server._methods[method]("r1", params)


def test_every_companion_method_is_registered_with_a_contract(server):
    from tui_gateway.contracts import METHODS
    for name in ("state", "act", "reply", "fresh", "settings"):
        assert f"companion.{name}" in server._methods and f"companion.{name}" in METHODS


def test_state_act_reply_settings_round_trip(server, note_id):
    state = _call(server, "companion.state")["result"]
    assert state["notes"][note_id] == {"state": "open", "state_text": "", "chat_id": None, "chat_title": None}
    assert state["threads"][0]["id"] == "a1"

    acted = _call(server, "companion.act", note_id=note_id, action="snooze", until="2026-12-24")["result"]
    assert (acted["state"], acted["state_text"]) == ("snoozed", "Snoozed until Thu Dec 24")

    first = _call(server, "companion.reply", note_id=note_id)["result"]
    assert first["created"] is True
    assert _call(server, "companion.reply", note_id=note_id)["result"] == {**first, "created": False}

    fresh = _call(server, "companion.fresh")["result"]
    assert fresh["title"] == "Companion: new chat" and fresh["session_id"] != first["session_id"]

    updated = _call(server, "companion.settings", daily_cap=5, quiet_add=["chess"])["result"]
    assert updated["settings"]["daily_cap"] == 5 and updated["quiet"] == ["chess"]


def test_unknown_note_is_an_error_frame(server, note_id):
    reply = _call(server, "companion.act", note_id="nope", action="done")
    assert reply["error"]["code"] == 4400


def test_authority_refuses_a_prompt_for_the_companion_chat():
    from gateway.session_authority import SessionAuthority
    from gateway.session_contract import SessionRef, Submission
    from persistence.core.errors import AuthorityRefusal
    request = Submission("req", SessionRef("p", "companion"), {"text": "hi"}, "queue")
    with pytest.raises(AuthorityRefusal) as refused:
        asyncio.run(SessionAuthority.submit(None, None, request))
    assert refused.value.reason == "companion_notes_only"


def test_prompt_submit_refuses_the_companion_chat(server):
    refused = server._companion_chat_refusal("r1", {"session_key": "companion"})
    assert refused["error"]["data"] == {"reason": "companion_notes_only"}
    assert server._companion_chat_refusal("r1", {"session_key": "other"}) is None
