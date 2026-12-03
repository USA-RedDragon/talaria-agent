"""A reply that is only a silence marker is no reply on every surface, not just Bot Chat.

The Talaria hub rendered a ``[SILENT]`` assistant bubble after an agent-message wake: the marker
was stored as the assistant row (the machinery quiet exit wrote it, and a model may emit it) and
the stored-row projection, the live completion text and the stream deltas all showed it.
"""

import contextlib
from types import SimpleNamespace

import pytest

import tui_gateway.server as srv

MARKERS = ["[SILENT]", "[silent]", " [ Silent ] \n", "SILENT", "no_reply", "NO REPLY", "*NO_REPLY*"]


@pytest.mark.parametrize("marker", MARKERS)
def test_stored_marker_row_is_not_projected_for_display(marker):
    history = [
        {"role": "user", "content": "[Agent message am_1 from x]\nfyi", "display_kind": "internal_notification"},
        {"role": "assistant", "content": marker},
    ]
    assert [m["role"] for m in srv._history_to_messages(history)] == ["user"]


def test_prose_that_mentions_a_marker_is_still_projected():
    prose = "[SILENT] is the marker, here is the answer."
    out = srv._history_to_messages([{"role": "user", "content": "q"}, {"role": "assistant", "content": prose}])
    assert out[-1]["text"] == prose


def _session(title="Scratch"):
    return {"pending_title": None, "session_key": "k", "history_lock": contextlib.nullcontext(),
            "agent": SimpleNamespace(_session_title_hint=title)}


def _turn(result, title="Scratch"):
    return SimpleNamespace(
        result=result, agent=SimpleNamespace(_session_title_hint=title), terminal_callback=None,
        receipt_committed=True, receipt_attempted=False, marker_key="", error_retained=False,
        error_detail="", prompt_text="ping")


@pytest.mark.parametrize("marker", MARKERS)
def test_completion_text_is_empty_on_a_plain_session(monkeypatch, marker):
    monkeypatch.setattr(srv, "_get_usage", lambda _agent: {})
    monkeypatch.setattr(srv, "render_message", lambda _text, _cols: None)
    monkeypatch.setattr(srv, "_clear_inflight_turn", lambda _session: None)
    monkeypatch.setattr(srv, "_session_live_title", lambda _s, _k: "Scratch")
    payload, _, status = srv._complete_turn_payload(_session(), _turn({"final_response": marker}), None, 80)
    assert (status, payload["text"]) == ("complete", "")


def test_failed_turn_text_is_still_delivered(monkeypatch):
    monkeypatch.setattr(srv, "_get_usage", lambda _agent: {})
    monkeypatch.setattr(srv, "render_message", lambda _text, _cols: None)
    monkeypatch.setattr(srv, "_session_live_title", lambda _s, _k: "Scratch")
    failed = {"final_response": "NO_REPLY", "error": "provider failed", "failed": True}
    payload, _, status = srv._complete_turn_payload(_session(), _turn(failed), None, 80)
    assert (status, payload["text"]) == ("error", "NO_REPLY")


def test_stream_never_shows_a_marker_on_a_plain_session(monkeypatch):
    events = []
    monkeypatch.setattr(srv, "_emit", lambda event, _sid, payload=None: events.append((event, payload)))
    monkeypatch.setattr(srv, "_load_interim_assistant_messages", lambda: False)
    monkeypatch.setattr(srv, "_session_live_title", lambda _s, _k: "Scratch")
    monkeypatch.setattr(srv, "_start_usage_ticker", lambda _sid, _agent: (
        SimpleNamespace(set=lambda: None), SimpleNamespace(join=lambda: None)))

    def run_conversation(_message, **kwargs):
        for chunk in ("[SIL", "ENT]"):
            kwargs["stream_callback"](chunk)
        return {"final_response": "[SILENT]"}

    agent = SimpleNamespace(_session_title_hint="Scratch", run_conversation=run_conversation)
    session = {**_session(), "agent": agent}
    st = srv._TurnRun(agent=agent, one_turn_restore=None, terminal_callback=None, receipt_committed=True)
    srv._invoke_agent("sid", session, st, "ping", "ping", None, [], None, None)
    assert [p["text"] for e, p in events if e == "message.delta"] == []
