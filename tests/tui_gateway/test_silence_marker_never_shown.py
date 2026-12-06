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


# The hub's turns run in the gateway's TurnRunner, not tui_gateway.prompt_turn: its stream and
# interim callbacks publish straight to the viewer, so a bare marker painted a bubble live.

def _runner_turn(published):
    from gateway.config import Platform
    from gateway.run_turn_runner import TurnRunner
    turn = object.__new__(TurnRunner)
    turn._ctx = SimpleNamespace(
        source=SimpleNamespace(platform=Platform.LOCAL, chat_id="chat"),
        mute_notification_reply=False, scheduled_heartbeat=False,
        streaming_tts_consumer_holder=[None], stream_consumer_holder=[None],
        interim_assistant_messages_enabled=True, user_config={},
        resolve_display_setting=lambda *a: None, _run_still_current=lambda: True,
        _voice_ack_guild=[None], _native_slack_task_cards=False, progress_mode="all",
        session_id="s", progress_queue=None, _live_status_adapter=None, _live_status_mode="off",
        log_queue=None, _status_adapter=None)
    turn._runner = SimpleNamespace(config=None, _delivery_adapter_for=lambda source: None)
    turn._approval_owner = (SimpleNamespace(sessions={"s": SimpleNamespace(tool_progress_mode=None)}), "s", 1)
    turn._publish_execution = lambda kind, payload: published.append((kind, payload)) or True
    turn._schedule = lambda coro, _message: coro.close()
    return turn


def _runner_callbacks(published):
    _consumer, delta_cb, interim_cb, _want = _runner_turn(published)._setup_stream_consumer("cli")
    return delta_cb, interim_cb


def _shown(published):
    return "".join(p["text"] for kind, p in published if kind == "message.delta" and p["text"])


@pytest.mark.parametrize("chunks", [["[SIL", "ENT]"], ["[SILENT]"], ["NO", "_REPLY"], ["*NO_", "REPLY*"]])
def test_runner_stream_never_publishes_a_marker(chunks):
    published = []
    delta_cb, _ = _runner_callbacks(published)
    for chunk in chunks:
        delta_cb(chunk)
    delta_cb(None)  # a segment boundary releases what was held
    assert _shown(published) == ""


def test_runner_stream_still_shows_text_that_only_starts_like_a_marker():
    published = []
    delta_cb, _ = _runner_callbacks(published)
    for chunk in ("NO", " problem, done."):
        delta_cb(chunk)
    delta_cb(None)
    assert _shown(published) == "NO problem, done."


def test_runner_stream_drops_a_closing_marker_line():
    published = []
    delta_cb, _ = _runner_callbacks(published)
    for chunk in ("Paris.\n\n", "NO", "_REPLY"):
        delta_cb(chunk)
    delta_cb(None)
    assert _shown(published).strip() == "Paris."


def test_runner_interim_marker_is_never_published():
    published = []
    _, interim_cb = _runner_callbacks(published)
    interim_cb("[SILENT]", already_streamed=False)
    interim_cb("checking the logs", already_streamed=False)
    assert [p["text"] for kind, p in published if kind == "message.interim"] == ["checking the logs"]


@pytest.mark.parametrize("marker", MARKERS)
def test_authority_completion_frame_carries_no_marker(marker):
    from gateway.session_settlement_recovery import completion_payload
    row = {"admission_id": "a", "request_id": "r"}
    done = completion_payload(row, {"outcome": "completed"}, marker, {"result": {"final_response": marker}})
    assert (done["text"], done["content"]) == ("", "")


def test_authority_completion_frame_keeps_a_failed_turns_text():
    from gateway.session_settlement_recovery import completion_payload
    row = {"admission_id": "a", "request_id": "r"}
    failed = completion_payload(row, {"outcome": "failed"}, "NO_REPLY", {"result": {"error": "x", "failed": True}})
    assert failed["text"] == "NO_REPLY"
