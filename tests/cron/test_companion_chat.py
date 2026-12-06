"""The Companion as a chat: notes land in the persistent 'companion' session, the RPC backing acts on them."""
from __future__ import annotations

import json
from datetime import datetime
from zoneinfo import ZoneInfo

import pytest

from cron import companion, companion_chat, scheduler_delivery as delivery
from hermes_constants import get_hermes_home
from persistence_assembly import open_persistence, profile_scope

CHI = ZoneInfo("America/Chicago")
NOTE = ("Your RF board order is still waiting on you. [ref a1]\n"
        "Why: you said on Nov 29 you would place it this week.")


def _at(day, hour=12):
    return datetime(2026, 12, day, hour, tzinfo=CHI)


@pytest.fixture
def home():
    return get_hermes_home()


@pytest.fixture
def store_dir(home):
    return home / "companion"


@pytest.fixture
def seeded(store_dir):
    store = companion.load_store(store_dir)
    for item_id, desc in (("a1", "Ship the RF board order"), ("b2", "Call the dentist")):
        store["items"][item_id] = {
            "id": item_id, "kind": "thread", "description": desc, "session_id": "s1",
            "title": "RF board", "first_seen": "2026-11-29T10:00:00-06:00",
            "last_seen": "2026-11-29T10:00:00-06:00", "end_date": "2026-12-30", "status": "open"}
    companion.save_store(store_dir, store)
    return store_dir


def _messages(home, session_id=companion_chat.SESSION_ID):
    with open_persistence(profile_scope(home=home)) as p:
        return [m for m in p.messages.read_resume_conversations(session_id).display]


def _session(home, session_id=companion_chat.SESSION_ID):
    with open_persistence(profile_scope(home=home)) as p:
        return p.sessions.get(session_id)


def test_delivery_appends_one_assistant_row_with_metadata_and_no_turn(home, seeded):
    note_id = companion_chat.deliver_note(home, NOTE, now=_at(5))

    session = _session(home)
    assert (session.source, session.title) == ("gui", "Companion")
    rows = _messages(home)
    assert len(rows) == 1
    row = rows[0].as_openai_message()
    assert row["role"] == "assistant"
    assert row["content"] == ("Your RF board order is still waiting on you.\n"
                              "Why: you said on Nov 29 you would place it this week.")
    meta = row["display_metadata"]
    assert meta["companion"] == {
        "note_id": note_id, "items": ["a1"],
        "why": {"reason": "you said on Nov 29 you would place it this week.",
                "session_id": "s1", "title": "RF board", "date": "2026-11-29"}}
    assert meta["authorship"]["by"] == "hermes"
    store = companion.load_store(seeded)
    assert store["notes"][note_id] == {
        "items": ["a1"], "text": NOTE, "at": _at(5).isoformat(), "state": "open",
        "snooze_until": None, "chat_id": None}
    assert [s["item"] for s in store["sends"]] == ["a1"]
    assert store["items"]["a1"]["last_sent"] == _at(5).isoformat()


def test_second_note_reuses_the_session_and_marks_it_unread(home, seeded):
    companion_chat.deliver_note(home, NOTE, now=_at(5))
    with open_persistence(profile_scope(home=home)) as p:
        p.sessions.set_read(companion_chat.SESSION_ID, True)
    companion_chat.deliver_note(home, "Call the dentist. [ref b2]", now=_at(5, 14))

    assert len(_messages(home)) == 2
    with open_persistence(profile_scope(home=home)) as p:
        from persistence.conversation.sessions import SessionOrder, SessionQuery, SessionWindow
        entries = p.sessions.list_sessions(SessionQuery(order=SessionOrder.LAST_ACTIVE), SessionWindow(limit=20),
                                           compact_rows=True)
        listed = next(e.as_list_row() for e in entries if e.as_list_row()["id"] == companion_chat.SESSION_ID)
    assert listed["unread"] is True and listed["title"] == "Companion"


def test_cron_target_companion_delivers_once_and_telegram_still_goes(home, seeded, monkeypatch):
    monkeypatch.setattr(delivery._sched, "load_config", dict)
    sent = []
    monkeypatch.setattr(delivery, "_prepare_target_delivery",
                        lambda job, target, **kw: type("T", (), {"live_adapter_ready": False, "target": target})())
    monkeypatch.setattr(delivery, "_deliver_standalone",
                        lambda t, content, media, errs, derrs: sent.append((t.target["platform"], content)) or True)
    job = {"id": "a37a0138dcdf", "name": "companion-check", "deliver": "companion,telegram:123"}

    assert [(t["platform"], t["chat_id"]) for t in delivery._resolve_delivery_targets(job)] == [
        ("companion", ""), ("telegram", "123")]
    assert delivery._deliver_result(job, NOTE) is None

    assert [p for p, _ in sent] == ["telegram"]  # the telegram copy goes out exactly once
    assert len(_messages(home)) == 1  # and the companion chat gets exactly one note


def test_failure_notice_never_becomes_a_note(home, seeded, monkeypatch):
    monkeypatch.setattr(delivery._sched, "load_config", dict)
    job = {"id": "j", "name": "n", "deliver": "companion"}
    delivery._deliver_result(job, "job failed: boom", for_failure=True)
    assert _session(home) is None


def test_record_sends_skips_a_run_already_delivered_as_a_note(home, seeded, tmp_path):
    note_id = companion_chat.deliver_note(home, NOTE, now=_at(5))
    store = companion.load_store(seeded)
    store["settings"]["check_job_id"] = "chk"
    run_dir = tmp_path / "out" / "chk"
    run_dir.mkdir(parents=True)
    (run_dir / "2026-12-05_12-00-00.md").write_text(f"# Cron\n\n## Response\n\n{NOTE}\n", encoding="utf-8")

    companion.record_sends(store, tmp_path / "out")

    assert [s["item"] for s in store["sends"]] == ["a1"]
    assert store["sends"][0]["run"] == f"note:{note_id}"


def _note(home, seeded, now=_at(5)):
    return companion_chat.deliver_note(home, NOTE, now=now)


def test_state_reports_notes_threads_settings(home, seeded):
    note_id = _note(home, seeded)
    state = companion_chat.state(home, now=_at(5))

    assert state["notes"] == {note_id: {"state": "open", "state_text": "", "chat_id": None, "chat_title": None}}
    assert [t["id"] for t in state["threads"]] == ["a1", "b2"]
    assert state["threads"][0] == {"id": "a1", "title": "Ship the RF board order",
                                   "sub": "from RF board \u00b7 Nov 29", "muted": False}
    assert state["settings"] == {"daily_cap": 3, "active_start_hour": 8, "active_end_hour": 22,
                                 "timezone": "America/Chicago"}
    assert state["sent_today"] == 1
    assert state["watching"] == 2
    assert state["interests"] == [] and state["quiet"] == []


def test_act_done_snooze_mute_undo_write_item_statuses(home, seeded):
    note_id = _note(home, seeded)
    items = lambda: companion.load_store(seeded)["items"]["a1"]

    assert companion_chat.act(home, note_id, "done", now=_at(5))["state"] == "done"
    assert items()["status"] == "handled"
    assert companion_chat.act(home, note_id, "undo", now=_at(5)) == {
        "state": "open", "state_text": "", "chat_id": None, "chat_title": None}
    assert items()["status"] == "open"

    snoozed = companion_chat.act(home, note_id, "snooze", until="friday", now=_at(5))  # Sat Dec 5
    assert snoozed["state"] == "snoozed"
    assert snoozed["state_text"] == "Snoozed until Fri Dec 11"
    assert items()["status"] == "snoozed" and items()["snooze_until"] == "2026-12-11"
    assert companion.load_store(seeded)["notes"][note_id]["snooze_until"] == "2026-12-11"

    muted = companion_chat.act(home, note_id, "mute", now=_at(5))
    assert (muted["state"], muted["state_text"]) == ("muted", "Muted this topic")
    assert items()["status"] == "muted"
    assert companion.load_store(seeded)["quiet"] == ["RF board"]
    companion_chat.act(home, note_id, "undo", now=_at(5))
    assert companion.load_store(seeded)["quiet"] == []


@pytest.mark.parametrize("until,expected", [("tomorrow", "2026-12-06"), ("friday", "2026-12-11"),
                                            ("next_week", "2026-12-07"), ("2026-12-24", "2026-12-24")])
def test_snooze_targets(home, seeded, until, expected):
    note_id = _note(home, seeded)
    companion_chat.act(home, note_id, "snooze", until=until, now=_at(5))
    assert companion.load_store(seeded)["items"]["a1"]["snooze_until"] == expected


def test_snooze_is_honoured_by_reviewable_items(home, seeded):
    note_id = _note(home, seeded)
    companion_chat.act(home, note_id, "snooze", until="tomorrow", now=_at(5))
    store = companion.load_store(seeded)
    assert [i["id"] for i in companion.reviewable_items(store, _at(5, 18))] == ["b2"]
    woken = companion.reviewable_items(store, _at(7, 9))
    assert [i["id"] for i in woken] == ["a1", "b2"] or {i["id"] for i in woken} == {"a1", "b2"}
    assert store["items"]["a1"]["status"] == "open"


def test_act_rejects_unknown_note_and_action(home, seeded):
    note_id = _note(home, seeded)
    with pytest.raises(companion_chat.CompanionError):
        companion_chat.act(home, "nope", "done")
    with pytest.raises(companion_chat.CompanionError):
        companion_chat.act(home, note_id, "explode")


def test_reply_forks_one_chat_and_is_idempotent(home, seeded):
    note_id = _note(home, seeded)

    first = companion_chat.reply(home, note_id)
    again = companion_chat.reply(home, note_id)

    assert first["created"] is True and again["created"] is False
    assert again["session_id"] == first["session_id"] and again["title"] == first["title"]
    assert len(first["title"]) <= 60
    assert first["title"].startswith("Your RF board order is still waiting on you")
    session = _session(home, first["session_id"])
    assert (session.source, session.parent_session_id) == ("gui", "companion")
    rows = _messages(home, first["session_id"])
    assert len(rows) == 1
    msg = rows[0].as_openai_message()
    assert msg["role"] == "assistant" and "Why: you said" in msg["content"]
    assert msg["display_metadata"]["companion"]["note_id"] == note_id
    assert msg["display_metadata"]["companion"]["origin_session"] == "companion"
    note = companion.load_store(seeded)["notes"][note_id]
    assert (note["chat_id"], note["chat_title"]) == (first["session_id"], first["title"])
    assert companion_chat.state(home, now=_at(5))["notes"][note_id]["chat_id"] == first["session_id"]
    assert len(_messages(home)) == 1  # the Companion chat itself gained nothing


def test_fresh_chat_seeds_one_context_message(home, seeded):
    store = companion.load_store(seeded)
    store["quiet"] = ["football"]
    companion.save_store(seeded, store)

    out = companion_chat.fresh(home)

    assert out["title"] == "Companion: new chat"
    rows = _messages(home, out["session_id"])
    assert len(rows) == 1
    text = rows[0].as_openai_message()["content"]
    for needle in ("Ship the RF board order", "football", "daily cap", "Call the dentist"):
        assert needle in text


def test_settings_update_returns_state(home, seeded):
    store = companion.load_store(seeded)
    store["quiet"] = ["football", "golf"]
    companion.save_store(seeded, store)

    state = companion_chat.update_settings(home, {
        "daily_cap": 5, "active_start_hour": 9, "active_end_hour": 20, "quiet_add": ["chess"],
        "quiet_remove": ["golf"], "thread_mute": {"id": "b2", "muted": True}}, now=_at(5))

    assert state["settings"]["daily_cap"] == 5 and state["settings"]["active_start_hour"] == 9
    assert state["quiet"] == ["football", "chess"]
    assert {t["id"]: t["muted"] for t in state["threads"]} == {"a1": False, "b2": True}
    assert companion.load_store(seeded)["items"]["b2"]["status"] == "muted"
    again = companion_chat.update_settings(home, {"thread_mute": {"id": "b2", "muted": False}}, now=_at(5))
    assert {t["id"]: t["muted"] for t in again["threads"]}["b2"] is False


def test_interests_come_from_interests_json_and_mute_is_sticky(home, seeded):
    (seeded / "interests.json").write_text(json.dumps({"version": 1, "interests": {
        "i1": {"id": "i1", "name": "Rust releases", "status": "active"},
        "i2": {"id": "i2", "name": "Old thing", "status": "dormant"}}}), encoding="utf-8")
    assert companion_chat.state(home, now=_at(5))["interests"] == ["Rust releases"]

    state = companion_chat.update_settings(home, {"interest_remove": "Rust releases"}, now=_at(5))

    assert state["interests"] == []
    data = json.loads((seeded / "interests.json").read_text(encoding="utf-8"))
    assert data["interests"]["i1"]["status"] == "muted" and data["interests"]["i1"]["muted_at"]
