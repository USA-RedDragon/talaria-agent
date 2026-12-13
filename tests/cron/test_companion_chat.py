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
        "bullets": [{"text": "Your RF board order is still waiting on you.", "items": ["a1"]}],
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
    assert {k: v for k, v in state["settings"].items() if k != "writable"} == {
        "daily_cap": 3, "min_gap_hours": 2, "active_start_hour": 8, "active_end_hour": 22,
        "timezone": "America/Chicago", "enabled": True, "digest_time": "08:00", "user_name": "", "github_user": "",
        "covered_topics": [], "forward": True, "forward_optout": [],
        "sources": {"loops": True, "github": True, "hn": True, "arxiv": True, "local_news": True,
                    "homelab": False, "wire": False}}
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

def _feed_item(store_dir, source, item_id, title):
    from cron import companion_feed
    state = companion_feed.load_feed(store_dir)
    companion_feed.add_items(state, [companion_feed.FeedItem(source=source, id=item_id, kind="story", title=title)], _at(5))
    companion_feed.save_feed(store_dir, state)


def test_a_world_feed_note_keeps_its_ref_and_counts_once(home, seeded, store_dir):
    _feed_item(store_dir, "hn", "4211", "MeshHub 2.0 released")
    note_id = companion_chat.deliver_note(home, "MeshHub 2.0 is out. [ref hn:4211]\nWhy: your interest", now=_at(5))
    note = companion.load_store(store_dir)["notes"][note_id]
    assert note["items"] == ["hn:4211"]
    sends = [s for s in companion.load_store(store_dir)["sends"] if s["item"] == "hn:4211"]
    assert sends and sends[0]["kind"] == "feed"
    assert companion_chat.state(home, now=_at(5))["sent_today"] == 1


def test_mute_on_a_feed_note_mutes_through_the_feed(home, seeded, store_dir):
    from cron import companion_world
    _feed_item(store_dir, "arxiv", "2612.00001", "A paper")
    note_id = companion_chat.deliver_note(home, "Paper. [ref arxiv:2612.00001]", now=_at(5))
    companion_chat.act(home, note_id, "mute", now=_at(5))
    store = companion.load_store(store_dir)
    assert store["note_states"]["arxiv:2612.00001"]["state"] == "not_interested"
    assert companion_world.feedback_view(store, _at(5))["muted"]


def test_a_digest_note_does_not_count_as_an_interruption(home, seeded, store_dir):
    store = companion.load_store(store_dir)
    store["settings"]["digest_job_id"] = "dig1"
    companion.save_store(store_dir, store)
    _feed_item(store_dir, "hn", "7", "x")
    companion_chat.deliver_to_companion({"id": "dig1"}, "Morning digest. [ref hn:7]")
    sends = companion.load_store(store_dir)["sends"]
    assert sends[-1]["via"] == "digest"


DIGEST = (
    "Morning digest — Mon Dec 07\n"
    "Overnight\n"
    "- contrib's PR #18 clears 71 -Wformat warnings. https://github.com/o/r/pull/18"
    " [ref github:pr:widget-component-mesh#18@2026-12-05T17]\n"
    "- contrib's PR #15 accepts node_info_interval. https://github.com/o/r/pull/15"
    " [ref github:pr:widget-component-mesh#15@2026-12-05T11]\n"
    "- A paper. [ref arxiv:2612.00001]\n")
GH18, GH15 = ("github:pr:widget-component-mesh#18@2026-12-05T17",
              "github:pr:widget-component-mesh#15@2026-12-05T11")


@pytest.fixture
def fed(seeded, monkeypatch):
    monkeypatch.setattr(companion, "_feed_refs", lambda d: {GH18, GH15, "arxiv:2612.00001"})
    return seeded


def test_digest_note_hides_every_ref_and_keeps_them_per_bullet(home, fed):
    companion_chat.deliver_note(home, DIGEST, now=_at(7, 7))
    row = _messages(home)[0]
    assert "[ref" not in row.content and "#18@" not in row.content
    meta = row.display_metadata["companion"]
    assert meta["items"] == [GH18, GH15, "arxiv:2612.00001"]
    assert [b["items"] for b in meta["bullets"]] == [[GH18], [GH15], ["arxiv:2612.00001"]]
    assert all("[ref" not in b["text"] for b in meta["bullets"])


def test_reply_on_a_digest_note_forks_with_its_items(home, fed):
    note_id = companion_chat.deliver_note(home, DIGEST, now=_at(7, 7))
    chat = companion_chat.reply(home, note_id)
    seeded_row = _messages(home, chat["session_id"])[0]
    assert "[ref" not in seeded_row.content
    assert seeded_row.display_metadata["companion"]["items"] == [GH18, GH15, "arxiv:2612.00001"]


def test_telegram_copy_of_a_digest_has_no_ref_tags(home, fed, monkeypatch):
    monkeypatch.setattr(delivery._sched, "load_config", dict)
    sent = []
    monkeypatch.setattr(delivery, "_prepare_target_delivery",
                        lambda job, target, **kw: type("T", (), {"live_adapter_ready": False, "target": target})())
    monkeypatch.setattr(delivery, "_deliver_standalone",
                        lambda t, content, media, errs, derrs: sent.append((t.target["platform"], content)) or True)
    job = {"id": "dig", "name": "companion-digest", "deliver": "companion,telegram:123"}
    assert delivery._deliver_result(job, DIGEST) is None
    assert [p for p, _ in sent] == ["telegram"]
    assert "[ref" not in sent[0][1] and "#18" in sent[0][1] and "pull/18" in sent[0][1]
    meta = _messages(home)[0].display_metadata["companion"]
    assert meta["items"] == [GH18, GH15, "arxiv:2612.00001"]  # the chat still got the refs
