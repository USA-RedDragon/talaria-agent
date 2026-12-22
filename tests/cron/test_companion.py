"""Proactive companion (cron/companion.py): discovered items, the no-model gate, send records."""
import json
from datetime import datetime, timedelta
from zoneinfo import ZoneInfo

import pytest

from cron import companion

CHI = ZoneInfo("America/Chicago")


def _at(day, hour, minute=0):
    return datetime(2026, 12, day, hour, minute, tzinfo=CHI)


@pytest.fixture
def store_dir(tmp_path):
    return tmp_path / "companion"


def _open_item(store, item_id="a1", **extra):
    item = {"id": item_id, "kind": "thread", "description": "Ship the RF board order",
            "session_id": "s1", "title": "RF board", "first_seen": "2026-12-01T10:00:00-06:00",
            "last_seen": "2026-12-04T10:00:00-06:00", "end_date": "2026-12-18", "status": "open"}
    item.update(extra)
    store["items"][item_id] = item
    return item


def _gate_wakes(output: str) -> bool:
    return json.loads(output.strip().splitlines()[-1])["wakeAgent"]


def test_gate_sleeps_outside_active_hours(store_dir):
    store = companion.load_store(store_dir)
    _open_item(store)
    companion.save_store(store_dir, store)
    assert _gate_wakes(companion.gate(store_dir, now=_at(5, 23))) is False
    assert _gate_wakes(companion.gate(store_dir, now=_at(5, 7, 59))) is False
    assert _gate_wakes(companion.gate(store_dir, now=_at(5, 12))) is True


def test_gate_sleeps_at_the_daily_cap(store_dir):
    store = companion.load_store(store_dir)
    _open_item(store)
    store["sends"] = [{"item": "x", "at": _at(5, h).isoformat()} for h in (8, 10, 12)]
    companion.save_store(store_dir, store)
    assert _gate_wakes(companion.gate(store_dir, now=_at(5, 18))) is False
    store["settings"]["daily_cap"] = 4
    companion.save_store(store_dir, store)
    assert _gate_wakes(companion.gate(store_dir, now=_at(5, 18))) is True


def test_gate_sleeps_inside_the_minimum_gap(store_dir):
    store = companion.load_store(store_dir)
    _open_item(store)
    store["sends"] = [{"item": "x", "at": _at(5, 11).isoformat()}]
    companion.save_store(store_dir, store)
    assert _gate_wakes(companion.gate(store_dir, now=_at(5, 12, 30))) is False
    assert _gate_wakes(companion.gate(store_dir, now=_at(5, 13, 1))) is True


@pytest.mark.parametrize("extra", [{"status": "handled"}, {"status": "muted"},
                                   {"end_date": "2026-12-04"}])
def test_gate_sleeps_without_open_unexpired_unmuted_items(store_dir, extra):
    store = companion.load_store(store_dir)
    _open_item(store, **extra)
    companion.save_store(store_dir, store)
    assert _gate_wakes(companion.gate(store_dir, now=_at(5, 12))) is False


def test_gate_marks_an_item_past_its_end_date_expired(store_dir):
    store = companion.load_store(store_dir)
    _open_item(store, end_date="2026-12-04")
    companion.save_store(store_dir, store)
    companion.gate(store_dir, now=_at(5, 12))
    assert companion.load_store(store_dir)["items"]["a1"]["status"] == "expired"


def test_gate_offers_each_item_once_per_review_cooldown(store_dir):
    store = companion.load_store(store_dir)
    _open_item(store)
    companion.save_store(store_dir, store)
    out = companion.gate(store_dir, now=_at(5, 10))
    assert _gate_wakes(out) is True
    assert "a1" in out and "Ship the RF board order" in out
    assert _gate_wakes(companion.gate(store_dir, now=_at(5, 12))) is False
    assert _gate_wakes(companion.gate(store_dir, now=_at(6, 10, 1))) is True


def test_gate_reoffers_an_item_due_within_two_days_after_six_hours(store_dir):
    store = companion.load_store(store_dir)
    _open_item(store, due="2026-12-06")
    companion.save_store(store_dir, store)
    assert _gate_wakes(companion.gate(store_dir, now=_at(5, 10))) is True
    assert _gate_wakes(companion.gate(store_dir, now=_at(5, 14))) is False
    assert _gate_wakes(companion.gate(store_dir, now=_at(5, 16, 1))) is True


def _run_doc(response: str) -> str:
    prompt = "check the items"
    return (f"# Cron Job: companion\n\n**Prompt Characters:** {len(prompt)}\n## Prompt\n\n{prompt}\n\n"
            f"**Response Characters:** {len(response)}\n## Response\n\n{response}\n")


def _write_run(out_dir, stamp, response):
    out_dir.mkdir(parents=True, exist_ok=True)
    (out_dir / f"{stamp}.md").write_text(_run_doc(response), encoding="utf-8")


def test_sent_messages_are_recorded_once_from_the_check_jobs_runs(store_dir, tmp_path):
    out = tmp_path / "output"
    _write_run(out / "chk", "2026-12-05_10-00-05", "[SILENT]")
    _write_run(out / "chk", "2026-12-05_12-00-07",
               'The order window closes Friday.\n\nWhy: RF board order from chat "RF board" '
               "on Dec 4 [ref a1]")
    store = companion.load_store(store_dir)
    store["settings"]["check_job_id"] = "chk"
    _open_item(store)
    companion.record_sends(store, out)
    companion.record_sends(store, out)
    assert [(s["item"], s["at"][:16]) for s in store["sends"]] == [("a1", "2026-12-05T12:00")]


def test_a_gate_skipped_run_is_not_a_send(store_dir, tmp_path):
    out = tmp_path / "output" / "chk"
    out.mkdir(parents=True)
    (out / "2026-12-06_10-00-34.md").write_text(
        "# Cron Job: companion-check\n\n**Job ID:** chk\n**Run Time:** 2026-12-06 10:00:33\n\n"
        "Script gate returned `wakeAgent=false` — agent skipped.\n", encoding="utf-8")
    (out / "2026-12-06_12-00-38.md").write_text(
        "# Cron Job: companion-check\n\nScript failed: boom\n", encoding="utf-8")
    store = companion.load_store(store_dir)
    store["settings"]["check_job_id"] = "chk"
    _open_item(store)
    companion.record_sends(store, tmp_path / "output")
    assert store["sends"] == []


def test_sends_count_toward_the_gap_in_the_same_gate_call(store_dir, tmp_path):
    out = tmp_path / "output"
    _write_run(out / "chk", "2026-12-05_12-00-07", "Ping.\n\nWhy: x [ref a1]")
    store = companion.load_store(store_dir)
    store["settings"]["check_job_id"] = "chk"
    _open_item(store)
    companion.save_store(store_dir, store)
    assert _gate_wakes(companion.gate(store_dir, now=_at(5, 13), output_dir=out)) is False


def test_item_sent_twice_without_a_follow_up_is_muted(store_dir):
    store = companion.load_store(store_dir)
    _open_item(store)
    _open_item(store, "b2", session_id="s2")
    store["sends"] = [{"item": i, "at": _at(d, 10).isoformat()} for i in ("a1", "b2") for d in (3, 4)]
    last_user = {"s1": _at(3, 18), "s2": _at(2, 9)}
    companion.apply_auto_mute(store, last_user.get)
    assert store["items"]["a1"]["status"] == "open"
    assert store["items"]["b2"]["status"] == "muted"


def test_item_sent_once_is_never_auto_muted(store_dir):
    store = companion.load_store(store_dir)
    _open_item(store)
    store["sends"] = [{"item": "a1", "at": _at(3, 10).isoformat()}]
    companion.apply_auto_mute(store, lambda sid: None)
    assert store["items"]["a1"]["status"] == "open"


def _state_db(path, sessions, messages):
    import sqlite3
    conn = sqlite3.connect(path)
    conn.execute("CREATE TABLE sessions (id TEXT PRIMARY KEY, source TEXT, title TEXT, "
                 "started_at REAL, last_activity_at REAL, archived INTEGER DEFAULT 0, "
                 "hidden INTEGER DEFAULT 0)")
    conn.execute("CREATE TABLE messages (id INTEGER PRIMARY KEY AUTOINCREMENT, session_id TEXT, "
                 "role TEXT, content TEXT, timestamp REAL, display_kind TEXT, "
                 "display_metadata TEXT)")
    conn.executemany("INSERT INTO sessions (id, source, title, started_at, last_activity_at, "
                     "archived, hidden) VALUES (?,?,?,?,?,?,?)", sessions)
    conn.executemany("INSERT INTO messages (session_id, role, content, timestamp, display_kind, "
                     "display_metadata) VALUES (?,?,?,?,?,?)", messages)
    conn.commit()
    conn.close()
    return path


_BY_USER = json.dumps({"authorship": {"by": "user"}})
_BY_AGENT = json.dumps({"authorship": {"by": "hermes", "kind": "agent_message"}})


@pytest.fixture
def chats(tmp_path):
    t = _at(4, 12).timestamp()
    return _state_db(tmp_path / "state.db", [
        ("c1", "local", "RF board", t - 900, t, 0, 0),
        ("c2", "cron", "a job run", t - 900, t, 0, 0),
        ("c3", "cli", "old chat", t - 30 * 86400, t - 30 * 86400, 0, 0),
        ("c4", "local", "archived", t - 900, t, 1, 0),
    ], [
        ("c1", "user", "I need to order the RF boards by Friday", t - 800, None, _BY_USER),
        ("c1", "user", "[Agent message am_1 from subagent sa-1]", t - 700, None, _BY_AGENT),
        ("c1", "assistant", "I will prepare the BOM.", t - 600, None, None),
        ("c1", "user", "steer text", t - 500, "steer", None),
        ("c1", "user", "also remind me what JLC charges", t - 400, None, None),
        ("c2", "user", "run the job", t - 800, None, _BY_USER),
        ("c3", "user", "an old question", t - 30 * 86400, None, _BY_USER),
        ("c4", "user", "archived words", t - 800, None, _BY_USER),
    ])


def test_reader_lists_only_recent_user_chats_with_their_own_words(chats):
    reader = companion.ChatReader(chats)
    since = _at(4, 12) - timedelta(days=7)
    found = reader.recent_chats(since, after={})
    assert [c["session_id"] for c in found] == ["c1"]
    assert [m["text"] for m in found[0]["user_messages"]] == [
        "I need to order the RF boards by Friday", "also remind me what JLC charges"]
    assert found[0]["last_reply"] == "I will prepare the BOM."
    assert found[0]["title"] == "RF board"


def test_reader_skips_chats_with_nothing_new_since_the_cursor(chats):
    reader = companion.ChatReader(chats)
    since = _at(4, 12) - timedelta(days=7)
    first = reader.recent_chats(since, after={})
    cursor = {"c1": first[0]["cursor"]}
    assert reader.recent_chats(since, after=cursor) == []


def test_reader_reports_when_the_user_last_wrote_in_a_chat(chats):
    reader = companion.ChatReader(chats)
    assert reader.last_user_at("c1") == datetime.fromtimestamp(_at(4, 12).timestamp() - 400).astimezone()
    assert reader.last_user_at("missing") is None


def _chat(session_id="c1", title="RF board", at="2026-12-04T12:00-06:00"):
    return {"session_id": session_id, "title": title, "cursor": 7, "last_reply": "",
            "user_messages": [{"id": 7, "text": "order the RF boards by Friday", "at": at}]}


def test_merge_adds_a_new_item_with_a_default_end_date(store_dir):
    store = companion.load_store(store_dir)
    now = _at(5, 2)
    companion.merge_found(store, [_chat()], [
        {"session_id": "c1", "kind": "thread", "description": "Order the RF boards",
         "due": "2026-12-11", "status": "open", "evidence_at": "2026-12-04T11:30-06:00"}], now)
    [item] = store["items"].values()
    assert item["description"] == "Order the RF boards"
    assert (item["session_id"], item["title"], item["status"]) == ("c1", "RF board", "open")
    assert item["first_seen"] == item["last_seen"] == "2026-12-04T11:30:00-06:00"
    assert item["end_date"] == "2026-12-18"
    assert item["due"] == "2026-12-11"


def test_merge_renews_and_closes_a_referenced_item(store_dir):
    store = companion.load_store(store_dir)
    _open_item(store, session_id="c1")
    companion.merge_found(store, [_chat(at="2026-12-10T09:00-06:00")], [
        {"ref": "a1", "session_id": "c1", "kind": "thread", "description": "Order RF boards",
         "status": "open"}], _at(11, 2))
    item = store["items"]["a1"]
    assert item["last_seen"].startswith("2026-12-10T09:00")
    assert item["end_date"] == "2026-12-24"
    assert item["description"] == "Ship the RF board order"
    companion.merge_found(store, [_chat()], [
        {"ref": "a1", "session_id": "c1", "status": "handled"}], _at(11, 3))
    assert item["status"] == "handled"


def test_merge_dedupes_a_restated_item_without_a_ref(store_dir):
    store = companion.load_store(store_dir)
    _open_item(store, session_id="c1")
    companion.merge_found(store, [_chat()], [
        {"session_id": "c1", "kind": "thread", "description": "Ship the RF-board order.",
         "status": "open"}], _at(5, 2))
    assert list(store["items"]) == ["a1"]


def test_merge_marks_a_new_item_that_is_already_closed_handled(store_dir):
    store = companion.load_store(store_dir)
    companion.merge_found(store, [_chat()], [
        {"session_id": "c1", "kind": "thread", "description": "Fix the flaky test",
         "status": "handled"}], _at(5, 2))
    [item] = store["items"].values()
    assert item["status"] == "handled"


def test_merge_ignores_items_for_chats_it_was_not_shown(store_dir):
    store = companion.load_store(store_dir)
    companion.merge_found(store, [_chat()], [
        {"session_id": "other", "kind": "thread", "description": "Leaked", "status": "open"}],
        _at(5, 2))
    assert store["items"] == {}


def test_discover_batches_chats_moves_cursors_and_shows_known_items(store_dir, chats):
    store = companion.load_store(store_dir)
    _open_item(store, session_id="c1")
    companion.save_store(store_dir, store)
    prompts = []

    def llm(prompt):
        prompts.append(prompt)
        return json.dumps({"items": [{"session_id": "c1", "kind": "interest",
                                      "description": "JLC pricing", "status": "open"}]})

    stats = companion.discover(store_dir, companion.ChatReader(chats), llm, now=_at(5, 2))
    assert len(prompts) == 1 and "a1" in prompts[0] and "order the RF boards" in prompts[0]
    assert stats == {"chats": 1, "new": 1, "updated": 0, "calls": 1}
    saved = companion.load_store(store_dir)
    assert saved["scanned"]["c1"] > 0
    assert sorted(i["description"] for i in saved["items"].values()) == [
        "JLC pricing", "Ship the RF board order"]
    assert companion.discover(store_dir, companion.ChatReader(chats), llm, now=_at(5, 3))["calls"] == 0


def test_discover_fails_loudly_on_a_reply_that_is_not_json(store_dir, chats):
    with pytest.raises(ValueError):
        companion.discover(store_dir, companion.ChatReader(chats), lambda p: "sorry", now=_at(5, 2))
    assert companion.load_store(store_dir)["scanned"] == {}


def test_gate_shows_what_he_wrote_in_the_source_chat_since_the_item(store_dir, chats):
    store = companion.load_store(store_dir)
    _open_item(store, session_id="c1", last_seen="2026-12-04T11:50:00-06:00")
    companion.save_store(store_dir, store)
    reader = companion.ChatReader(chats)
    out = companion.gate(store_dir, now=_at(5, 10), since_in_chat=reader.user_messages_since)
    assert "also remind me what JLC charges" in out
    assert "I need to order the RF boards" not in out


def test_cli_gate_and_discover_use_the_profile_home(tmp_path, monkeypatch, chats, capsys):
    from cron.scripts import companion as cli
    home = tmp_path / "home"
    (home / "cron" / "output").mkdir(parents=True)
    import shutil
    shutil.copy(chats, home / "state.db")
    monkeypatch.setenv("HERMES_HOME", str(home))

    class FixedDateTime(datetime):
        @classmethod
        def now(cls, tz=None):
            return _at(5, 12).astimezone(tz)

    monkeypatch.setattr(companion, "datetime", FixedDateTime)
    monkeypatch.setattr(cli, "_priors", lambda home: {})

    def ask(prompt):
        if not prompt.startswith(companion.DISCOVERY_INSTRUCTIONS):
            return json.dumps({"tags": {}, "interests": []})
        return json.dumps({"items": [{"session_id": "c1", "kind": "open_loop",
                                      "description": "Order the RF boards", "status": "open"}]})
    ask.usage = {"calls": 0, "input_tokens": 0, "output_tokens": 0}
    monkeypatch.setattr(cli, "_haiku", lambda settings: ask)
    assert cli.main(["discover"]) == 0
    assert capsys.readouterr().out == ""
    store = companion.load_store(home / "companion")
    assert [i["description"] for i in store["items"].values()] == ["Order the RF boards"]
    assert cli.main(["gate"]) == 0
    assert capsys.readouterr().out.strip().splitlines()[-1].startswith('{"wakeAgent":')
