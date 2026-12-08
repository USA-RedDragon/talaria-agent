"""Proactive companion interests (cron/companion_interests.py): long-window topics he keeps coming
back to, kept apart from the 14-day open loops in store.json."""
import json
import sqlite3
from datetime import datetime, timedelta
from zoneinfo import ZoneInfo

import pytest

from cron import companion
from cron import companion_interests as interests

CHI = ZoneInfo("America/Chicago")
NOW = datetime(2026, 12, 6, 3, 30, tzinfo=CHI)
_BY_USER = json.dumps({"authorship": {"by": "user"}})
_BY_AGENT = json.dumps({"authorship": {"by": "hermes", "kind": "agent_message"}})


def _days_ago(days, hour=12):
    return (NOW - timedelta(days=days)).replace(hour=hour).timestamp()


def _state_db(path, sessions, messages):
    conn = sqlite3.connect(path)
    conn.execute("CREATE TABLE sessions (id TEXT PRIMARY KEY, source TEXT, title TEXT, "
                 "started_at REAL, last_activity_at REAL, archived INTEGER DEFAULT 0, "
                 "hidden INTEGER DEFAULT 0, cwd TEXT, git_repo_root TEXT)")
    conn.execute("CREATE TABLE messages (id INTEGER PRIMARY KEY AUTOINCREMENT, session_id TEXT, "
                 "role TEXT, content TEXT, timestamp REAL, display_kind TEXT, "
                 "display_metadata TEXT)")
    conn.executemany("INSERT INTO sessions (id, source, title, started_at, last_activity_at, "
                     "archived, hidden, cwd, git_repo_root) VALUES (?,?,?,?,?,?,?,?,?)", sessions)
    conn.executemany("INSERT INTO messages (session_id, role, content, timestamp, display_kind, "
                     "display_metadata) VALUES (?,?,?,?,?,?)", messages)
    conn.commit()
    conn.close()
    return path


@pytest.fixture
def home(tmp_path):
    home = tmp_path / "home"
    (home / "device").mkdir(parents=True)
    (home / "device" / "bindings.json").write_text(json.dumps({"version": 2, "bindings": {
        "radio": {"device_id": "d1", "dir": "/home/j/Projects/meshgo"}}}), encoding="utf-8")
    _state_db(home / "state.db", [
        ("radio", "local", "meshgo", _days_ago(60), _days_ago(1), 0, 0, None, None),
        ("radio2", "cli", "AREDN node", _days_ago(30), _days_ago(30), 1, 0, None, None),
        ("chore", "local", "gamestop", _days_ago(3), _days_ago(2), 0, 0, None, None),
        ("job", "cron", "a job run", _days_ago(3), _days_ago(2), 0, 0, None, None),
        ("ancient", "local", "old", _days_ago(200), _days_ago(200), 0, 0, None, None),
    ], [
        ("radio", "user", "the IPSC bridge drops calls on slot 2", _days_ago(60), None, _BY_USER),
        ("radio", "user", "ok", _days_ago(59), None, _BY_USER),
        ("radio", "assistant", "I fixed the bridge.", _days_ago(59), None, None),
        ("radio", "user", "[Agent message am_1 from subagent]", _days_ago(58), None, _BY_AGENT),
        ("radio", "user", "add talkgroup routing for DMR", _days_ago(1), None, _BY_USER),
        ("radio2", "user", "AREDN mesh node firmware update", _days_ago(30), None, _BY_USER),
        ("chore", "user", "did my GameStop order arrive", _days_ago(3), None, _BY_USER),
        ("job", "user", "run the job", _days_ago(3), None, _BY_USER),
        ("ancient", "user", "something from long ago", _days_ago(200), None, _BY_USER),
    ])
    return home


def test_corpus_samples_his_own_words_per_chat_and_week_with_bound_folders(home):
    reader = companion.ChatReader(home / "state.db")
    corpus = interests.read_corpus(reader, home, NOW - timedelta(days=90), per_week=2, clip=40)
    by_chat = {c["session_id"]: c for c in corpus}
    assert sorted(by_chat) == ["chore", "radio", "radio2"]
    radio = by_chat["radio"]
    assert radio["title"] == "meshgo" and radio["folder"] == "/home/j/Projects/meshgo"
    weeks = radio["weeks"]
    assert len(weeks) == 2
    assert [w["messages"] for w in weeks] == [2, 1]
    assert weeks[0]["sample"] == ["the IPSC bridge drops calls on slot 2"]
    assert weeks[1]["sample"] == ["add talkgroup routing for DMR"]
    assert all(w["week"].startswith("2026-W") and w["last_id"] for w in weeks)


def _fake_llm(tags=None, groups=None):
    """A stand-in model: tags each chat-week from a keyword table, groups labels as told."""
    calls = []
    table = tags or {"IPSC": ["dmr radio software"], "talkgroup": ["dmr radio software"],
                     "AREDN": ["aredn mesh networking"], "GameStop": ["gamestop order"]}

    def llm(prompt):
        calls.append(prompt)
        if prompt.startswith(interests.TAG_INSTRUCTIONS):
            chats = json.loads(prompt.split("Chat-weeks:\n", 1)[1])
            out = {}
            for row in chats:
                text = " ".join(row["his_messages"])
                out[row["key"]] = sorted({lab for kw, labs in table.items() if kw in text
                                          for lab in labs})
            return json.dumps({"tags": out})
        return json.dumps({"interests": groups if groups is not None else [
            {"name": "DMR and ham radio software", "labels": ["dmr radio software",
             "aredn mesh networking"], "news": "DMR firmware and AREDN releases",
             "folders": ["/home/j/Projects/meshgo"]},
            {"name": "GameStop order", "labels": ["gamestop order"], "news": "order status"}]})
    llm.calls = calls
    return llm


def _tag_calls(llm):
    return [p for p in llm.calls if p.startswith(interests.TAG_INSTRUCTIONS)]


def test_discovery_tags_each_chat_week_once_and_reuses_the_cache(home):
    store_dir = home / "companion"
    reader = companion.ChatReader(home / "state.db")
    llm = _fake_llm()
    interests.discover_interests(store_dir, reader, home, llm, now=NOW)
    [first] = _tag_calls(llm)
    assert "the IPSC bridge drops calls on slot 2" in first and "meshgo" in first
    assert "I fixed the bridge." not in first and "run the job" not in first
    state = interests.load_interests(store_dir)
    assert state["tags"]["radio"]["2026-W41"]["labels"] == ["dmr radio software"]
    interests.discover_interests(store_dir, reader, home, llm, now=NOW + timedelta(days=1))
    assert len(_tag_calls(llm)) == 1


def _by_name(store_dir):
    return {i["name"]: i for i in interests.load_interests(store_dir)["interests"].values()}


def test_interests_are_weighted_by_weeks_and_chats_and_one_week_chores_are_tasks(home):
    store_dir = home / "companion"
    llm = _fake_llm()
    priors = {"skills": [{"name": "rf-design", "uses": 4}], "notes": "Sam is a ham (DMR)."}
    interests.discover_interests(store_dir, companion.ChatReader(home / "state.db"), home, llm,
                                 now=NOW, priors=priors)
    group_prompt = llm.calls[-1]
    assert "dmr radio software" in group_prompt and "/home/j/Projects/meshgo" in group_prompt
    assert "rf-design" in group_prompt and "Sam is a ham" in group_prompt
    found = _by_name(store_dir)
    radio, chore = found["DMR and ham radio software"], found["GameStop order"]
    assert (radio["weeks"], radio["chats"], radio["status"]) == (3, 2, "active")
    assert radio["news"] == "DMR firmware and AREDN releases"
    assert radio["last_mentioned"] == "2026-12-05"
    assert (chore["weeks"], chore["status"]) == (1, "task")
    assert radio["weight"] > chore["weight"] > 0


def test_labels_the_model_invents_carry_no_weight(home):
    store_dir = home / "companion"
    llm = _fake_llm(groups=[{"name": "Astrophotography", "labels": ["astrophotography"],
                             "news": "new telescopes"}])
    interests.discover_interests(store_dir, companion.ChatReader(home / "state.db"), home, llm,
                                 now=NOW)
    astro = _by_name(store_dir)["Astrophotography"]
    assert (astro["weeks"], astro["status"]) == (0, "task")


def test_a_regrouped_interest_keeps_its_id(home):
    store_dir = home / "companion"
    reader = companion.ChatReader(home / "state.db")
    interests.discover_interests(store_dir, reader, home, _fake_llm(), now=NOW)
    first = _by_name(store_dir)["DMR and ham radio software"]["id"]
    regrouped = _fake_llm(groups=[{"ref": first, "name": "Ham radio (DMR, AREDN)",
                                   "labels": ["dmr radio software"], "news": "DMR releases"}])
    interests.discover_interests(store_dir, reader, home, regrouped, now=NOW + timedelta(days=8))
    assert regrouped.calls[-1].count(first) >= 1
    assert _by_name(store_dir)["Ham radio (DMR, AREDN)"]["id"] == first


def test_a_night_with_no_new_labels_reweighs_without_calling_the_model(home):
    store_dir = home / "companion"
    reader = companion.ChatReader(home / "state.db")
    interests.discover_interests(store_dir, reader, home, _fake_llm(), now=NOW)
    before = _by_name(store_dir)["DMR and ham radio software"]["weight"]
    quiet = _fake_llm()
    stats = interests.discover_interests(store_dir, reader, home, quiet,
                                         now=NOW + timedelta(days=6))
    assert quiet.calls == [] and stats["group_calls"] == 0
    radio = _by_name(store_dir)["DMR and ham radio software"]
    assert radio["status"] == "active" and radio["weight"] < before
    weekly = _fake_llm()
    interests.discover_interests(store_dir, reader, home, weekly, now=NOW + timedelta(days=8))
    assert len(weekly.calls) == 1


def test_a_muted_interest_stays_muted_through_the_nightly_regroup(home):
    store_dir = home / "companion"
    reader = companion.ChatReader(home / "state.db")
    interests.discover_interests(store_dir, reader, home, _fake_llm(), now=NOW)
    state = interests.load_interests(store_dir)
    radio = next(i for i in state["interests"].values() if i["name"].startswith("DMR"))
    radio.update(status="muted", muted_at=NOW.isoformat())
    interests.save_interests(store_dir, state)
    interests.discover_interests(store_dir, reader, home, _fake_llm(), now=NOW + timedelta(days=1))
    assert _by_name(store_dir)["DMR and ham radio software"]["status"] == "muted"


def test_old_items_migrate_to_the_open_loop_kind_without_losing_any(tmp_path):
    store_dir = tmp_path / "companion"
    store_dir.mkdir()
    (store_dir / "store.json").write_text(json.dumps({"version": 1, "items": {
        "a1": {"id": "a1", "kind": "thread", "status": "open", "description": "x"},
        "b2": {"id": "b2", "kind": "interest", "status": "handled", "description": "y"}}}))
    store = companion.load_store(store_dir)
    assert store["version"] == 2
    assert {i: (v["kind"], v["was_kind"], v["status"]) for i, v in store["items"].items()} == {
        "a1": ("open_loop", "thread", "open"), "b2": ("open_loop", "interest", "handled")}


def test_open_loop_discovery_no_longer_asks_for_interests():
    assert '"interest"' not in companion.DISCOVERY_INSTRUCTIONS
    assert "open_loop" in companion.DISCOVERY_INSTRUCTIONS


def _active(store_dir, **extra):
    state = interests.load_interests(store_dir)
    item = {"id": "i1", "name": "DMR radio", "news": "MeshHub and MMDVM releases",
            "status": "active", "weight": 9.0, "labels": ["dmr"], "weeks": 6}
    item.update(extra)
    state["interests"]["i1"] = item
    interests.save_interests(store_dir, state)


def _at(day, hour, minute=0):
    return datetime(2026, 12, day, hour, minute, tzinfo=CHI)


def _gate_json(out):
    return json.loads(out.strip().splitlines()[-1])["wakeAgent"]


def test_gate_offers_active_interests_for_a_news_check_once_per_cooldown(tmp_path):
    store_dir = tmp_path / "companion"
    _active(store_dir)
    state = interests.load_interests(store_dir)
    state["interests"]["c1"] = {"id": "c1", "name": "GameStop order", "status": "task",
                                "weight": 2.0, "news": "order status"}
    interests.save_interests(store_dir, state)
    out = companion.gate(store_dir, now=_at(6, 10))
    assert _gate_json(out) is True
    assert "MeshHub and MMDVM releases" in out and "GameStop order" not in out
    assert _gate_json(companion.gate(store_dir, now=_at(7, 10))) is False
    assert _gate_json(companion.gate(store_dir, now=_at(9, 10, 1))) is True


def test_gate_tells_the_check_what_was_already_sent_and_when_it_last_looked(tmp_path):
    store_dir = tmp_path / "companion"
    _active(store_dir, checked_at=_at(1, 9).isoformat(),
            seen_urls=["https://github.com/x/meshhub/releases/v1"])
    out = companion.gate(store_dir, now=_at(6, 10))
    assert "https://github.com/x/meshhub/releases/v1" in out
    assert "2026-12-01" in out


def test_a_sent_interest_message_records_the_send_and_its_urls(tmp_path):
    store_dir = tmp_path / "companion"
    _active(store_dir)
    out = tmp_path / "output" / "chk"
    out.mkdir(parents=True)
    body = ("MeshHub v1.4 is out: https://github.com/x/meshhub/releases/v1.4.\n\n"
            "Why: DMR radio, an interest from 6 weeks of chats [ref i1]")
    (out / "2026-12-06_12-00-07.md").write_text(
        f"# Cron Job: c\n\n## Prompt\n\np\n\n**Response Characters:** {len(body)}\n"
        f"## Response\n\n{body}\n", encoding="utf-8")
    store = companion.load_store(store_dir)
    store["settings"]["check_job_id"] = "chk"
    companion.save_store(store_dir, store)
    companion.gate(store_dir, now=_at(6, 13), output_dir=tmp_path / "output")
    saved = companion.load_store(store_dir)
    assert [(s["item"], s.get("kind")) for s in saved["sends"]] == [("i1", "interest")]
    item = interests.load_interests(store_dir)["interests"]["i1"]
    assert item["seen_urls"] == ["https://github.com/x/meshhub/releases/v1.4"]
    assert item["last_sent"].startswith("2026-12-06T12:00")


def test_nightly_cli_runs_both_passes_with_priors_and_records_tokens(home, monkeypatch, capsys):
    from cron.scripts import companion as cli
    (home / "memories").mkdir()
    (home / "memories" / "USER.md").write_text("Sam is a ham radio operator.", encoding="utf-8")
    (home / "skills").mkdir()
    (home / "skills" / ".usage.json").write_text(json.dumps({
        "rf-design": {"use_count": 9, "last_used_at": "2026-12-01T00:00:00+00:00"},
        "never-used": {"use_count": 0}}), encoding="utf-8")
    monkeypatch.setenv("HERMES_HOME", str(home))
    fake = _fake_llm()

    def make(settings):
        def ask(prompt):
            ask.usage["calls"] += 1
            ask.usage["input_tokens"] += 100
            ask.usage["output_tokens"] += 10
            if prompt.startswith(companion.DISCOVERY_INSTRUCTIONS):
                return json.dumps({"items": []})
            return fake(prompt)
        ask.usage = {"calls": 0, "input_tokens": 0, "output_tokens": 0}
        return ask
    monkeypatch.setattr(cli, "_haiku", make)
    assert cli.main(["discover"]) == 0
    assert capsys.readouterr().out == ""
    group_prompt = fake.calls[-1]
    assert "rf-design" in group_prompt and "never-used" not in group_prompt
    assert "Sam is a ham radio operator." in group_prompt
    store = companion.load_store(home / "companion")
    run = store["last_discovery"]
    assert run["tokens"]["input_tokens"] == 100 * run["tokens"]["calls"]
    assert run["tokens"]["calls"] == run["calls"] + run["interests"]["tag_calls"] + 1
    assert interests.load_interests(home / "companion")["interests"]


def test_tag_prompt_uses_short_keys_not_session_ids(home):
    llm = _fake_llm()
    interests.discover_interests(home / "companion", companion.ChatReader(home / "state.db"),
                                 home, llm, now=NOW)
    [prompt] = _tag_calls(llm)
    keys = [row["key"] for row in json.loads(prompt.split("Chat-weeks:\n", 1)[1])]
    assert keys == [f"k{n}" for n in range(1, len(keys) + 1)]
    assert "radio|" not in prompt


def test_an_interest_without_outside_news_is_never_offered_to_the_check(tmp_path):
    store_dir = tmp_path / "companion"
    _active(store_dir, news="")
    assert _gate_json(companion.gate(store_dir, now=_at(6, 10))) is False


def test_discovery_model_calls_turn_thinking_off_and_count_tokens(monkeypatch):
    from types import SimpleNamespace

    from agent import auxiliary_client
    from cron.scripts import companion as cli
    seen = {}

    def fake_call_llm(**kwargs):
        seen.update(kwargs)
        msg = SimpleNamespace(content='{"tags": {}}')
        return SimpleNamespace(choices=[SimpleNamespace(message=msg)],
                               usage=SimpleNamespace(prompt_tokens=7, completion_tokens=3))
    monkeypatch.setattr(auxiliary_client, "call_llm", fake_call_llm)
    ask = cli._haiku({})
    assert ask("hi") == '{"tags": {}}'
    assert seen["reasoning_config"] == {"enabled": False}
    assert ask.usage == {"calls": 1, "input_tokens": 7, "output_tokens": 3}


def test_the_daily_cap_counts_interest_and_open_loop_sends_together(tmp_path):
    store_dir = tmp_path / "companion"
    _active(store_dir)
    store = companion.load_store(store_dir)
    store["sends"] = [{"item": "i1", "kind": "interest", "at": _at(6, h).isoformat()}
                      for h in (8, 10, 12)]
    companion.save_store(store_dir, store)
    assert _gate_json(companion.gate(store_dir, now=_at(6, 18))) is False


# --- work vs personal -------------------------------------------------------------------------

def _work_home(tmp_path):
    home = tmp_path / "home"
    (home / "device").mkdir(parents=True)
    (home / "device" / "bindings.json").write_text(json.dumps({"version": 2, "bindings": {
        "tfe": {"device_id": "d1", "dir": "/home/j/work/terraform-enterprise"},
        "radio": {"device_id": "d1", "dir": "/home/j/Projects/meshgo"}}}), encoding="utf-8")
    _state_db(home / "state.db", [
        ("tfe", "local", "ticket 4412", _days_ago(40), _days_ago(1), 0, 0, None, None),
        ("radio", "local", "meshgo", _days_ago(40), _days_ago(1), 0, 0, None, None),
        ("tfe2", "local", "ticket 4413", _days_ago(40), _days_ago(1), 0, 0, None, None),
        ("radio2", "local", "mmdvm", _days_ago(40), _days_ago(1), 0, 0, None, None),
    ], [
        ("tfe", "user", "customer's TFE agent fails to register", _days_ago(30), None, _BY_USER),
        ("tfe", "user", "check the TFE run task logs again", _days_ago(2), None, _BY_USER),
        ("radio", "user", "the IPSC bridge drops calls on slot 2", _days_ago(30), None, _BY_USER),
        ("radio", "user", "add talkgroup routing for DMR", _days_ago(2), None, _BY_USER),
        ("tfe2", "user", "another TFE customer hits the same bug", _days_ago(20), None, _BY_USER),
        ("radio2", "user", "the IPSC peer needs a talkgroup map", _days_ago(20), None, _BY_USER),
    ])
    return home


_WORK_TABLE = {"TFE": ["terraform enterprise support"], "IPSC": ["dmr radio software"],
               "talkgroup": ["dmr radio software"]}
_WORK_GROUPS = [
    {"name": "Terraform Enterprise support", "labels": ["terraform enterprise support"],
     "news": "new TFE releases", "folders": [], "skills": []},
    {"name": "DMR radio", "labels": ["dmr radio software"], "news": "DMR firmware",
     "folders": [], "skills": []}]


def _run_work(tmp_path, **kw):
    home = _work_home(tmp_path)
    store_dir = home / "companion"
    llm = _fake_llm(tags=_WORK_TABLE, groups=_WORK_GROUPS)
    interests.discover_interests(store_dir, companion.ChatReader(home / "state.db"), home, llm,
                                 now=NOW, **kw)
    return home, store_dir, llm


def test_work_interests_are_found_from_folder_and_title_and_weigh_a_quarter(tmp_path):
    _, store_dir, _ = _run_work(tmp_path)
    found = _by_name(store_dir)
    tfe, dmr = found["Terraform Enterprise support"], found["DMR radio"]
    assert (tfe["kind"], dmr["kind"]) == ("work", "personal")
    assert tfe["raw_weight"] == dmr["raw_weight"]  # same evidence
    assert tfe["weight"] == round(tfe["raw_weight"] * 0.25, 2) < dmr["weight"]
    assert tfe["status"] == "active"  # demoted, not dropped


def test_the_work_weight_is_a_setting(tmp_path):
    _, store_dir, _ = _run_work(tmp_path, settings={"interest_work_weight": 0.5})
    tfe = _by_name(store_dir)["Terraform Enterprise support"]
    assert tfe["weight"] == round(tfe["raw_weight"] * 0.5, 2)


def test_work_skills_mark_an_interest_as_work(tmp_path):
    home = _work_home(tmp_path)
    groups = [{"name": "DMR radio", "labels": ["dmr radio software"], "news": "x",
               "skills": ["ticket-handling"]}]
    llm = _fake_llm(tags=_WORK_TABLE, groups=groups)
    interests.discover_interests(home / "companion", companion.ChatReader(home / "state.db"),
                                 home, llm, now=NOW,
                                 priors={"skills": [{"name": "ticket-handling", "uses": 3}]})
    assert _by_name(home / "companion")["DMR radio"]["kind"] == "work"


def test_the_model_can_call_an_interest_work_when_no_signal_says_otherwise(tmp_path):
    home = _work_home(tmp_path)
    groups = [{"name": "DMR radio", "labels": ["dmr radio software"], "news": "x",
               "kind": "work"}]
    interests.discover_interests(home / "companion", companion.ChatReader(home / "state.db"),
                                 home, _fake_llm(tags=_WORK_TABLE, groups=groups), now=NOW)
    assert _by_name(home / "companion")["DMR radio"]["kind"] == "work"


def test_the_group_prompt_asks_for_a_kind_and_shows_chat_titles_and_folders(tmp_path):
    _, _, llm = _run_work(tmp_path)
    prompt = llm.calls[-1]
    assert '"kind"' in prompt and "work" in prompt and "ticket 4412" in prompt
    assert "/home/j/work/terraform-enterprise" in prompt


def test_the_group_prompt_names_a_project_from_its_whole_description(tmp_path):
    _, _, llm = _run_work(tmp_path)
    prompt = llm.calls[-1]
    assert "not from one sample" in prompt and "pinned" in prompt


def test_the_daytime_check_looks_up_work_interests_only_for_major_news(tmp_path):
    store_dir = tmp_path / "companion"
    _active(store_dir, kind="work", name="Terraform Enterprise support",
            news="new TFE releases and docs changes")
    state = interests.load_interests(store_dir)
    state["interests"]["i2"] = {"id": "i2", "name": "Rocket League bot", "status": "active",
                                "weight": 3.0, "news": "new RLBot releases", "kind": "personal"}
    interests.save_interests(store_dir, state)
    rows = interests.take_due_for_check(
        store_dir, {"settings": {"interest_check_max": 5}}, NOW)
    work = next(r for r in rows if r["id"] == "i1")
    mine = next(r for r in rows if r["id"] == "i2")
    assert work["work"] is True and "major release" in work["news_that_matters"]
    assert "security advisor" in work["news_that_matters"]
    assert "routine" in work["news_that_matters"]
    assert "work" not in mine and mine["news_that_matters"] == "new RLBot releases"


def test_a_muted_work_interest_stays_muted(tmp_path):
    _, store_dir, _ = _run_work(tmp_path)
    state = interests.load_interests(store_dir)
    tfe = next(i for i in state["interests"].values() if i["name"].startswith("Terraform"))
    tfe["muted_at"] = NOW.isoformat()
    interests.save_interests(store_dir, state)
    home = tmp_path / "home"
    interests.discover_interests(store_dir, companion.ChatReader(home / "state.db"), home,
                                 _fake_llm(tags=_WORK_TABLE, groups=_WORK_GROUPS),
                                 now=NOW + timedelta(days=8))
    assert _by_name(store_dir)["Terraform Enterprise support"]["status"] == "muted"


# --- the user's corrections -------------------------------------------------------------------

def test_a_user_pin_keeps_name_news_and_kind_through_regrouping(tmp_path):
    home, store_dir, _ = _run_work(tmp_path)
    state = interests.load_interests(store_dir)
    dmr = next(i for i in state["interests"].values() if i["name"] == "DMR radio")
    dmr["pinned"] = {"name": "DMR: a libretro-style radio stack", "news": "MeshHub releases",
                     "kind": "work"}
    interests.save_interests(store_dir, state)
    regrouped = _fake_llm(tags=_WORK_TABLE, groups=[
        {"ref": dmr["id"], "name": "DMR bridge bugs", "labels": ["dmr radio software"],
         "news": "bridge news", "kind": "personal"}])
    interests.discover_interests(store_dir, companion.ChatReader(home / "state.db"), home,
                                 regrouped, now=NOW + timedelta(days=8))
    assert '"pinned"' in regrouped.calls[-1] and "libretro-style" in regrouped.calls[-1]
    item = interests.load_interests(store_dir)["interests"][dmr["id"]]
    assert (item["name"], item["news"], item["kind"]) == (
        "DMR: a libretro-style radio stack", "MeshHub releases", "work")
    assert item["weight"] == round(item["raw_weight"] * 0.25, 2)


def test_a_pinned_interest_the_model_renames_is_not_duplicated(tmp_path):
    home, store_dir, _ = _run_work(tmp_path)
    state = interests.load_interests(store_dir)
    dmr = next(i for i in state["interests"].values() if i["name"] == "DMR radio")
    dmr["pinned"] = {"name": "Pinned DMR", "news": "pinned news"}
    interests.save_interests(store_dir, state)
    # the model forgets the ref and invents a new name for the same labels
    regrouped = _fake_llm(tags=_WORK_TABLE, groups=[
        {"name": "Ham radio", "labels": ["dmr radio software"], "news": "n"}])
    interests.discover_interests(store_dir, companion.ChatReader(home / "state.db"), home,
                                 regrouped, now=NOW + timedelta(days=8))
    live = [i for i in interests.load_interests(store_dir)["interests"].values()
            if i["status"] != "merged"]
    assert [i["name"] for i in live if i["labels"]] == ["Pinned DMR"] or \
        not any(i["name"] == "Ham radio" and i["labels"] for i in live)
    assert interests.load_interests(store_dir)["interests"][dmr["id"]]["name"] == "Pinned DMR"


def test_pin_helper_sets_a_correction_under_the_store_lock(tmp_path):
    _, store_dir, _ = _run_work(tmp_path)
    item_id = next(i["id"] for i in interests.load_interests(store_dir)["interests"].values()
                   if i["name"] == "DMR radio")
    interests.pin_interest(store_dir, item_id, name="DMR (pinned)", news="n", kind="work")
    item = interests.load_interests(store_dir)["interests"][item_id]
    assert item["pinned"] == {"name": "DMR (pinned)", "news": "n", "kind": "work"}
    assert (item["name"], item["kind"]) == ("DMR (pinned)", "work")


# --- durable signals: skills, repos, folders give a slow-decaying floor ---------------------------

PCB_GROUP = {"name": "PCB and RF design", "labels": [], "news": "KiCad releases",
             "skills": ["kicad", "rf-design"], "folders": [], "repos": ["tinyrf"]}


def _durable_priors(last_commit="2026-11-20T00:00:00+00:00", last_used="2026-11-01T00:00:00+00:00"):
    return {"skills": [{"name": "kicad", "uses": 5, "last_used": last_used},
                       {"name": "rf-design", "uses": 2, "last_used": last_used}],
            "repos": [{"name": "tinyrf", "commits_1y": 40, "last_commit": last_commit}]}


def test_an_interest_with_only_durable_signals_gets_a_floor_not_zero(home):
    llm = _fake_llm(groups=[PCB_GROUP])
    interests.discover_interests(home / "companion", companion.ChatReader(home / "state.db"),
                                 home, llm, now=NOW, priors=_durable_priors())
    pcb = _by_name(home / "companion")["PCB and RF design"]
    assert pcb["weeks"] == 0 and pcb["status"] == "active"
    assert pcb["floor"] >= 6 and pcb["weight"] == pcb["floor"] > 0
    assert "tinyrf" in llm.calls[-1] and "repos:" in llm.calls[-1]


def test_the_floor_decays_with_a_180_day_half_life_from_the_last_durable_activity(home):
    old = _durable_priors(last_commit="2026-06-09T00:00:00+00:00",
                          last_used="2026-06-09T00:00:00+00:00")
    interests.discover_interests(home / "companion", companion.ChatReader(home / "state.db"),
                                 home, _fake_llm(groups=[PCB_GROUP]), now=NOW, priors=old)
    aged = _by_name(home / "companion")["PCB and RF design"]
    fresh_dir = home / "fresh"
    interests.discover_interests(fresh_dir, companion.ChatReader(home / "state.db"),
                                 home, _fake_llm(groups=[PCB_GROUP]), now=NOW,
                                 priors=_durable_priors())
    fresh = _by_name(fresh_dir)["PCB and RF design"]
    assert 0.45 < aged["floor"] / fresh["floor"] < 0.6  # about 180 days old: half


def test_chat_evidence_adds_on_top_when_it_is_stronger(home):
    group = {**PCB_GROUP, "labels": ["dmr radio software"]}
    interests.discover_interests(home / "companion", companion.ChatReader(home / "state.db"),
                                 home, _fake_llm(groups=[group]), now=NOW,
                                 priors=_durable_priors())
    item = _by_name(home / "companion")["PCB and RF design"]
    assert item["weeks"] > 0 and item["weight"] == max(item["raw_weight"], item["floor"])


def test_notes_alone_never_make_a_floor(home):
    group = {"name": "Notes only", "labels": [], "news": "x", "in_notes": True}
    interests.discover_interests(home / "companion", companion.ChatReader(home / "state.db"),
                                 home, _fake_llm(groups=[group]), now=NOW)
    item = _by_name(home / "companion")["Notes only"]
    assert item.get("floor", 0) == 0 and item["status"] == "task"


def test_a_work_interest_floor_is_demoted_too(home):
    group = {**PCB_GROUP, "kind": "work"}
    interests.discover_interests(home / "companion", companion.ChatReader(home / "state.db"),
                                 home, _fake_llm(groups=[group]), now=NOW,
                                 priors=_durable_priors())
    item = _by_name(home / "companion")["PCB and RF design"]
    assert item["weight"] == round(item["floor"] * 0.25, 2)


def test_old_chats_are_tagged_sparsely_for_the_longer_durable_window(home):
    llm = _fake_llm()
    interests.discover_interests(home / "companion", companion.ChatReader(home / "state.db"),
                                 home, llm, now=NOW,
                                 settings={"interest_durable_window_days": 400})
    assert "something from long ago" in _tag_calls(llm)[0]


def test_the_default_window_does_not_label_old_chats(home):
    llm = _fake_llm()
    interests.discover_interests(home / "companion", companion.ChatReader(home / "state.db"),
                                 home, llm, now=NOW,
                                 settings={"interest_durable_window_days": 90})
    assert "something from long ago" not in _tag_calls(llm)[0]


def test_repo_signal_finds_a_crate_family_inside_one_repo(tmp_path):
    import subprocess
    repo = tmp_path / "Projects" / "rustdar"
    for crate in ("squallar-radar", "squallar-gpu"):
        (repo / crate).mkdir(parents=True)
        (repo / crate / "Cargo.toml").write_text("[package]")
    env = {"GIT_AUTHOR_NAME": "j", "GIT_AUTHOR_EMAIL": "j@x", "GIT_COMMITTER_NAME": "j",
           "GIT_COMMITTER_EMAIL": "j@x", "HOME": str(tmp_path), "PATH": __import__("os").environ["PATH"]}
    for cmd in (["init", "-q"], ["add", "-A"], ["commit", "-qm", "init"]):
        subprocess.run(["git", "-C", str(repo), *cmd], check=True, env=env)
    (tmp_path / "Projects" / "stale").mkdir()
    found = interests.scan_repos(tmp_path / "Projects", NOW + timedelta(days=1))
    assert [r["name"] for r in found] == ["rustdar"]
    assert found[0]["commits_1y"] == 1 and "squallar-radar" in found[0]["crates"]


def test_github_repos_with_activity_in_the_last_year_count(monkeypatch):
    payload = json.dumps([
        {"name": "talaria", "pushed_at": "2026-12-01T00:00:00Z", "private": True, "archived": False,
         "fork": False},
        {"name": "old", "pushed_at": "2024-01-01T00:00:00Z", "private": False, "archived": False,
         "fork": False},
        {"name": "forked", "pushed_at": "2026-12-01T00:00:00Z", "private": False, "archived": False,
         "fork": True}])
    found = interests.github_repos(NOW, run=lambda cmd: payload)
    assert [r["name"] for r in found] == ["talaria"]


def test_priors_carry_repos_and_skill_last_use(home, monkeypatch):
    from cron.scripts import companion as cli
    (home / "skills").mkdir()
    (home / "skills" / ".usage.json").write_text(json.dumps({
        "kicad": {"use_count": 3, "last_used_at": "2026-11-01T00:00:00+00:00"}}), encoding="utf-8")
    monkeypatch.setattr(cli, "_repos", lambda: [{"name": "tinyrf", "commits_1y": 4}])
    priors = cli._priors(home)
    assert priors["repos"] == [{"name": "tinyrf", "commits_1y": 4}]
    assert priors["skills"][0]["last_used"] == "2026-11-01T00:00:00+00:00"


def test_repos_survive_a_machine_without_projects_or_gh(monkeypatch, tmp_path):
    from cron.scripts import companion as cli
    monkeypatch.setenv("HERMES_COMPANION_PROJECTS", str(tmp_path / "none"))
    monkeypatch.setattr(interests, "_run", lambda cmd: "")
    assert cli._repos() == []


def test_repo_signal_counts_only_his_own_commits_not_a_clone_of_someone_elses(tmp_path):
    import os
    import subprocess
    repo = tmp_path / "Projects" / "widgetproj"
    repo.mkdir(parents=True)
    base = {"PATH": os.environ["PATH"], "HOME": str(tmp_path)}

    def commit(who):
        env = {**base, "GIT_AUTHOR_NAME": who, "GIT_AUTHOR_EMAIL": f"{who}@x",
               "GIT_COMMITTER_NAME": who, "GIT_COMMITTER_EMAIL": f"{who}@x"}
        subprocess.run(["git", "-C", str(repo), "commit", "-q", "--allow-empty", "-m", who],
                       check=True, env=env)
    subprocess.run(["git", "-C", str(repo), "init", "-q"], check=True, env=base)
    commit("upstream")
    commit("upstream")
    assert interests.scan_repos(tmp_path / "Projects", NOW + timedelta(days=1),
                                authors=["me@x"]) == []
    commit("me")
    [row] = interests.scan_repos(tmp_path / "Projects", NOW + timedelta(days=1),
                                 authors=["me@x"])
    assert row["commits_1y"] == 1


def test_a_regroup_without_repo_data_keeps_the_repos_it_knew(home):
    store_dir = home / "companion"
    reader = companion.ChatReader(home / "state.db")
    interests.discover_interests(store_dir, reader, home, _fake_llm(groups=[PCB_GROUP]),
                                 now=NOW, priors=_durable_priors())
    interests.discover_interests(store_dir, reader, home, _fake_llm(groups=[PCB_GROUP]),
                                 now=NOW + timedelta(days=8), priors={"skills": [], "repos": []})
    item = _by_name(store_dir)["PCB and RF design"]
    assert item["repos"] == ["tinyrf"] and item["floor"] > 0


def test_synthetic_chats_never_reach_discovery(home):
    """A chat the harness marked ``synthetic`` (model_config) is not his: neither pass reads it."""
    conn = sqlite3.connect(home / "state.db")
    conn.execute("ALTER TABLE sessions ADD COLUMN model_config TEXT")
    conn.execute("INSERT INTO sessions (id, source, title, started_at, last_activity_at, model_config) "
                 "VALUES ('probe', 'local', 'x', ?, ?, ?)",
                 (_days_ago(2), _days_ago(1), json.dumps({"synthetic": True})))
    conn.execute("INSERT INTO sessions (id, source, title, started_at, last_activity_at, model_config) "
                 "VALUES ('plain', 'local', 'y', ?, ?, 'not json')", (_days_ago(2), _days_ago(1)))
    for sid in ("probe", "plain"):
        conn.execute("INSERT INTO messages (session_id, role, content, timestamp, display_metadata) "
                     "VALUES (?, 'user', 'a question about something', ?, ?)",
                     (sid, _days_ago(1), _BY_USER))
    conn.commit()
    conn.close()
    reader = companion.ChatReader(home / "state.db")
    since = NOW - timedelta(days=90)
    corpus = {c["session_id"] for c in interests.read_corpus(reader, home, since)}
    assert "probe" not in corpus and "plain" in corpus
    loops = {c["session_id"] for c in reader.recent_chats(since, after={})}
    assert "probe" not in loops and "plain" in loops


# --- an interest recurs or is owned; a one-off chore is a task -------------------------------------

def _tasks_home(tmp_path):
    """Chats by topic: ``hobby`` returns over three weeks in one chat, ``fix`` and ``review`` are
    single chats in one week (``review`` has two chats), ``owned`` is one week but a repo he
    commits to, ``skilled`` is one week and one skill."""
    home = tmp_path / "home"
    (home / "device").mkdir(parents=True)
    rows = [(s, "local", s, _days_ago(40), _days_ago(1), 0, 0, None, None)
            for s in ("hobby", "fix", "review", "review2", "owned", "skilled", "twice", "pair", "pair2")]
    _state_db(home / "state.db", rows, [
        ("hobby", "user", "modpack mod list needs a rebalance", _days_ago(30), None, _BY_USER),
        ("hobby", "user", "modpack quest chapter is broken", _days_ago(16), None, _BY_USER),
        ("hobby", "user", "modpack launcher update please", _days_ago(2), None, _BY_USER),
        ("fix", "user", "fix the broken dependency on my box", _days_ago(3), None, _BY_USER),
        ("review", "user", "compare these two shampoo products", _days_ago(3), None, _BY_USER),
        ("review2", "user", "which shampoo has fewer sulfates", _days_ago(2), None, _BY_USER),
        ("owned", "user", "my firmware project needs a build fix", _days_ago(3), None, _BY_USER),
        ("skilled", "user", "set up recording once", _days_ago(3), None, _BY_USER),
        ("twice", "user", "the car needs an oil change", _days_ago(10), None, _BY_USER),
        ("twice", "user", "the car oil change was done", _days_ago(2), None, _BY_USER),
        ("pair", "user", "telescope mount drifts again", _days_ago(10), None, _BY_USER),
        ("pair2", "user", "telescope guiding calibration", _days_ago(2), None, _BY_USER),
    ])
    return home


_TASK_TABLE = {"modpack": ["modpack"], "dependency": ["dependency fix"], "shampoo": ["shampoo review"],
               "firmware": ["firmware project"], "recording": ["recording setup"], "oil change": ["car repair"],
               "telescope": ["telescope"]}
_TASK_GROUPS = [
    {"name": "Modpack", "labels": ["modpack"], "news": "modpack releases"},
    {"name": "Dependency fix", "labels": ["dependency fix"], "news": ""},
    {"name": "Shampoo review", "labels": ["shampoo review"], "news": ""},
    {"name": "Firmware project", "labels": ["firmware project"], "news": "releases",
     "repos": ["fw"]},
    {"name": "Recording setup", "labels": ["recording setup"], "news": "", "skills": ["obs"]},
    {"name": "Car repair", "labels": ["car repair"], "news": ""},
    {"name": "Telescope", "labels": ["telescope"], "news": "mount firmware"}]


def _run_tasks(tmp_path, groups=None, priors=None):
    home = _tasks_home(tmp_path)
    interests.discover_interests(
        home / "companion", companion.ChatReader(home / "state.db"), home,
        _fake_llm(tags=_TASK_TABLE, groups=groups or _TASK_GROUPS), now=NOW,
        priors=priors if priors is not None else {
            "repos": [{"name": "fw", "commits_1y": 30, "last_commit": "2026-12-01T00:00:00+00:00"}],
            "skills": [{"name": "obs", "uses": 1, "last_used": "2026-12-03T00:00:00+00:00"}]})
    return _by_name(home / "companion")


def test_a_single_chat_in_one_week_is_a_task_not_an_interest(tmp_path):
    found = _run_tasks(tmp_path)
    assert found["Dependency fix"]["status"] == "task"
    assert found["Shampoo review"]["status"] == "task"


def test_two_chats_in_the_same_week_are_still_one_burst_and_a_task(tmp_path):
    found = _run_tasks(tmp_path)
    assert (found["Shampoo review"]["chats"], found["Shampoo review"]["weeks"]) == (2, 1)
    assert found["Shampoo review"]["status"] == "task"


def test_one_chat_he_returns_to_over_weeks_is_an_interest(tmp_path):
    found = _run_tasks(tmp_path)
    assert (found["Modpack"]["chats"], found["Modpack"]["weeks"]) == (1, 3)
    assert found["Modpack"]["status"] == "active"


def test_one_chat_over_two_adjacent_weeks_is_still_a_task(tmp_path):
    item = _run_tasks(tmp_path)["Car repair"]
    assert (item["chats"], item["weeks"], item["status"]) == (1, 2, "task")


def test_separate_chats_in_separate_weeks_make_an_interest(tmp_path):
    item = _run_tasks(tmp_path)["Telescope"]
    assert (item["chats"], item["weeks"], item["status"]) == (2, 2, "active")


def test_a_repo_he_commits_to_is_ownership_enough_for_one_week(tmp_path):
    assert _run_tasks(tmp_path)["Firmware project"]["status"] == "active"


def test_one_skill_alone_is_not_ownership_and_gives_no_floor(tmp_path):
    item = _run_tasks(tmp_path)["Recording setup"]
    assert item["status"] == "task" and item["floor"] == 0


def test_two_skills_without_any_chat_are_ownership(home):
    interests.discover_interests(home / "companion", companion.ChatReader(home / "state.db"),
                                 home, _fake_llm(groups=[PCB_GROUP]), now=NOW,
                                 priors={"skills": _durable_priors()["skills"]})
    assert _by_name(home / "companion")["PCB and RF design"]["status"] == "active"


def test_tasks_are_not_offered_to_the_check_and_not_listed(tmp_path):
    _run_tasks(tmp_path)
    store_dir = tmp_path / "home" / "companion"
    state = interests.load_interests(store_dir)
    names = {i["name"] for i in interests.listed(state)}
    assert names == {"Modpack", "Firmware project", "Telescope"}
    assert {i["name"] for i in state["interests"].values() if i["status"] == "task"} == {
        "Dependency fix", "Shampoo review", "Recording setup", "Car repair"}


# --- long chats span on their own; skills-only interests keep a label; repos need sustained work ---

def _span_home(tmp_path):
    """``weather``: one chat open 25 days (an early one-word message, then busy weeks) on one topic
    plus one shampoo question; ``burst``: one chat over 5 days."""
    home = tmp_path / "home"
    (home / "device").mkdir(parents=True)
    _state_db(home / "state.db", [(s, "local", s, _days_ago(30), _days_ago(1), 0, 0, None, None)
                                  for s in ("weather", "burst")], [
        ("weather", "user", "ok", _days_ago(25), None, _BY_USER),
        ("weather", "user", "any severe weather in the sitrep today", _days_ago(8), None, _BY_USER),
        ("weather", "user", "severe weather sitrep again tonight", _days_ago(7), None, _BY_USER),
        ("weather", "user", "check the severe weather sitrep", _days_ago(2), None, _BY_USER),
        ("weather", "user", "also compare these two shampoo products", _days_ago(16), None, _BY_USER),
        ("burst", "user", "quick question about a tax form", _days_ago(5), None, _BY_USER),
        ("burst", "user", "tax form question again", _days_ago(1), None, _BY_USER),
    ])
    return home


def _run_span(tmp_path):
    home = _span_home(tmp_path)
    interests.discover_interests(
        home / "companion", companion.ChatReader(home / "state.db"), home,
        _fake_llm(tags={"sitrep": ["severe weather sitrep"], "shampoo": ["shampoo review"],
                        "tax": ["tax form"]},
                  groups=[{"name": "Severe weather", "labels": ["severe weather sitrep"], "news": "x"},
                          {"name": "Shampoo", "labels": ["shampoo review"], "news": ""},
                          {"name": "Taxes", "labels": ["tax form"], "news": ""}]),
        now=NOW, priors={})
    return _by_name(home / "companion")


def test_a_chat_he_keeps_open_for_three_weeks_is_a_span_on_its_own(tmp_path):
    item = _run_span(tmp_path)["Severe weather"]
    assert item["status"] == "active"


def test_a_chore_asked_once_in_a_long_chat_does_not_borrow_its_span(tmp_path):
    found = _run_span(tmp_path)
    assert found["Shampoo"]["status"] == "task" and found["Taxes"]["status"] == "task"


def test_a_skills_only_interest_has_a_label_from_its_skills_and_survives_the_model(home):
    store_dir = home / "companion"
    reader = companion.ChatReader(home / "state.db")
    skills = {"skills": [{"name": n, "uses": 3, "last_used": "2026-12-01T00:00:00+00:00"}
                         for n in ("kicad", "rf-design", "openems")]}
    group = {"name": "PCB and RF design", "labels": [], "news": "KiCad releases",
             "skills": ["kicad", "rf-design", "openems"]}
    interests.discover_interests(store_dir, reader, home, _fake_llm(groups=[group]), now=NOW,
                                 priors=skills)
    first = _by_name(store_dir)["PCB and RF design"]
    assert first["labels"] == ["kicad + openems + rf-design"]
    # a week later the model forgets it entirely
    interests.discover_interests(store_dir, reader, home, _fake_llm(groups=[
        {"name": "GameStop order", "labels": ["gamestop order"], "news": ""}]),
        now=NOW + timedelta(days=8), priors=skills)
    again = _by_name(store_dir)["PCB and RF design"]
    assert again["status"] == "active" and again["labels"] == ["kicad + openems + rf-design"]


def test_no_listed_or_stored_interest_has_a_blank_name_or_no_label(home):
    store_dir = home / "companion"
    interests.discover_interests(store_dir, companion.ChatReader(home / "state.db"), home,
                                 _fake_llm(groups=[{"name": "  ", "labels": ["dmr radio software"]}]),
                                 now=NOW, priors={})
    state = interests.load_interests(store_dir)
    assert not [i for i in state["interests"].values() if not i["name"].strip()]
    state["interests"]["x"] = {"id": "x", "name": " ", "status": "active"}
    assert interests.listed(state) == []


def _repo_priors(days, span):
    return {"repos": [{"name": "fw", "commits_1y": 30, "last_commit": "2026-12-01T00:00:00+00:00",
                       "commit_days": days, "commit_span_days": span}], "skills": []}


def test_a_repo_with_commits_on_one_day_does_not_own_an_interest(tmp_path):
    item = _run_tasks(tmp_path, priors=_repo_priors(1, 0))["Firmware project"]
    assert item["status"] == "task" and item["floor"] == 0


def test_a_repo_worked_on_over_weeks_owns_an_interest(tmp_path):
    assert _run_tasks(tmp_path, priors=_repo_priors(6, 40))["Firmware project"]["status"] == "active"


def test_scan_repos_reports_distinct_commit_days_and_span(tmp_path):
    (tmp_path / "Projects" / "r" / ".git").mkdir(parents=True)
    stamps = "2026-11-01T10:00:00-06:00 2026-11-01T11:00:00-06:00 2026-11-20T09:00:00-06:00"
    [row] = interests.scan_repos(tmp_path / "Projects", NOW, run=lambda cmd: stamps)
    assert (row["commit_days"], row["commit_span_days"]) == (2, 19)


def test_many_commits_over_weeks_keep_a_one_chat_project_active(tmp_path):
    item = _run_tasks(tmp_path, priors=_repo_priors(3, 63))["Firmware project"]
    assert item["status"] == "active" and item["floor"] > 0


def _skill_call(name):
    return json.dumps([{"id": "t", "type": "function", "function": {
        "name": "skill_view", "arguments": json.dumps({"name": name})}}])


def test_skills_an_agent_loads_inside_a_chat_tie_that_chat_to_the_skills_topic(home):
    conn = sqlite3.connect(home / "state.db")
    conn.execute("ALTER TABLE messages ADD COLUMN tool_calls TEXT")
    for days, skill in ((40, "kicad"), (40, "kicad"), (33, "rf-design"), (33, "rf-design"),
                        (2, "jlc-order")):
        conn.execute("INSERT INTO messages (session_id, role, content, timestamp, tool_calls) "
                     "VALUES ('radio', 'assistant', '', ?, ?)", (_days_ago(days), _skill_call(skill)))
    conn.commit()
    conn.close()
    store_dir = home / "companion"
    pcb = {"name": "PCB and RF design", "labels": [], "news": "KiCad releases",
           "skills": ["kicad", "rf-design", "jlc-order"]}
    dmr = {"name": "DMR software", "labels": ["dmr radio software"], "news": "n"}
    interests.discover_interests(
        store_dir, companion.ChatReader(home / "state.db"), home, _fake_llm(groups=[dmr, pcb]),
        now=NOW, priors={"skills": [{"name": n, "uses": 2, "last_used": "2026-12-01T00:00:00+00:00"}
                                    for n in ("kicad", "rf-design", "jlc-order")]})
    found = _by_name(store_dir)
    board = found["PCB and RF design"]
    # kicad and rf-design were loaded twice in the radio chat (two weeks); jlc-order once, no link
    assert (board["chats"], board["weeks"], board["status"]) == (1, 2, "active")
    assert found["DMR software"]["status"] == "active"  # the same chat backs both


def test_a_skill_loaded_once_in_a_chat_does_not_tie_it(home):
    conn = sqlite3.connect(home / "state.db")
    conn.execute("ALTER TABLE messages ADD COLUMN tool_calls TEXT")
    conn.execute("INSERT INTO messages (session_id, role, content, timestamp, tool_calls) "
                 "VALUES ('radio', 'assistant', '', ?, ?)", (_days_ago(3), _skill_call("obs")))
    conn.commit()
    conn.close()
    interests.discover_interests(
        home / "companion", companion.ChatReader(home / "state.db"), home,
        _fake_llm(groups=[{"name": "Recording", "labels": [], "news": "", "skills": ["obs"]}]),
        now=NOW, priors={"skills": [{"name": "obs", "uses": 1, "last_used": "2026-12-03T00:00:00+00:00"}]})
    assert _by_name(home / "companion")["Recording"]["chats"] == 0
