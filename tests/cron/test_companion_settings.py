"""The Companion's settings in the hub: one switch for the three jobs, the digest time, sources, and
the jobs kept out of the user's reach (cronjob tool)."""
from __future__ import annotations

import json
from datetime import datetime
from zoneinfo import ZoneInfo

import pytest

from cron import companion, companion_chat, jobs
from hermes_constants import get_hermes_home

CHI = ZoneInfo("America/Chicago")
NOW = datetime(2026, 12, 13, 12, tzinfo=CHI)


@pytest.fixture
def home():
    return get_hermes_home()


@pytest.fixture
def store_dir(home):
    return home / "companion"


@pytest.fixture
def three_jobs(store_dir):
    """The check, digest and discovery jobs as an instance set them up by hand: no marker yet."""
    check = jobs.create_job("check", "0 10,12,14,16,18,20,22,0,2 * * *", name="companion-check")
    digest = jobs.create_job("digest", "0 10 * * *", name="companion-digest")
    discover = jobs.create_job(None, "30 3 * * *", name="companion-discovery",
                               script="companion-discover.py", no_agent=True)
    store = companion.load_store(store_dir)
    store["settings"].update(active_start_hour=10, active_end_hour=3,
                             check_job_id=check["id"], digest_job_id=digest["id"])
    companion.save_store(store_dir, store)
    return {"check": check["id"], "digest": digest["id"], "discovery": discover["id"]}


def _state(job_id):
    job = jobs.get_job(job_id)
    return job["state"], job.get("enabled"), job.get("next_run_at")


def test_settings_round_trip(home, three_jobs):
    out = companion_chat.update_settings(home, {
        "daily_cap": 5, "min_gap_hours": 3, "active_start_hour": 9, "active_end_hour": 23,
        "digest_time": "09:30", "user_name": "Alice", "github_user": "alice",
        "covered_add": ["weather", "weather"], "quiet_add": ["sports"],
        "sources": {"hn": False, "homelab": True}}, now=NOW)
    s = out["settings"]
    assert (s["daily_cap"], s["min_gap_hours"], s["active_start_hour"], s["active_end_hour"]) == (5, 3, 9, 23)
    assert s["digest_time"] == "09:30"
    assert (s["user_name"], s["github_user"]) == ("Alice", "alice")
    assert s["covered_topics"] == ["weather"]
    assert s["sources"]["hn"] is False and s["sources"]["homelab"] is True
    assert s["sources"]["github"] is True and s["sources"]["wire"] is False  # untouched: the adapter default
    assert out["quiet"] == ["sports"]
    assert s["enabled"] is True
    again = companion_chat.state(home, now=NOW)
    assert again["settings"] == s
    out = companion_chat.update_settings(home, {"covered_remove": ["weather"]}, now=NOW)
    assert out["settings"]["covered_topics"] == []


def test_state_reports_the_derived_digest_time_until_one_is_set(home, three_jobs):
    assert companion_chat.state(home, now=NOW)["settings"]["digest_time"] == "10:00"  # 07:30 is outside 10-03


def test_digest_time_drives_the_digest_job_schedule(home, three_jobs):
    companion_chat.update_settings(home, {"digest_time": "11:45"}, now=NOW)
    assert jobs.get_job(three_jobs["digest"])["schedule"]["expr"] == "45 11 * * *"
    assert jobs.get_job(three_jobs["check"])["schedule"]["expr"] == "0 10,12,14,16,18,20,22,0,2 * * *"


def test_a_digest_time_outside_the_active_hours_is_refused(home, three_jobs):
    with pytest.raises(companion_chat.CompanionError):
        companion_chat.update_settings(home, {"digest_time": "07:30"}, now=NOW)


def test_digest_time_follows_the_window_when_hours_move_past_it(home, three_jobs):
    companion_chat.update_settings(home, {"digest_time": "11:45"}, now=NOW)
    out = companion_chat.update_settings(home, {"active_start_hour": 13, "active_end_hour": 22}, now=NOW)
    assert out["settings"]["digest_time"] == "13:00"
    assert jobs.get_job(three_jobs["digest"])["schedule"]["expr"] == "0 13 * * *"


def test_the_switch_pauses_and_resumes_all_three_jobs(home, three_jobs):
    out = companion_chat.update_settings(home, {"enabled": False}, now=NOW)
    assert out["settings"]["enabled"] is False
    for role, job_id in three_jobs.items():
        assert _state(job_id)[:2] == ("paused", False), role
    out = companion_chat.update_settings(home, {"enabled": True}, now=NOW)
    assert out["settings"]["enabled"] is True
    for role, job_id in three_jobs.items():
        state, enabled, next_run = _state(job_id)
        assert (state, enabled) == ("scheduled", True), role
        assert next_run and datetime.fromisoformat(next_run) > datetime.now(CHI), role


def test_the_values_survive_a_pause(home, three_jobs):
    companion_chat.update_settings(home, {"daily_cap": 5, "user_name": "Alice", "sources": {"hn": False}}, now=NOW)
    companion_chat.update_settings(home, {"enabled": False}, now=NOW)
    s = companion_chat.state(home, now=NOW)["settings"]
    assert (s["daily_cap"], s["user_name"], s["sources"]["hn"]) == (5, "Alice", False)


def test_hours_saved_while_paused_do_not_wake_the_jobs(home, three_jobs):
    companion_chat.update_settings(home, {"enabled": False}, now=NOW)
    companion_chat.update_settings(home, {"active_start_hour": 9, "active_end_hour": 21}, now=NOW)
    for job_id in three_jobs.values():
        assert _state(job_id)[:2] == ("paused", False)


def test_the_three_jobs_are_marked_managed_with_their_role(home, three_jobs):
    companion_chat.state(home, now=NOW)
    for role, job_id in three_jobs.items():
        job = jobs.get_job(job_id)
        assert (job["managed_by"], job["managed_role"]) == ("companion", role)
    assert companion.load_store(home / "companion")["settings"]["discovery_job_id"] == three_jobs["discovery"]


def test_an_ordinary_job_is_not_marked(home, three_jobs):
    other = jobs.create_job("remind me", "0 9 * * *", name="companion-looking name")
    companion_chat.state(home, now=NOW)
    assert "managed_by" not in jobs.get_job(other["id"])


def test_the_cronjob_tool_hides_and_refuses_the_companion_jobs(home, three_jobs):
    from tools.cronjob_tools import cronjob
    companion_chat.state(home, now=NOW)
    other = jobs.create_job("remind me", "0 9 * * *", name="mine")
    listed = json.loads(cronjob(action="list", include_disabled=True))
    assert [j["job_id"] if "job_id" in j else j["id"] for j in listed["jobs"]] == [other["id"]]
    for action in ("update", "pause", "resume", "remove", "run", "cancel"):
        out = json.loads(cronjob(action=action, job_id=three_jobs["check"], schedule="0 1 * * *"))
        assert out["success"] is False, action
        assert "Companion" in out["error"], action
    assert jobs.get_job(three_jobs["check"])["schedule"]["expr"].startswith("0 10")
    assert jobs.get_job(three_jobs["check"])["state"] == "scheduled"


def test_sources_off_are_skipped_by_the_next_check(store_dir, home, three_jobs):
    from cron import companion_feed
    def names():
        settings = companion.load_store(store_dir)["settings"]
        return sorted(a.name for a in companion_feed.enabled_adapters(settings))
    assert "hn" in names() and "arxiv" in names()
    companion_chat.update_settings(home, {"sources": {"hn": False, "arxiv": False, "wire": True}}, now=NOW)
    assert "hn" not in names() and "arxiv" not in names() and "wire" in names()


def test_open_loops_off_leaves_the_check_nothing_to_review(store_dir, home, three_jobs):
    store = companion.load_store(store_dir)
    store["items"]["a1"] = {"id": "a1", "kind": "open_loop", "description": "Ship the RF board",
                            "session_id": "s1", "title": "RF", "first_seen": "2026-12-01T10:00:00-06:00",
                            "last_seen": "2026-12-04T10:00:00-06:00", "end_date": "2026-12-30", "status": "open"}
    companion.save_store(store_dir, store)
    companion_chat.update_settings(home, {"sources": {"loops": False, "github": False, "hn": False, "arxiv": False,
                                                      "local_news": False, "homelab": False}}, now=NOW)
    out = companion.gate(store_dir, now=datetime(2026, 12, 13, 14, tzinfo=CHI))
    assert json.loads(out.strip().splitlines()[-1]) == {"wakeAgent": False}


def test_an_unknown_source_is_refused(home, three_jobs):
    with pytest.raises(companion_chat.CompanionError):
        companion_chat.update_settings(home, {"sources": {"myspace": True}}, now=NOW)


def test_a_single_quiet_topic_is_one_topic_not_its_letters(home, three_jobs):
    out = companion_chat.update_settings(home, {"quiet_add": "sports"}, now=NOW)
    assert out["quiet"] == ["sports"]
    assert companion_chat.update_settings(home, {"quiet_remove": "sports"}, now=NOW)["quiet"] == []


def test_discovery_is_found_by_either_wrapper_name(home, store_dir):
    check = jobs.create_job("c", "0 10 * * *", name="a")
    digest = jobs.create_job("d", "0 10 * * *", name="b")
    disc = jobs.create_job(None, "30 3 * * *", name="c", script="companion_discover.py", no_agent=True)
    store = companion.load_store(store_dir)
    store["settings"].update(check_job_id=check["id"], digest_job_id=digest["id"])
    companion.save_store(store_dir, store)
    companion_chat.state(home, now=NOW)
    assert jobs.get_job(disc["id"])["managed_role"] == "discovery"
