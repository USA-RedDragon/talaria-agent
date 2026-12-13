"""``companion.settings`` through the gateway's own dispatcher and params validation (the path the
hub's Settings > Companion section takes), not the store functions."""
from __future__ import annotations

from datetime import datetime
from zoneinfo import ZoneInfo

import pytest

from cron import companion, jobs
from hermes_constants import get_hermes_home

CHI = ZoneInfo("America/Chicago")


@pytest.fixture
def server():
    from tui_gateway import server
    return server


@pytest.fixture
def three_jobs():
    store_dir = get_hermes_home() / "companion"
    check = jobs.create_job("check", "0 10,12,14,16,18,20,22,0,2 * * *", name="companion-check")
    digest = jobs.create_job("digest", "0 10 * * *", name="companion-digest")
    discover = jobs.create_job(None, "30 3 * * *", name="companion-discovery",
                               script="companion-discover.py", no_agent=True)
    store = companion.load_store(store_dir)
    store["settings"].update(active_start_hour=9, active_end_hour=23,
                             check_job_id=check["id"], digest_job_id=digest["id"],
                             discovery_job_id=discover["id"])
    companion.save_store(store_dir, store)
    return [check["id"], digest["id"], discover["id"]]


def rpc(server, **params):
    return server.handle_request({"id": "1", "method": "companion.settings", "params": params})


def ok(server, **params):
    resp = rpc(server, **params)
    assert "error" not in resp, resp
    return resp["result"]["settings"]


def test_digest_time_saves(server, three_jobs):
    assert ok(server, digest_time="09:45")["digest_time"] == "09:45"


def test_min_gap_hours_saves(server, three_jobs):
    assert ok(server, min_gap_hours=4)["min_gap_hours"] == 4


def test_user_name_and_github_user_save(server, three_jobs):
    s = ok(server, user_name="Katelyn", github_user="kitty")
    assert (s["user_name"], s["github_user"]) == ("Katelyn", "kitty")


def test_sources_save_and_merge(server, three_jobs):
    s = ok(server, sources={"hn": False})
    assert s["sources"]["hn"] is False and s["sources"]["github"] is True


def test_covered_add_and_remove(server, three_jobs):
    assert ok(server, covered_add=["weather", "chess"])["covered_topics"] == ["weather", "chess"]
    assert ok(server, covered_remove=["weather"])["covered_topics"] == ["chess"]


def test_the_switch_pauses_and_resumes_all_three_jobs(server, three_jobs):
    assert ok(server, enabled=False)["enabled"] is False
    for job_id in three_jobs:
        assert jobs.get_job(job_id)["state"] == "paused"
    assert ok(server, enabled=True)["enabled"] is True
    for job_id in three_jobs:
        job = jobs.get_job(job_id)
        assert (job["state"], job["enabled"]) == ("scheduled", True)
        assert datetime.fromisoformat(job["next_run_at"]) > datetime.now(CHI)


def test_all_the_hub_fields_in_one_call(server, three_jobs):
    s = ok(server, enabled=True, digest_time="10:15", min_gap_hours=2, sources={"hn": True},
           user_name="K", github_user="k", covered_add=["a"], covered_remove=["b"])
    assert s["digest_time"] == "10:15" and s["min_gap_hours"] == 2


@pytest.mark.parametrize("bad", [
    {"digest_time": "25:99"}, {"digest_time": "noon"}, {"digest_time": "03:00"},  # outside 9-23
    {"min_gap_hours": 99}, {"min_gap_hours": "x"}, {"min_gap_hours": -1},
    {"sources": {"nope": True}}, {"sources": ["hn"]},
    {"enabled": "false"}, {"enabled": 1},
    {"user_name": 5}, {"covered_add": "weather"},
])
def test_bad_values_are_refused_and_nothing_saves(server, three_jobs, bad):
    resp = rpc(server, **bad)
    assert "error" in resp, resp
    for job_id in three_jobs:
        assert jobs.get_job(job_id)["state"] == "scheduled"
    assert companion.load_store(get_hermes_home() / "companion")["settings"].get("digest_time") != "25:99"


def test_an_unknown_key_is_still_refused(server, three_jobs):
    resp = rpc(server, bogus=1)
    assert resp["error"]["code"] == 4000


def test_state_reports_the_keys_settings_accepts(server, three_jobs):
    state = server.handle_request({"id": "1", "method": "companion.state", "params": {}})["result"]
    writable = state["settings"]["writable"]
    for key in ("enabled", "digest_time", "min_gap_hours", "sources", "user_name", "github_user",
                "covered_add", "covered_remove", "daily_cap"):
        assert key in writable
    # every reported key is really accepted by the RPC
    from tui_gateway.contracts import METHODS
    assert set(writable) <= set(METHODS["companion.settings"].params.model_fields)
