"""Companion active hours: a window that crosses midnight, the digest and the check honoring it,
and a logged reason for every gate verdict."""
import json
from datetime import datetime
from zoneinfo import ZoneInfo

import pytest

from cron import companion

CHI = ZoneInfo("America/Chicago")


def _at(day, hour, minute=0):
    return datetime(2026, 12, day, hour, minute, tzinfo=CHI)


@pytest.fixture
def store_dir(tmp_path):
    return tmp_path / "companion"


def _item(store):
    store["items"]["a1"] = {"id": "a1", "kind": "open_loop", "description": "Ship the RF board",
                            "session_id": "s1", "title": "RF", "first_seen": "2026-12-01T10:00:00-06:00",
                            "last_seen": "2026-12-04T10:00:00-06:00", "end_date": "2026-12-20", "status": "open"}


def _seed(store_dir, start, end):
    store = companion.load_store(store_dir)
    store["settings"].update(active_start_hour=start, active_end_hour=end)
    _item(store)
    companion.save_store(store_dir, store)


def _verdict(out):
    return json.loads(out.strip().splitlines()[-1])["wakeAgent"]


@pytest.mark.parametrize("hour,expected", [(9, False), (10, True), (23, True), (0, True), (2, True),
                                           (3, False), (7, False)])
def test_a_window_that_crosses_midnight(hour, expected):
    settings = {"active_start_hour": 10, "active_end_hour": 3}
    assert companion.in_active_hours(settings, hour) is expected


def test_a_same_day_window_is_unchanged():
    settings = {"active_start_hour": 8, "active_end_hour": 22}
    assert [h for h in range(24) if companion.in_active_hours(settings, h)] == list(range(8, 22))


def test_gate_wakes_inside_a_window_that_crosses_midnight(store_dir):
    _seed(store_dir, 10, 3)
    assert _verdict(companion.gate(store_dir, now=_at(7, 14))) is True
    _seed(store_dir, 10, 3)  # the first call stamped the item as reviewed
    store = companion.load_store(store_dir)
    store["items"]["a1"].pop("reviewed_at", None)
    companion.save_store(store_dir, store)
    assert _verdict(companion.gate(store_dir, now=_at(8, 1))) is True


def test_gate_names_the_active_hours_when_it_sleeps(store_dir):
    _seed(store_dir, 10, 3)
    out = companion.gate(store_dir, now=_at(7, 8))
    assert _verdict(out) is False
    assert "outside active hours (10:00-03:00 America/Chicago; it is 08:00)" in out


def test_digest_outside_active_hours_does_not_wake(store_dir):
    _seed(store_dir, 10, 3)
    out = companion.digest(store_dir, _at(7, 7, 30))
    assert _verdict(out) is False
    assert "outside active hours" in out


def test_digest_schedule_follows_active_hours_only_when_needed():
    assert companion.digest_cron({"active_start_hour": 10, "active_end_hour": 3}) == "0 10 * * *"
    assert companion.digest_cron({"active_start_hour": 6, "active_end_hour": 22}) == "30 7 * * *"


def test_digest_moves_to_the_start_of_a_default_window():
    assert companion.digest_cron({"active_start_hour": 8, "active_end_hour": 22}) == "0 8 * * *"


def test_check_schedule_covers_the_whole_window():
    assert companion.check_cron({"active_start_hour": 8, "active_end_hour": 22}) == "0 8,10,12,14,16,18,20 * * *"
    assert companion.check_cron({"active_start_hour": 10, "active_end_hour": 3}) == "0 10,12,14,16,18,20,22,0,2 * * *"


class _Jobs:
    def __init__(self, jobs):
        self.jobs, self.updates = jobs, []

    def get(self, job_id):
        return self.jobs.get(job_id)

    def update(self, job_id, updates):
        self.updates.append((job_id, updates))
        self.jobs[job_id] = {**self.jobs[job_id], "schedule": {"expr": updates["schedule"]}}


def test_sync_schedules_rewrites_only_a_differing_schedule(store_dir):
    _seed(store_dir, 10, 3)
    store = companion.load_store(store_dir)
    store["settings"].update(check_job_id="chk", digest_job_id="dig")
    jobs = _Jobs({"chk": {"schedule": {"kind": "cron", "expr": "0 8-21/2 * * *"}},
                  "dig": {"schedule": {"kind": "cron", "expr": "30 7 * * *"}}})
    companion.sync_schedules(store, get_job=jobs.get, update_job=jobs.update)
    assert dict(jobs.updates) == {"chk": {"schedule": "0 10,12,14,16,18,20,22,0,2 * * *"},
                                  "dig": {"schedule": "0 10 * * *"}}
    jobs.updates.clear()
    companion.sync_schedules(store, get_job=jobs.get, update_job=jobs.update)
    assert jobs.updates == []


def test_a_gate_skipped_run_record_carries_the_gates_reason():
    from cron.scheduler_prompt import _gate_reason
    out = 'outside active hours (10:00-03:00 America/Chicago; it is 08:00)\n{"wakeAgent": false}\n'
    assert _gate_reason(out) == "outside active hours (10:00-03:00 America/Chicago; it is 08:00)"
    assert _gate_reason('{"wakeAgent": false}\n') == ""


def test_saving_active_hours_moves_the_two_jobs(tmp_path, monkeypatch):
    from cron import companion_chat, jobs
    home = tmp_path / "home"
    d = home / "companion"
    store = companion.load_store(d)
    store["settings"].update(check_job_id="chk", digest_job_id="dig")
    companion.save_store(d, store)
    seen = {"chk": {"schedule": {"expr": "0 8-21/2 * * *"}}, "dig": {"schedule": {"expr": "30 7 * * *"}}}
    updates = {}
    monkeypatch.setattr(jobs, "get_job", lambda j: seen.get(j))
    monkeypatch.setattr(jobs, "update_job", lambda j, u: updates.setdefault(j, u))
    companion_chat.update_settings(home, {"active_start_hour": 10, "active_end_hour": 3}, now=_at(7, 12))
    assert updates == {"chk": {"schedule": "0 10,12,14,16,18,20,22,0,2 * * *"}, "dig": {"schedule": "0 10 * * *"}}


@pytest.mark.parametrize("command", ["gate", "digest"])
def test_the_gate_and_digest_scripts_move_jobs_saved_with_the_old_hours(tmp_path, monkeypatch, command):
    from cron import jobs
    from cron.scripts import companion as script
    home = tmp_path / "home"
    monkeypatch.setenv("HERMES_HOME", str(home))
    d = home / "companion"
    store = companion.load_store(d)
    store["settings"].update(active_start_hour=10, active_end_hour=3, check_job_id="chk", digest_job_id="dig")
    companion.save_store(d, store)
    seen = {"chk": {"schedule": {"expr": "0 8-21/2 * * *"}}, "dig": {"schedule": {"expr": "30 7 * * *"}}}
    updates = {}
    monkeypatch.setattr(jobs, "get_job", lambda j: seen.get(j))
    monkeypatch.setattr(jobs, "update_job", lambda j, u: updates.setdefault(j, u))
    monkeypatch.setattr(jobs, "get_cron_output_dir", lambda: tmp_path / "out")
    monkeypatch.setattr(companion, "gate", lambda *a, **k: '{"wakeAgent": false}\n')
    monkeypatch.setattr(companion, "digest", lambda *a, **k: '{"wakeAgent": false}\n')
    script.main([command])
    assert set(updates) == {"chk", "dig"}
