"""Resuming a paused job never leaves a past ``next_run_at``: a slot that elapsed while the job
was paused is not replayed (a user pause is a decision, so no catch-up burst); the job comes
back on its next future slot. A job already resumed with a stale slot is still re-anchored."""

from datetime import datetime, timedelta, timezone

from cron.jobs import (
    create_job, get_due_jobs, get_job, load_jobs, pause_job, resume_job, save_jobs)

import pytest

UTC = timezone.utc


@pytest.fixture()
def tmp_cron_dir(tmp_path, monkeypatch):
    monkeypatch.setattr("cron.jobs.CRON_DIR", tmp_path / "cron")
    monkeypatch.setattr("cron.jobs.JOBS_FILE", tmp_path / "cron" / "jobs.json")
    monkeypatch.setattr("cron.jobs.OUTPUT_DIR", tmp_path / "cron" / "output")
    return tmp_path


def _set_next(job_id, value):
    rows = load_jobs()
    next(r for r in rows if r["id"] == job_id)["next_run_at"] = value
    save_jobs(rows)


def test_resume_after_user_pause_moves_past_slot_to_next_future_slot(tmp_cron_dir, monkeypatch):
    now = datetime(2026, 12, 12, 22, 0, 0, tzinfo=UTC)
    monkeypatch.setattr("cron.jobs._hermes_now", lambda: now)
    job = create_job(prompt="digest", schedule="0 10 * * *", deliver="local")
    _set_next(job["id"], datetime(2026, 12, 10, 10, 0, tzinfo=UTC).isoformat())
    pause_job(job["id"], reason="user")

    resumed = resume_job(job["id"])

    assert datetime.fromisoformat(resumed["next_run_at"]) > now
    assert job["id"] not in {j["id"] for j in get_due_jobs()}


def test_already_resumed_job_with_past_slot_is_not_left_past(tmp_cron_dir, monkeypatch):
    now = datetime(2026, 12, 12, 22, 0, 0, tzinfo=UTC)
    monkeypatch.setattr("cron.jobs._hermes_now", lambda: now)
    job = create_job(prompt="check", schedule="0 10,12,14 * * *", deliver="local")
    _set_next(job["id"], datetime(2026, 12, 9, 16, 0, tzinfo=UTC).isoformat())

    resume_job(job["id"])  # idempotent resume of an enabled job with a stale slot
    stored = get_job(job["id"])["next_run_at"]
    assert datetime.fromisoformat(stored) > now
    assert job["id"] not in {j["id"] for j in get_due_jobs()}
