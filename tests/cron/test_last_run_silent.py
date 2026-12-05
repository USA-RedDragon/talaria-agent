"""A run that delivered nothing (the model answered [SILENT], or a gate skipped it) is marked on
the job as ``last_run_silent`` so a watcher of the job list does not announce it as a result."""

import pytest

from cron.jobs import create_job, get_job, mark_job_run


@pytest.fixture()
def tmp_cron_dir(tmp_path, monkeypatch):
    monkeypatch.setattr("cron.jobs.CRON_DIR", tmp_path / "cron")
    monkeypatch.setattr("cron.jobs.JOBS_FILE", tmp_path / "cron" / "jobs.json")
    monkeypatch.setattr("cron.jobs.OUTPUT_DIR", tmp_path / "cron" / "output")
    return tmp_path


def test_silent_run_is_marked_and_the_next_real_run_clears_it(tmp_cron_dir):
    job = create_job(prompt="Check", schedule="every 1h")
    assert get_job(job["id"])["last_run_silent"] is False
    assert mark_job_run(job["id"], success=True, silent=True) is True
    assert get_job(job["id"])["last_run_silent"] is True
    assert mark_job_run(job["id"], success=True) is True
    assert get_job(job["id"])["last_run_silent"] is False


def test_completed_run_without_delivery_is_silent(tmp_cron_dir):
    from types import SimpleNamespace
    from cron import scheduler_bookkeeping as bk
    seen = {}

    def mark(job_id, success, error, **kw):
        seen.update(kw)
        return True

    from cron import scheduler
    d = SimpleNamespace(job={"id": "j", "no_agent": True}, should_deliver=False, delivery_error=None,
                        success=True, error=None, blocked_config=False)
    import pytest as _p
    mp = _p.MonkeyPatch()
    try:
        mp.setattr(scheduler, "mark_job_run", mark)
        mp.setattr(scheduler, "finish_execution", lambda *a, **kw: None)
        try:
            bk.finish_completed_run(d, None, "e1")
        except Exception:
            pass  # only the mark call matters here
    finally:
        mp.undo()
    assert seen.get("silent") is True
