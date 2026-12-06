"""A cron job's per-run budget refuses tools once tokens or time are spent, caps named tools per run and
per day, and a granted tool (the capped deep task) widens the run's budget once."""
from __future__ import annotations

from types import SimpleNamespace

import pytest

from cron import run_budget


@pytest.fixture
def home(tmp_path, monkeypatch):
    monkeypatch.setenv("HERMES_HOME", str(tmp_path))
    return tmp_path


def _run(spec, fn, job="job1"):
    token = run_budget.bind(run_budget.normalize(spec), job)
    try:
        return fn()
    finally:
        run_budget.unbind(token)


def test_no_budget_no_limits():
    assert run_budget.check_tool("web_search") is None


def test_tokens_spent_refuses_tools_but_not_the_record_tool():
    def run():
        run_budget.charge_usage(SimpleNamespace(input_tokens=900, output_tokens=200, cache_read_tokens=1000,
                                                cache_write_tokens=0))
        return run_budget.check_tool("web_search"), run_budget.check_tool("companion")
    refused, allowed = _run({"tokens": 1000}, run)
    assert "final answer" in refused and allowed is None


def test_cache_reads_count_a_tenth():
    def run():
        run_budget.charge_usage(SimpleNamespace(input_tokens=0, output_tokens=0, cache_read_tokens=5000,
                                                cache_write_tokens=0))
        return run_budget.current().used_tokens
    assert _run({"tokens": 1000}, run) == 500


def test_tool_count_per_run():
    def run():
        return [run_budget.check_tool("browser_navigate") for _ in range(4)]
    got = _run({"tools": {"browser_navigate": 3}}, run)
    assert got[:3] == [None, None, None] and "at most 3" in got[3]


def test_daily_count_persists_across_runs_and_grant_widens_the_run(home):
    spec = {"tokens": 100, "daily": {"delegate_task": 1}, "grant": {"delegate_task": {"tokens": 150000}}}

    def first():
        ok = run_budget.check_tool("delegate_task")
        return ok, run_budget.current().tokens
    ok, tokens = _run(spec, first)
    assert ok is None and tokens == 150100
    assert "a day" in _run(spec, lambda: run_budget.check_tool("delegate_task"))
    assert _run(spec, lambda: run_budget.check_tool("delegate_task"), job="other") is None


def test_normalize_rejects_bad_shapes():
    assert run_budget.normalize(None) is None
    with pytest.raises(ValueError):
        run_budget.normalize({"tokens": -1})
    with pytest.raises(ValueError):
        run_budget.normalize({"bogus": 1})
    with pytest.raises(ValueError):
        run_budget.normalize([1])


def test_the_scheduler_binds_the_jobs_budget_for_the_run():
    from cron.scheduler import _CronRunScope
    scope = _CronRunScope({"id": "b1", "name": "b", "budget": {"tokens": 10}}, "b1", "e1")
    scope.enter()
    try:
        assert run_budget.current().tokens == 10
    finally:
        scope.exit()
    assert run_budget.current() is None
