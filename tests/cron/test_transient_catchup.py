"""Cron runs lost to a usage limit, a provider outage or a network outage re-run once the cause clears.

Contract (cron/transient_catchup.py): a run that fails for a transient reason leaves ONE pending
catch-up on the job record (jobs.json, so it survives a restart). The scheduler's service pass
checks it on a backoff ladder with a cheap readiness check (reset time, the pool's own room, a
successful model call elsewhere, an HTTP reachability probe), never a model call, and makes the
job due once when the cause clears. Later failed ticks collapse into the same catch-up; a regular
tick that runs fine satisfies it; a real failure never retries; old catch-ups are dropped with a
visible stamp.
"""

import json
from datetime import UTC, datetime, timedelta

import pytest

from cron import transient_catchup as tc
from cron.jobs import (
    claim_dispatch, create_job, get_due_jobs, get_job, load_jobs, mark_job_run, update_job,
)


@pytest.fixture
def home(tmp_path, monkeypatch):
    h = tmp_path / ".hermes"
    h.mkdir()
    monkeypatch.setenv("HERMES_HOME", str(h))
    return h


@pytest.fixture
def clock(monkeypatch):
    now = [datetime(2026, 12, 5, 15, 0, 30, tzinfo=UTC)]
    monkeypatch.setattr("cron.jobs._hermes_now", lambda: now[0])
    return now


def _due_ids():
    return {j["id"] for j in get_due_jobs()}


def _never(*_a, **_k):
    return False


def _always(*_a, **_k):
    return True


def _usage(resets_at=None, **extra):
    return {"reason": "usage_limit", "detail": "All Claude accounts are at their limit.",
            "resets_at": resets_at, "provider": "claude-pool", "model": "claude-sonnet-5-5", **extra}


def _net(**extra):
    return {"reason": "network", "detail": "ConnectError: [Errno -3] Temporary failure in name resolution",
            "provider": "claude-pool", **extra}


def test_usage_limit_then_recovery_reruns_exactly_once(home, clock):
    job = create_job("daily brief", "every 24h")
    reset = clock[0] + timedelta(hours=2)
    assert mark_job_run(job["id"], False, "All Claude accounts are at their limit.",
                        transient_failure=_usage(resets_at=reset.timestamp()))
    state = get_job(job["id"])[tc.STATE_KEY]
    assert state["reason"] == "usage_limit"
    # The first check waits for the provider's own reset time, not a blind ladder step.
    assert datetime.fromisoformat(state["next_check_at"]) >= reset

    clock[0] += timedelta(hours=1)
    assert tc.service_pending(probe=_always, primary_ready=_never) == []
    assert job["id"] not in _due_ids()

    clock[0] = reset + timedelta(minutes=2)
    tc.service_pending(probe=_never, primary_ready=_never)
    due = get_due_jobs()
    assert [j["id"] for j in due] == [job["id"]]
    assert due[0].get("_catchup_fire") is True

    assert mark_job_run(job["id"], True)
    assert tc.STATE_KEY not in get_job(job["id"])
    clock[0] += timedelta(minutes=5)
    tc.service_pending(probe=_always, primary_ready=_always)
    assert job["id"] not in _due_ids()


def test_usage_limit_without_reset_time_follows_the_pool(home, clock):
    job = create_job("weekly digest", "every 168h")
    assert mark_job_run(job["id"], False, "limit", transient_failure=_usage())
    clock[0] += timedelta(seconds=tc.BACKOFF_SECONDS[0] + 1)
    tc.service_pending(probe=_always, primary_ready=_never)
    assert job["id"] not in _due_ids(), "a reachable host says nothing about a usage limit"
    clock[0] += timedelta(seconds=tc.BACKOFF_SECONDS[1] + 1)
    tc.service_pending(probe=_never, primary_ready=_always)
    assert job["id"] in _due_ids()


def test_outage_probe_backs_off_then_reruns(home, clock):
    job = create_job("nightly report", "every 24h")
    start = clock[0]
    assert mark_job_run(job["id"], False, "API failed after 3 retries",
                        transient_failure={"reason": "provider_outage", "detail": "529 overloaded",
                                           "provider": "claude-pool"})
    probes = []

    def probe(provider):
        probes.append(clock[0])
        return False

    checks = []
    for _ in range(len(tc.BACKOFF_SECONDS) + 2):
        nxt = datetime.fromisoformat(get_job(job["id"])[tc.STATE_KEY]["next_check_at"])
        checks.append((nxt - clock[0]).total_seconds())
        clock[0] = nxt + timedelta(seconds=1)
        tc.service_pending(probe=probe, primary_ready=_never)
        assert job["id"] not in _due_ids()
    gaps = [round(g) for g in checks]
    assert gaps[: len(tc.BACKOFF_SECONDS)] == list(tc.BACKOFF_SECONDS)
    assert max(gaps) == tc.BACKOFF_SECONDS[-1], "the ladder is capped"
    assert len(probes) == len(checks)

    # Between checks the probe is never called (no tight loop).
    tc.service_pending(probe=probe, primary_ready=_never)
    assert len(probes) == len(checks)

    clock[0] = datetime.fromisoformat(get_job(job["id"])[tc.STATE_KEY]["next_check_at"]) + timedelta(seconds=1)
    tc.service_pending(probe=_always, primary_ready=_never)
    assert job["id"] in _due_ids()
    assert clock[0] - start < timedelta(hours=2)


def test_successful_model_call_elsewhere_clears_an_outage(home, clock):
    from agent import model_call_health

    job = create_job("nightly report", "every 24h")
    assert mark_job_run(job["id"], False, "down", transient_failure=_net())
    clock[0] += timedelta(seconds=tc.BACKOFF_SECONDS[0] + 1)
    model_call_health.note_success("claude-pool", at=clock[0].timestamp())
    try:
        tc.service_pending(probe=_never, primary_ready=_never)
        assert job["id"] in _due_ids()
    finally:
        model_call_health.reset()


def test_internet_outage_across_ticks_collapses_into_one_catchup(home, clock):
    clock[0] = datetime(2026, 12, 5, 15, 0, 5, tzinfo=UTC)
    job = create_job("hourly sync", "0 * * * *")
    first = clock[0].replace(second=0)
    assert mark_job_run(job["id"], False, "down",
                        transient_failure=_net(scheduled_for=first.isoformat()))
    for hour in (1, 2, 3):
        clock[0] = first + timedelta(hours=hour, seconds=5)
        # The regular tick comes first and fails the same way: still one catch-up.
        assert job["id"] in _due_ids()
        assert mark_job_run(job["id"], False, "down",
                            transient_failure=_net(scheduled_for=(first + timedelta(hours=hour)).isoformat()))
        pending = [j for j in load_jobs() if j.get(tc.STATE_KEY)]
        assert len(pending) == 1
    state = get_job(job["id"])[tc.STATE_KEY]
    assert state["missed"] == 4
    assert state["scheduled_for"] == first.isoformat()

    clock[0] = datetime.fromisoformat(state["next_check_at"]) + timedelta(seconds=1)
    tc.service_pending(probe=_always, primary_ready=_never)
    due = get_due_jobs()
    assert [j["id"] for j in due] == [job["id"]]
    note = tc.prompt_note(due[0])
    assert first.isoformat()[:16].replace("T", " ") in note or "15:00" in note
    assert "4" in note
    assert mark_job_run(job["id"], True)
    assert tc.STATE_KEY not in get_job(job["id"])


def test_regular_tick_satisfies_a_pending_catchup(home, clock):
    clock[0] = datetime(2026, 12, 5, 15, 0, 5, tzinfo=UTC)
    job = create_job("hourly sync", "0 * * * *")
    assert mark_job_run(job["id"], False, "down", transient_failure=_net())
    clock[0] = datetime(2026, 12, 5, 16, 0, 5, tzinfo=UTC)
    due = get_due_jobs()
    assert [j["id"] for j in due] == [job["id"]]
    assert tc.prompt_note(due[0]), "the regular run says it also covers the missed one"
    assert mark_job_run(job["id"], True)
    assert tc.STATE_KEY not in get_job(job["id"])


def test_real_job_error_is_not_retried(home, clock):
    job = create_job("nightly report", "every 24h")
    assert mark_job_run(job["id"], False, "RuntimeError: the script crashed")
    assert tc.STATE_KEY not in get_job(job["id"])
    assert tc.classify_failure(RuntimeError("the script crashed")) is None
    refusal = tc.CronAgentFailure("refused", {"failed": True, "failure_reason": "content_policy_blocked",
                                              "failure_retryable": False, "messages": []})
    assert tc.classify_failure(refusal) is None


def test_real_error_on_the_catchup_run_drops_it(home, clock):
    job = create_job("nightly report", "every 24h")
    assert mark_job_run(job["id"], False, "down", transient_failure=_net())
    assert mark_job_run(job["id"], False, "tool failed")
    assert tc.STATE_KEY not in get_job(job["id"])


def test_classification_of_provider_failures():
    usage = tc.CronAgentFailure("All Claude accounts are at their limit.", {
        "failed": True, "failure_reason": "rate_limit", "failure_retryable": False,
        "failure_resets_at": 1796500000.0, "messages": []})
    got = tc.classify_failure(usage)
    assert got["reason"] == "usage_limit" and got["resets_at"] == 1796500000.0

    over = tc.CronAgentFailure("API failed", {"failed": True, "failure_reason": "overloaded", "messages": []})
    assert tc.classify_failure(over)["reason"] == "provider_outage"
    five = tc.CronAgentFailure("API failed", {"failed": True, "failure_reason": "server_error", "messages": []})
    assert tc.classify_failure(five)["reason"] == "provider_outage"
    slow = tc.CronAgentFailure("API failed", {"failed": True, "failure_reason": "timeout", "messages": []})
    assert tc.classify_failure(slow)["reason"] == "network"

    import socket
    try:
        raise RuntimeError("provider resolve failed") from socket.gaierror(socket.EAI_AGAIN, "Temporary failure in name resolution")
    except RuntimeError as exc:
        assert tc.classify_failure(exc)["reason"] == "network"

    from agent.auxiliary_unavailable import ProviderCredentialsExhaustedError
    pool = ProviderCredentialsExhaustedError("all credentials cooling down", provider="claude-pool")
    assert tc.classify_failure(pool)["reason"] == "usage_limit"


def test_restart_while_pending_keeps_the_catchup(home, clock):
    job = create_job("nightly report", "every 24h")
    assert mark_job_run(job["id"], False, "down", transient_failure=_net())
    raw = json.loads((home / "cron" / "jobs.json").read_text())
    stored = next(j for j in (raw["jobs"] if isinstance(raw, dict) else raw) if j["id"] == job["id"])
    assert stored[tc.STATE_KEY]["reason"] == "network"
    # A new process starts with nothing in memory: the store alone drives the catch-up.
    import importlib
    importlib.reload(tc)
    clock[0] += timedelta(seconds=tc.BACKOFF_SECONDS[0] + 1)
    tc.service_pending(probe=_always, primary_ready=_never)
    assert job["id"] in _due_ids()


def test_stale_ready_catchup_whose_fire_was_lost_is_rearmed(home, clock):
    job = create_job("nightly report", "every 24h")
    assert mark_job_run(job["id"], False, "down", transient_failure=_net())
    clock[0] += timedelta(seconds=tc.BACKOFF_SECONDS[0] + 1)
    tc.service_pending(probe=_always, primary_ready=_never)
    # The tick advanced past the catch-up fire, then the process died before the run.
    update_job(job["id"], {"next_run_at": (clock[0] + timedelta(hours=23)).isoformat()})
    clock[0] += timedelta(hours=2)
    tc.service_pending(probe=_always, primary_ready=_never)
    assert job["id"] in _due_ids()


def test_oneshot_is_retried(home, clock):
    at = clock[0] - timedelta(seconds=10)
    job = create_job("pay the bill reminder", at.isoformat())
    assert job["id"] in _due_ids()
    assert claim_dispatch(job["id"])
    assert mark_job_run(job["id"], False, "limit", transient_failure=_usage())
    rec = get_job(job["id"])
    assert rec["enabled"] is True and rec.get("state") != "completed"
    assert rec[tc.STATE_KEY]["reason"] == "usage_limit"
    assert job["id"] not in _due_ids(), "held until the cause clears"

    clock[0] += timedelta(seconds=tc.BACKOFF_SECONDS[0] + 1)
    tc.service_pending(probe=_never, primary_ready=_always)
    due = get_due_jobs()
    assert [j["id"] for j in due] == [job["id"]]
    assert claim_dispatch(job["id"])
    assert mark_job_run(job["id"], True)
    rec = get_job(job["id"])
    assert rec is None or rec.get("state") == "completed"


def test_partial_delivery_is_not_repeated(home, clock):
    result = {"failed": True, "failure_reason": "overloaded", "messages": [
        {"role": "assistant", "content": "", "tool_calls": [{"id": "1", "type": "function", "function": {
            "name": "send_message", "arguments": json.dumps({"target": "telegram", "message": "Part one of the brief"})}}]},
        {"role": "tool", "tool_call_id": "1", "content": "{\"success\": true}"},
    ]}
    failure = tc.classify_failure(tc.CronAgentFailure("API failed", result))
    assert failure["partial"] and "Part one of the brief" in failure["partial"][0]

    job = create_job("brief", "every 24h")
    assert mark_job_run(job["id"], False, "API failed", transient_failure=failure)
    clock[0] += timedelta(seconds=tc.BACKOFF_SECONDS[0] + 1)
    tc.service_pending(probe=_always, primary_ready=_never)
    snap = get_due_jobs()[0]
    note = tc.prompt_note(snap)
    assert "Part one of the brief" in note and "do not send" in note.lower()
    assert "already" in tc.delivery_note(snap).lower()


def test_give_up_horizon_drops_with_a_visible_stamp(home, clock):
    at = clock[0] - timedelta(seconds=10)
    once = create_job("reminder", at.isoformat())
    assert claim_dispatch(once["id"])
    assert mark_job_run(once["id"], False, "down", transient_failure=_net())
    daily = create_job("daily", "every 24h")
    assert mark_job_run(daily["id"], False, "down", transient_failure=_net())

    clock[0] += timedelta(hours=25)
    dropped = tc.service_pending(probe=_never, primary_ready=_never)
    assert once["id"] in {j["id"] for j in dropped}
    rec = get_job(once["id"])
    assert rec is None or (tc.STATE_KEY not in rec and rec.get(tc.DROPPED_KEY))
    assert once["id"] not in _due_ids()
    # A daily job's horizon is longer (periods x N), so it is still pending.
    assert get_job(daily["id"]).get(tc.STATE_KEY)

    clock[0] += timedelta(days=3)
    dropped = tc.service_pending(probe=_never, primary_ready=_never)
    assert daily["id"] in {j["id"] for j in dropped}
    assert get_job(daily["id"])[tc.DROPPED_KEY]["reason"] == "network"


def test_horizon_is_configurable(home, clock, monkeypatch):
    monkeypatch.setattr(tc, "_config", lambda: {"retry_transient_oneshot_horizon_hours": 1})
    at = clock[0] - timedelta(seconds=10)
    once = create_job("reminder", at.isoformat())
    assert claim_dispatch(once["id"])
    assert mark_job_run(once["id"], False, "down", transient_failure=_net())
    clock[0] += timedelta(hours=2)
    assert once["id"] in {j["id"] for j in tc.service_pending(probe=_never, primary_ready=_never)}


def test_per_job_opt_out(home, clock):
    job = create_job("noisy", "every 24h", retry_transient=False)
    assert get_job(job["id"])["retry_transient"] is False
    assert not tc.enabled(get_job(job["id"]))
    assert mark_job_run(job["id"], False, "down", transient_failure=_net())
    assert tc.STATE_KEY not in get_job(job["id"])
    update_job(job["id"], {"retry_transient": None})
    assert tc.enabled(get_job(job["id"]))


def test_failure_notice_held_and_late_delivery_says_why(home, clock):
    job = create_job("brief", "every 24h")
    assert tc.will_retry(get_job(job["id"]), _net())
    assert mark_job_run(job["id"], False, "down", transient_failure=_net())
    clock[0] += timedelta(seconds=tc.BACKOFF_SECONDS[0] + 1)
    tc.service_pending(probe=_always, primary_ready=_never)
    snap = get_due_jobs()[0]
    line = tc.delivery_note(snap)
    assert "late" in line.lower() and "network" in line.lower()


def test_list_view_shows_pending_catchup(home, clock):
    from cron.job_args import _format_job

    job = create_job("brief", "every 24h")
    assert mark_job_run(job["id"], False, "down", transient_failure=_net())
    view = _format_job(get_job(job["id"]))
    assert view["catch_up_pending"]["reason"] == "network"
    assert view["catch_up_pending"]["next_check_at"]



# ---------------------------------------------------------------- scheduler wiring

def test_failed_agent_result_reaches_the_runner_classified():
    import cron.scheduler as sched

    result = {"failed": True, "completed": False, "failure_reason": "rate_limit", "failure_retryable": False,
              "failure_resets_at": 1796500000.0, "error": "All Claude accounts are at their limit.",
              "final_response": "All Claude accounts are at their limit.", "messages": []}
    with pytest.raises(RuntimeError) as info:
        sched._final_response_from_result(result, "j1", "brief", object)
    assert tc.classify_failure(info.value)["reason"] == "usage_limit"


def test_bookkeeping_tail_keeps_the_catchup_and_the_catchup_run_settles_it(home, clock, monkeypatch):
    import cron.scheduler as sched
    from cron.scheduler_bookkeeping import finish_completed_run

    monkeypatch.setattr(sched, "finish_execution", lambda *_a, **_kw: None)
    job = create_job("brief", "every 24h", repeat=3)
    snap = dict(get_job(job["id"]), _transient_failure=_net(), _scheduled_instant=None)
    assert finish_completed_run(sched._RunDelivery(job=snap, success=False, error="down"), None, "exec-1")
    rec = get_job(job["id"])
    assert rec[tc.STATE_KEY]["reason"] == "network"
    assert rec["repeat"]["completed"] == 1

    clock[0] += timedelta(seconds=tc.BACKOFF_SECONDS[0] + 1)
    tc.service_pending(probe=_always, primary_ready=_never)
    due = get_due_jobs()[0]
    assert due["_catchup_fire"] is True
    content, *_ = sched._compose_run_delivery(due, success=True, error=None, final_response="The brief",
                                              output_file=None)
    assert content.startswith("⏰ Ran late") and content.endswith("The brief")
    assert finish_completed_run(sched._RunDelivery(job=due, success=True, error=None), None, "exec-2")
    rec = get_job(job["id"])
    assert tc.STATE_KEY not in rec
    assert rec["repeat"]["completed"] == 1, "the catch-up re-ran a slot that already counted"


def test_catchup_prompt_carries_the_note(home, clock):
    from cron.scheduler_prompt import _build_job_prompt

    job = create_job("brief", "every 24h")
    assert mark_job_run(job["id"], False, "down", transient_failure=_net())
    clock[0] += timedelta(seconds=tc.BACKOFF_SECONDS[0] + 1)
    tc.service_pending(probe=_always, primary_ready=_never)
    prompt = _build_job_prompt(get_due_jobs()[0])
    assert "This is a catch-up run" in prompt



def test_manual_run_lost_to_an_outage_keeps_its_notice(home, clock):
    from cron import extra_fire
    from cron.jobs import claim_job_for_fire, trigger_job

    job = create_job("brief", "every 24h")
    trigger_job(job["id"])
    assert job["id"] in _due_ids()
    snap = claim_job_for_fire(job["id"], return_job=True)
    assert extra_fire.is_extra(snap)
    assert not tc.applies_to_run(snap), "a run-now reports its own failure"
    assert tc.applies_to_run(get_job(job["id"]) | {"fire_claim": None})
    owner = snap["fire_claim"]["by"]
    assert mark_job_run(job["id"], False, "down", expected_fire_owner=owner)
    assert tc.STATE_KEY not in get_job(job["id"])
