"""Re-run cron fires lost to a usage limit, a provider outage or a network outage once the cause clears.

A run that fails for a transient reason (``classify_failure``: a Claude session or weekly limit, a 5xx or
overload, a connection or DNS failure, a provider pool with no usable account at agent start) is not the
job's fault and must not be lost. ``mark_job_run`` leaves ONE pending catch-up on the job record
(``STATE_KEY`` in jobs.json, so it survives a gateway restart) instead of waiting a full period; the
failure notice is held while it is pending.

``service_pending`` runs at the top of every scheduler tick. It only looks at catch-ups whose
``next_check_at`` has come, so most ticks do no I/O, and it never calls a model:

* usage limit: wait for the provider's reset time when it gave one; before that, the pool's own
  ``primary_ready`` (an account has room by its usage reading) or a successful model call on the same
  provider by any chat clears it;
* outage or network: a successful model call by any chat clears it, else an HTTP reachability probe of
  the provider's host (any answer below 500).

A failed check moves ``next_check_at`` along ``BACKOFF_SECONDS`` (capped at the last step). A cleared one
makes the job due now (``fire_at``); the due scan lets that off-schedule instant fire once
(``is_catchup_fire``). A catch-up run that fails transiently again goes back on the ladder; one that
succeeds or fails for a real reason clears the state. A regular tick that comes first runs normally
and, when it succeeds, satisfies the catch-up; when it fails transiently it collapses into it
(``missed`` counts the runs it covers). One-shots are retried too: the failed one-shot stays enabled
and held (``holds_fire``) until its catch-up is due.

Give-up horizon: a catch-up whose newest missed run is older than the job's period x
``cron.retry_transient_horizon_periods`` (default 2, at least 1 h, at most
``cron.retry_transient_max_horizon_hours``, default 168) or, for one-shots,
``cron.retry_transient_oneshot_horizon_hours`` (default 24) is dropped: a ``missed`` ledger row, a
``DROPPED_KEY`` stamp shown by ``cronjob list``, and a failure notice.

On by default (``cron.retry_transient``); a job opts out with ``retry_transient: false`` and then keeps
the older behaviour (cron/unreachable_retry.py, cron/quota_hold.py).
"""

from __future__ import annotations

import logging
import time
from datetime import datetime, timedelta
from typing import Any, Callable, Optional

logger = logging.getLogger("cron.scheduler")

STATE_KEY = "catch_up_pending"
DROPPED_KEY = "catch_up_dropped"

# Seconds between readiness checks: 1, 2, 5, 10, then every 15 minutes.
BACKOFF_SECONDS: tuple[int, ...] = (60, 120, 300, 600, 900)
# A usage limit's reset time is measured by the provider; land just past it.
RESET_SLACK_SECONDS = 60
# A catch-up made due but never fired (the process died between the tick's advance and the run)
# is re-armed after this long.
STALE_READY_SECONDS = 1800
PROBE_TIMEOUT_SECONDS = 5.0

REASONS = {
    "usage_limit": "the Claude usage limit was reached",
    "provider_outage": "the model provider was down or overloaded",
    "network": "the network or DNS was unreachable",
    "device": "the scheduled device or its tools were unavailable",
}

# Failure reasons the agent's classifier stamps on a failed turn (agent/error_classifier.py).
_USAGE_REASONS = frozenset({"rate_limit"})
_OUTAGE_REASONS = frozenset({"overloaded", "server_error", "upstream_rate_limit"})
_NETWORK_REASONS = frozenset({"timeout"})
# Tools whose call sends something out of the run before it ends.
_OUTWARD_TOOLS = frozenset({"send_message"})
_PARTIAL_EXCERPT = 300


class CronAgentFailure(RuntimeError):
    """A cron agent turn that ended failed. Carries the agent's result so the failure can be
    classified (``failure_reason``, ``failure_resets_at``) and what it already sent found."""

    def __init__(self, message: str, result: Optional[dict] = None):
        super().__init__(message)
        self.result = result or {}


def _jobs():
    from cron import jobs  # late: jobs imports this module
    return jobs


def _now() -> datetime:
    return _jobs()._hermes_now()


def _config() -> dict:
    try:
        from hermes_cli.config import load_config
        cron_cfg = (load_config() or {}).get("cron")
        return cron_cfg if isinstance(cron_cfg, dict) else {}
    except Exception:
        return {}


def _number(cfg: dict, key: str, default: float) -> float:
    try:
        value = float(cfg.get(key, default))
        return value if value > 0 else default
    except (TypeError, ValueError):
        return default


# ---------------------------------------------------------------- classification

def _chain(exc: Optional[BaseException]):
    seen: set[int] = set()
    while exc is not None and id(exc) not in seen and len(seen) < 12:
        seen.add(id(exc))
        yield exc
        exc = exc.__cause__ or exc.__context__


def _sent_before_failure(result: dict) -> list[str]:
    """What the run already sent out (``send_message`` calls), as short excerpts."""
    import json

    sent: list[str] = []
    for msg in result.get("messages") or []:
        if not isinstance(msg, dict) or msg.get("role") != "assistant":
            continue
        for call in msg.get("tool_calls") or []:
            fn = (call or {}).get("function") or {}
            if fn.get("name") not in _OUTWARD_TOOLS:
                continue
            try:
                args = json.loads(fn.get("arguments") or "{}")
            except (TypeError, ValueError):
                args = {}
            text = str(args.get("message") or args.get("text") or "").strip()
            target = str(args.get("target") or args.get("platform") or "").strip()
            excerpt = text[:_PARTIAL_EXCERPT] + ("…" if len(text) > _PARTIAL_EXCERPT else "")
            sent.append(f"{target}: {excerpt}" if target else excerpt)
    return sent


def classify_failure(exc: BaseException, *, agent: Any = None) -> Optional[dict]:
    """``{"reason", "detail", "resets_at", "provider", "model", "partial"}`` for a transient failure,
    or None for a real one (the job's own error, a tool failure, a refusal, a bad config)."""
    from cron.device_startup import DeviceUnavailable
    from cron.scheduler_preflight import _is_transient_provider_resolve_error

    reason = None
    resets_at = None
    partial: list[str] = []
    provider = getattr(agent, "provider", None)
    model = getattr(agent, "model", None)
    for item in _chain(exc):
        if isinstance(item, DeviceUnavailable):
            reason = "device"
            break
        if isinstance(item, CronAgentFailure):
            result = item.result or {}
            fr = str(result.get("failure_reason") or "")
            partial = _sent_before_failure(result)
            if fr in _USAGE_REASONS or (fr == "billing" and result.get("failure_resets_at")):
                reason = "usage_limit"
                value = result.get("failure_resets_at")
                resets_at = float(value) if isinstance(value, (int, float)) and value > 0 else None
            elif fr in _OUTAGE_REASONS:
                reason = "provider_outage"
            elif fr in _NETWORK_REASONS:
                reason = "network"
            break
        if type(item).__name__ in {"ProviderCredentialsExhaustedError", "PoolExhausted"}:
            reason = "usage_limit"
            value = getattr(item, "hermes_resets_at", None)
            resets_at = float(value) if isinstance(value, (int, float)) and value > 0 else None
            provider = provider or getattr(item, "provider", None)
            break
        try:
            from hermes_cli.auth import AuthError, is_rate_limited_auth_error
            if isinstance(item, AuthError) and is_rate_limited_auth_error(item):
                reason = "usage_limit"
                from cron.quota_hold import hold_seconds_from_failure
                hint = hold_seconds_from_failure(item)
                if hint:
                    resets_at = time.time() + float(hint)
                break
        except ImportError:
            pass
    if reason is None and _is_transient_provider_resolve_error(exc):
        reason = "network"
    if reason is None:
        return None
    return {"reason": reason, "detail": " ".join(str(exc).split())[:300], "resets_at": resets_at,
            "provider": provider, "model": model, "partial": partial}


# ---------------------------------------------------------------- policy

def enabled(job: dict, cfg: Optional[dict] = None) -> bool:
    """The job's own ``retry_transient`` wins; otherwise ``cron.retry_transient`` (default on).
    Script-only jobs never reach a model."""
    if job.get("no_agent"):
        return False
    value = job.get("retry_transient")
    if isinstance(value, bool):
        return value
    cfg = _config() if cfg is None else cfg
    return cfg.get("retry_transient", True) is not False


def applies_to_run(job: dict) -> bool:
    """Whether a failed run of this dispatch snapshot may leave a catch-up: enabled, and not a manual
    run-now (an extra fire is not a scheduled occurrence; it reports its failure as usual)."""
    from cron import extra_fire
    return enabled(job) and not extra_fire.is_extra(job)


def horizon_seconds(job: dict, cfg: Optional[dict] = None) -> float:
    cfg = _config() if cfg is None else cfg
    schedule = job.get("schedule") or {}
    if schedule.get("kind") == "once":
        return _number(cfg, "retry_transient_oneshot_horizon_hours", 24) * 3600
    cadence = _jobs()._schedule_cadence_seconds(schedule) or 86400
    span = cadence * _number(cfg, "retry_transient_horizon_periods", 2)
    return min(max(span, 3600.0), _number(cfg, "retry_transient_max_horizon_hours", 168) * 3600)


def _first_check(failure: dict, checks: int, now: datetime) -> datetime:
    resets_at = failure.get("resets_at")
    if failure.get("reason") == "usage_limit" and isinstance(resets_at, (int, float)) and resets_at > now.timestamp():
        return datetime.fromtimestamp(resets_at + RESET_SLACK_SECONDS, tz=now.tzinfo)
    return now + timedelta(seconds=BACKOFF_SECONDS[min(checks, len(BACKOFF_SECONDS) - 1)])


def will_retry(job: dict, failure: Optional[dict]) -> bool:
    """True when ``plan`` will keep a catch-up for this failure, so the failure notice is held."""
    if not failure or not enabled(job):
        return False
    from cron.jobs import _parse_aware
    state = job.get(STATE_KEY) or {}
    newest = _parse_aware(failure.get("scheduled_for") or "") or _now()
    if state.get("newest_missed"):
        newest = max(newest, _parse_aware(state["newest_missed"]) or newest)
    return (_now() - newest).total_seconds() < horizon_seconds(job)


def plan(job: dict, failure: dict, *, catchup_run: bool = False) -> Optional[str]:
    """Called by ``mark_job_run`` under the jobs lock after the schedule advanced for a failed run.
    Keeps or creates the one pending catch-up; returns "pending", "gave_up" or None (not applicable)."""
    from cron.jobs import _complete_job_record, _parse_aware

    if not enabled(job) or job.get("state") == "paused":
        clear(job)
        return None
    now = _now()
    scheduled = failure.get("scheduled_for") or now.isoformat()
    state = dict(job.get(STATE_KEY) or {})
    if not state:
        state = {"scheduled_for": scheduled, "since": now.isoformat(), "missed": 1, "checks": 0}
    elif not catchup_run and scheduled != state.get("newest_missed"):
        state["missed"] = int(state.get("missed") or 1) + 1
    prev, cur = _parse_aware(state.get("newest_missed") or ""), _parse_aware(scheduled)
    if prev is None or (cur is not None and cur >= prev):
        state["newest_missed"] = scheduled
    newest = state["newest_missed"]
    state.update(reason=failure.get("reason"), detail=str(failure.get("detail") or "")[:300],
                 provider=failure.get("provider") or state.get("provider"),
                 model=failure.get("model") or state.get("model"),
                 failed_at=now.isoformat())
    if failure.get("partial"):
        state["partial"] = (list(state.get("partial") or []) + list(failure["partial"]))[-5:]
    resets_at = failure.get("resets_at")
    state["resets_at"] = (datetime.fromtimestamp(resets_at, tz=now.tzinfo).isoformat()
                          if isinstance(resets_at, (int, float)) and resets_at > 0 else None)
    once = (job.get("schedule") or {}).get("kind") == "once"
    if (now - (_parse_aware(newest) or now)).total_seconds() >= horizon_seconds(job):
        _drop(job, state, now)
        if once:
            _complete_job_record(job)
        return "gave_up"
    # A catch-up run that failed again was a check that failed: one more step along the ladder.
    state["checks"] = int(state.get("checks") or 0) + (1 if catchup_run else 0)
    state["next_check_at"] = _first_check(failure, state["checks"], now).isoformat()
    state["ready"] = False
    state.pop("fire_at", None)
    job[STATE_KEY] = state
    if once:
        # The failed one-shot never really ran: keep it, held until its catch-up is due, and give
        # back the dispatch claim_dispatch took so the catch-up may claim it again.
        job.update(enabled=True, state="scheduled", next_run_at=state["next_check_at"])
        repeat = job.get("repeat") or {}
        if repeat.get("times") and int(repeat.get("completed") or 0) > 0:
            repeat["completed"] = int(repeat["completed"]) - 1
    logger.warning(
        "Job '%s': run failed because %s — catch-up for %s pending (covers %d run(s)); next check %s",
        job.get("name", job.get("id")), REASONS.get(state["reason"], state["reason"]),
        state["scheduled_for"], state["missed"], state["next_check_at"])
    return "pending"


def clear(job: dict) -> None:
    job.pop(STATE_KEY, None)


def _drop(job: dict, state: dict, now: datetime) -> None:
    job.pop(STATE_KEY, None)
    job[DROPPED_KEY] = {"at": now.isoformat(), "scheduled_for": state.get("scheduled_for"),
                        "missed": state.get("missed", 1), "reason": state.get("reason"),
                        "detail": state.get("detail")}
    logger.warning(
        "Job '%s': gave up the catch-up for %s (%s); it is older than the job's catch-up horizon",
        job.get("name", job.get("id")), state.get("scheduled_for"), state.get("reason"))


def is_catchup_fire(job: dict, next_run: Optional[str]) -> bool:
    state = job.get(STATE_KEY) or {}
    return bool(state.get("ready")) and bool(next_run) and state.get("fire_at") == next_run


def holds_fire(job: dict, next_run: Optional[str]) -> bool:
    """A one-shot waiting on its catch-up does not fire until the cause clears."""
    return (bool(job.get(STATE_KEY)) and (job.get("schedule") or {}).get("kind") == "once"
            and not is_catchup_fire(job, next_run))


# ---------------------------------------------------------------- readiness

def _provider_host(provider: Optional[str]) -> Optional[str]:
    from urllib.parse import urlparse

    name = str(provider or "").strip()
    base = ""
    if name:
        try:
            from providers import get_provider_profile
            profile = get_provider_profile(name)
            base = str(getattr(profile, "base_url", "") or "") if profile is not None else ""
        except Exception:
            base = ""
    parsed = urlparse(base)
    if parsed.scheme in {"http", "https"} and parsed.netloc:
        return f"{parsed.scheme}://{parsed.netloc}/"
    if "claude" in name.lower() or "anthropic" in name.lower() or base.startswith("process://"):
        return "https://api.anthropic.com/"
    return None


def http_probe(provider: Optional[str]) -> bool:
    """Reachability of the provider's host: any HTTP answer below 500. No model call, no tokens."""
    import urllib.error
    import urllib.request

    url = _provider_host(provider)
    if url is None:
        return True  # nothing to probe: the backoff step itself is the wait
    try:
        with urllib.request.urlopen(urllib.request.Request(url, method="GET"), timeout=PROBE_TIMEOUT_SECONDS) as r:
            return int(getattr(r, "status", 200)) < 500
    except urllib.error.HTTPError as exc:
        return exc.code < 500
    except Exception:
        return False


def pool_ready(provider: Optional[str], model: Optional[str]) -> bool:
    """The provider's own word that it can serve again (claude-pool: an account has room)."""
    try:
        from providers import get_provider_profile
        profile = get_provider_profile(str(provider or ""))
        ask = getattr(profile, "primary_ready", None)
        return bool(callable(ask) and ask(model=str(model or "")))
    except Exception:
        logger.debug("primary_ready check failed for %s", provider, exc_info=True)
        return False


def _ready(state: dict, now: datetime, probe: Callable, primary_ready: Callable, cache: dict) -> bool:
    from agent import model_call_health
    from cron.jobs import _parse_aware

    reason = state.get("reason")
    provider = state.get("provider")
    since = (_parse_aware(state.get("failed_at") or "") or now).timestamp()
    if reason == "usage_limit":
        resets_at = _parse_aware(state.get("resets_at") or "")
        if resets_at is not None and now >= resets_at:
            return True
        if model_call_health.success_since(since, provider=provider):
            return True
        key = ("pool", provider, state.get("model"))
        if key not in cache:
            cache[key] = primary_ready(provider, state.get("model"))
        return cache[key]
    if model_call_health.success_since(since, provider=None if reason == "network" else provider):
        return True
    key = ("probe", provider)
    if key not in cache:
        cache[key] = probe(provider)
    return cache[key]


def service_pending(*, probe: Optional[Callable] = None, primary_ready: Optional[Callable] = None) -> list[dict]:
    """Check every catch-up whose time has come; make cleared ones due now, push the rest along the
    ladder, drop those past their horizon. Returns the dropped jobs (for their notices)."""
    from cron.jobs import _complete_job_record, _jobs_lock, _parse_aware, load_jobs, save_jobs

    now = _now()
    candidates = [j for j in load_jobs() if j.get(STATE_KEY) and j.get("enabled", True)
                  and j.get("state") != "paused" and _check_due(j, now)]
    if not candidates:
        return []
    probe = probe or http_probe
    primary_ready = primary_ready or pool_ready
    cache: dict = {}
    verdicts: dict[str, str] = {}
    for job in candidates:
        state = job[STATE_KEY]
        newest = _parse_aware(state.get("newest_missed") or state.get("scheduled_for") or "") or now
        if (now - newest).total_seconds() >= horizon_seconds(job):
            verdicts[job["id"]] = "drop"
        elif state.get("ready"):
            verdicts[job["id"]] = "rearm"
        elif state.get("reason") == "device":
            from cron.device_startup import ready
            from cron.scheduler import _get_hermes_home
            available = ready(_get_hermes_home(), job["id"], require_hub="device-agents" in (job.get("enabled_toolsets") or ()))
            verdicts[job["id"]] = "ready" if available else "wait"
        else:
            verdicts[job["id"]] = "ready" if _ready(state, now, probe, primary_ready, cache) else "wait"
    dropped: list[dict] = []
    with _jobs_lock():
        jobs = load_jobs()
        for job in jobs:
            verdict = verdicts.get(job.get("id"))
            state = job.get(STATE_KEY)
            if verdict is None or not state:
                continue
            if verdict == "drop":
                _drop(job, state, now)
                if (job.get("schedule") or {}).get("kind") == "once":
                    _complete_job_record(job)
                dropped.append(dict(job))
            elif verdict in {"ready", "rearm"}:
                fire_at = now.isoformat()
                state.update(ready=True, fire_at=fire_at)
                job["next_run_at"] = fire_at
                if job.get("state") not in {"paused"}:
                    job["state"] = "scheduled"
                logger.info("Job '%s': cause cleared (%s) — catch-up for %s runs now",
                            job.get("name", job["id"]), state.get("reason"), state.get("scheduled_for"))
            else:
                state["checks"] = int(state.get("checks") or 0) + 1
                step = BACKOFF_SECONDS[min(state["checks"], len(BACKOFF_SECONDS) - 1)]
                state["next_check_at"] = (now + timedelta(seconds=step)).isoformat()
                if (job.get("schedule") or {}).get("kind") == "once":
                    job["next_run_at"] = state["next_check_at"]
        save_jobs(jobs)
    for job in dropped:
        _book_dropped(job)
    return dropped


def _check_due(job: dict, now: datetime) -> bool:
    from cron.jobs import _parse_aware

    state = job[STATE_KEY]
    if state.get("ready"):
        # Made due but the fire never happened (advanced, then the process died).
        fire_at = _parse_aware(state.get("fire_at") or "")
        return (fire_at is not None and job.get("next_run_at") != state.get("fire_at")
                and (now - fire_at).total_seconds() >= STALE_READY_SECONDS
                and not job.get("fire_claim"))
    at = _parse_aware(state.get("next_check_at") or "")
    return at is None or at <= now


def _book_dropped(job: dict) -> None:
    stamp = job.get(DROPPED_KEY) or {}
    try:
        from cron.executions import record_missed_occurrences
        record_missed_occurrences(
            str(job["id"]), count=int(stamp.get("missed") or 1), first_instant=stamp.get("scheduled_for"),
            detail=f"catch-up dropped after the horizon: {REASONS.get(stamp.get('reason'), stamp.get('reason'))}")
    except Exception:
        logger.warning("Job '%s': could not book its dropped catch-up", job.get("id"), exc_info=True)


# ---------------------------------------------------------------- what the run and the user see

def _when(value: Optional[str]) -> str:
    from cron.jobs import _parse_aware
    from hermes_time import safe_strftime

    at = _parse_aware(value or "")
    return safe_strftime(at, "%Y-%m-%d %H:%M %Z").strip() if at is not None else str(value or "?")


def prompt_note(job: dict) -> str:
    """Run-context lines for a run that carries a pending catch-up ("" when none)."""
    state = job.get(STATE_KEY) or {}
    if not state:
        return ""
    missed = int(state.get("missed") or 1)
    why = REASONS.get(state.get("reason"), str(state.get("reason")))
    if job.get("_catchup_fire"):
        lines = [f"This is a catch-up run: the run scheduled for {_when(state.get('scheduled_for'))} could not "
                 f"run then because {why}, so it is running late now."]
    else:
        lines = [f"The run scheduled for {_when(state.get('scheduled_for'))} could not run because {why}; "
                 "this run also covers it."]
    if missed > 1:
        lines.append(f"It covers {missed} scheduled runs that were missed since then; do the work once, "
                     "for the current time, and mention the gap if it matters.")
    if state.get("partial"):
        lines.append("An earlier attempt already sent the following before it failed. Do not send it "
                     "again; continue from where it stopped:")
        lines.extend(f"- {item}" for item in state["partial"])
    return "\n".join(lines)


def delivery_note(job: dict) -> str:
    """First line of the delivered result of a catch-up run ("" when none)."""
    state = job.get(STATE_KEY) or {}
    if not state:
        return ""
    why = REASONS.get(state.get("reason"), str(state.get("reason")))
    missed = int(state.get("missed") or 1)
    extra = f" It covers {missed} missed runs." if missed > 1 else ""
    if state.get("partial"):
        extra += " Part of it was already sent by the earlier attempt and is not repeated."
    if not job.get("_catchup_fire"):
        return f"⏰ This run also covers the run scheduled at {_when(state.get('scheduled_for'))}, which was missed because {why}.{extra}"
    return f"⏰ Ran late: this is the catch-up for the run scheduled at {_when(state.get('scheduled_for'))}, delayed because {why}.{extra}"


def pending_notice(job: dict) -> str:
    """Line for a failure notice that is delivered although a catch-up exists (it gave up)."""
    stamp = job.get(DROPPED_KEY) or {}
    if not stamp:
        return ""
    return (f"\nGave up on the catch-up for the run scheduled at {_when(stamp.get('scheduled_for'))}: "
            f"{REASONS.get(stamp.get('reason'), stamp.get('reason'))} for longer than the job's catch-up horizon.")


def list_view(job: dict) -> dict:
    """``cronjob list`` fields: the pending catch-up and its reason, or the last dropped one."""
    out: dict = {}
    state = job.get(STATE_KEY)
    if isinstance(state, dict):
        out["catch_up_pending"] = {
            "scheduled_for": state.get("scheduled_for"), "reason": state.get("reason"),
            "detail": state.get("detail"), "missed": state.get("missed", 1),
            "next_check_at": state.get("fire_at") if state.get("ready") else state.get("next_check_at"),
            "resets_at": state.get("resets_at"), "ready": bool(state.get("ready"))}
    if isinstance(job.get(DROPPED_KEY), dict):
        out["catch_up_dropped"] = job[DROPPED_KEY]
    return out
