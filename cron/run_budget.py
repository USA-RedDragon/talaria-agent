"""A per-run budget for a cron job: tokens, wall-clock seconds and named tool calls.

A job sets ``budget: {"tokens": 60000, "seconds": 480, "tools": {"browser_navigate": 3},
"daily": {"delegate_task": 1}, "grant": {"delegate_task": {"tokens": 150000, "seconds": 600}}}``.
``daily`` counts a tool across the job's runs per local day (kept in ``cron/budget/<job>.json``);
``grant`` adds tokens and seconds to the run once a call to that tool is allowed (a capped deep task). The
scheduler binds it for the run (:func:`bind`); every model reply charges its tokens
(:func:`charge_usage`, called from agent/turn_usage.py) and every tool call asks :func:`check_tool`
first (model_tools.py). Once the tokens or the time are spent, every tool except the ones in
``always`` (the companion's own record tool) is refused with a message telling the model to give
its final answer now; a tool over its own count is refused the same way.

Tokens are billed-equivalent: uncached input + cache writes + output + a tenth of cache reads, so a
large cached system prompt does not eat the budget it costs almost nothing for.
"""

from __future__ import annotations

import contextvars
import time
from dataclasses import dataclass, field
from typing import Any, Optional


@dataclass
class RunBudget:
    tokens: int = 0  # 0 = no token limit
    seconds: float = 0.0  # 0 = no time limit
    tools: dict[str, int] = field(default_factory=dict)
    always: tuple[str, ...] = ("companion",)
    daily: dict[str, int] = field(default_factory=dict)
    grant: dict[str, dict[str, float]] = field(default_factory=dict)
    job_id: str = ""
    started: float = field(default_factory=time.monotonic)
    used_tokens: int = 0
    used_tools: dict[str, int] = field(default_factory=dict)

    def spent(self) -> str:
        if self.tokens and self.used_tokens >= self.tokens:
            return f"token budget spent ({self.used_tokens}/{self.tokens})"
        if self.seconds and time.monotonic() - self.started >= self.seconds:
            return f"time budget spent ({int(self.seconds)} s)"
        return ""

    def summary(self) -> dict[str, Any]:
        return {"tokens": self.used_tokens, "seconds": round(time.monotonic() - self.started, 1),
                "tools": dict(self.used_tools)}


_current: contextvars.ContextVar[Optional[RunBudget]] = contextvars.ContextVar("cron_run_budget", default=None)


def normalize(value: Any) -> Optional[dict[str, Any]]:
    """The job's ``budget`` field: None, or ``{tokens, seconds, tools}`` with non-negative numbers."""
    if value in (None, "", {}, False):
        return None
    if not isinstance(value, dict):
        raise ValueError("budget must be an object: {tokens, seconds, tools}.")
    out: dict[str, Any] = {}
    for key in ("tokens", "seconds"):
        if value.get(key) is not None:
            number = float(value[key])
            if number < 0:
                raise ValueError(f"budget.{key} must be 0 or more.")
            out[key] = int(number) if key == "tokens" else number
    tools = value.get("tools") or {}
    if not isinstance(tools, dict):
        raise ValueError("budget.tools must map a tool name to a count.")
    if tools:
        out["tools"] = {str(k): int(v) for k, v in tools.items() if int(v) >= 0}
    daily = value.get("daily") or {}
    if not isinstance(daily, dict):
        raise ValueError("budget.daily must map a tool name to a count per day.")
    if daily:
        out["daily"] = {str(k): int(v) for k, v in daily.items() if int(v) >= 0}
    grant = value.get("grant") or {}
    if not isinstance(grant, dict) or not all(isinstance(g, dict) for g in grant.values()):
        raise ValueError("budget.grant must map a tool name to {tokens, seconds}.")
    if grant:
        out["grant"] = {str(k): {"tokens": int(g.get("tokens") or 0), "seconds": float(g.get("seconds") or 0)}
                        for k, g in grant.items()}
    unknown = set(value) - {"tokens", "seconds", "tools", "daily", "grant"}
    if unknown:
        raise ValueError(f"budget has unknown key(s): {', '.join(sorted(unknown))}.")
    return out or None


def bind(spec: Optional[dict[str, Any]], job_id: str = "") -> Optional[contextvars.Token]:
    if not spec:
        return None
    return _current.set(RunBudget(tokens=int(spec.get("tokens") or 0), seconds=float(spec.get("seconds") or 0),
                                  tools=dict(spec.get("tools") or {}), daily=dict(spec.get("daily") or {}),
                                  grant=dict(spec.get("grant") or {}), job_id=job_id))


def _daily_path(job_id: str):
    from hermes_constants import get_hermes_home
    return get_hermes_home() / "cron" / "budget" / f"{job_id}.json"


def _today() -> str:
    from hermes_time import now
    return now().date().isoformat()


def _daily_counts(job_id: str) -> dict[str, int]:
    import json
    try:
        data = json.loads(_daily_path(job_id).read_text(encoding="utf-8"))
    except (OSError, ValueError):
        return {}
    return data.get("counts") or {} if data.get("day") == _today() else {}


def _daily_add(job_id: str, name: str) -> None:
    import json
    import os
    counts = _daily_counts(job_id)
    counts[name] = counts.get(name, 0) + 1
    path = _daily_path(job_id)
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_suffix(".tmp")
    tmp.write_text(json.dumps({"day": _today(), "counts": counts}), encoding="utf-8")
    os.replace(tmp, path)


def unbind(token: Optional[contextvars.Token]) -> None:
    if token is not None:
        _current.reset(token)


def current() -> Optional[RunBudget]:
    return _current.get()


def charge_usage(usage: Any, completion_tokens: int = 0) -> None:
    budget = _current.get()
    if budget is None:
        return
    get = (lambda k: int(getattr(usage, k, 0) or 0))
    output = get("output_tokens") or int(completion_tokens or 0)
    budget.used_tokens += get("input_tokens") + get("cache_write_tokens") + output + get("cache_read_tokens") // 10


def check_tool(name: str) -> Optional[str]:
    """None when the call may run, else the refusal text for the model."""
    budget = _current.get()
    if budget is None:
        return None
    if name in budget.always:
        return None
    spent = budget.spent()
    if spent:
        return (f"This run's {spent}. No more tools: give your final answer now from what you have "
                "(or [SILENT]).")
    limit = budget.tools.get(name)
    if limit is not None:
        if budget.used_tools.get(name, 0) >= limit:
            return f"This run may call {name} at most {limit} time(s). Use what you have."
    per_day = budget.daily.get(name)
    if per_day is not None and budget.job_id:
        if _daily_counts(budget.job_id).get(name, 0) >= per_day:
            return f"{name} may run at most {per_day} time(s) a day for this job, and today's is used."
        _daily_add(budget.job_id, name)
    budget.used_tools[name] = budget.used_tools.get(name, 0) + 1
    extra = budget.grant.get(name)
    if extra:
        if budget.tokens:
            budget.tokens += int(extra.get("tokens") or 0)
        if budget.seconds:
            budget.seconds += float(extra.get("seconds") or 0)
    return None
