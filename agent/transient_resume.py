"""Automatic resume of a turn that still ended on a transient provider error.

The agent's own retry ladder already waited ``agent.transient_retry_window`` seconds for the provider. A
turn that still ends on a transient transport verdict (relay or DNS failure, dropped connection, timeout,
5xx, overloaded) is not the user's to restart by hand: the gateway queues a resume of the chat's turn and
a subagent's lane continues its own conversation, each at most ``agent.transient_resume_attempts`` times
(default 3), the first after ``agent.transient_resume_delay`` seconds (default 60), doubling each time.
Every other failure (auth, billing, a bad request, context overflow, a provider's own user line) keeps
ending the turn as before.
"""
from __future__ import annotations

from typing import Any, Optional

RESUME_TEXT = (
    "[The model provider was unreachable for several minutes (a transient network or provider outage), so "
    "your previous turn stopped before it finished. The provider may be back now. Continue the task from "
    "where it stopped; do not redo finished steps. If a later message from the user changed the task, "
    "follow that instead.]"
)
DISPLAY_TEXT = "The model provider was unreachable; continuing the last turn automatically."

DEFAULT_ATTEMPTS = 3
DEFAULT_DELAY_S = 60.0
_MAX_DELAY_S = 900.0


def _transient_reason_values() -> frozenset:
    from agent.error_classifier import TRANSIENT_REASONS
    return frozenset(reason.value for reason in TRANSIENT_REASONS)


def is_transient_failure(result: Any) -> bool:
    """A failed (not interrupted, not stopped) turn whose classified reason is a transient transport one."""
    if not isinstance(result, dict) or result.get("failed") is not True:
        return False
    if result.get("interrupted") is True or result.get("failure_retryable") is False:
        return False
    return str(result.get("failure_reason") or "") in _transient_reason_values()


def settings(config: Optional[dict]) -> tuple[int, float]:
    """``(attempts, first delay seconds)`` from a loaded config's ``agent`` section."""
    agent = (config or {}).get("agent") if isinstance(config, dict) else None
    agent = agent if isinstance(agent, dict) else {}
    try:
        attempts = max(int(agent.get("transient_resume_attempts", DEFAULT_ATTEMPTS)), 0)
    except (TypeError, ValueError):
        attempts = DEFAULT_ATTEMPTS
    try:
        delay = max(float(agent.get("transient_resume_delay", DEFAULT_DELAY_S)), 0.0)
    except (TypeError, ValueError):
        delay = DEFAULT_DELAY_S
    return attempts, delay


def delay_for(attempt: int, first_delay: float) -> float:
    """Wait before resume ``attempt`` (1-based): the first delay, doubling, capped at 15 minutes."""
    return min(first_delay * (2 ** max(attempt - 1, 0)), _MAX_DELAY_S)


def load_settings() -> tuple[int, float]:
    try:
        from hermes_cli.config import load_config_readonly
        return settings(load_config_readonly())
    except Exception:
        return DEFAULT_ATTEMPTS, DEFAULT_DELAY_S
