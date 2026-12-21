from datetime import UTC, datetime
from decimal import Decimal
from math import isfinite
from threading import Lock
from time import monotonic as _monotonic

import httpx

from agent.command_token_source import build_command_token_provider, materialize_probe_api_key
from hermes_cli.config import get_env_value_prefer_dotenv, is_provider_enabled, load_config
from hermes_cli.runtime_provider_custom import builtin_named_entries
from hermes_constants import get_hermes_home
from utils.urls import base_url_origin


_BASE_URL = "https://openrouter.ai/api/v1"
_TTL_SECONDS = 60


class _BalanceCache:
    def __init__(self) -> None:
        self.lock = Lock()
        self.expires_at = float("-inf")
        self.value: dict | None = None


_caches: dict[str, _BalanceCache] = {}
_cache_lock = Lock()


def read_balance() -> dict | None:
    home = str(get_hermes_home().resolve())
    with _cache_lock:
        cache = _caches.get(home)
        if cache is None:
            cache = _caches[home] = _BalanceCache()
    with cache.lock:
        if _monotonic() >= cache.expires_at:
            cache.value = _fetch_balance()
            cache.expires_at = _monotonic() + _TTL_SECONDS
        return cache.value


def _amount(data: dict, name: str) -> float:
    value = data[name]
    if type(value) not in (int, float) or not isfinite(value):
        raise ValueError("Invalid OpenRouter amount")
    return float(value)


def _credential() -> str:
    providers = load_config().get("providers") or {}
    if not isinstance(providers, dict):
        return ""
    entry = next(iter(builtin_named_entries("openrouter", providers).values()), {})
    if not isinstance(entry, dict) or not is_provider_enabled(entry):
        return ""
    endpoint = entry.get("base_url")
    if endpoint and base_url_origin(endpoint) != base_url_origin(_BASE_URL):
        return ""
    if command := entry.get("key_cmd"):
        return materialize_probe_api_key(build_command_token_provider(command, "openrouter"))
    name = entry.get("key_env") or entry.get("api_key_env") or "OPENROUTER_API_KEY"
    return (get_env_value_prefer_dotenv(name) or "").strip()


def _fetch_balance() -> dict | None:
    try:
        if not (token := _credential()):
            return None
        headers = {"Authorization": f"Bearer {token}", "Accept": "application/json"}
        with httpx.Client(timeout=4.0, headers=headers) as client:
            credits = client.get(f"{_BASE_URL}/credits").raise_for_status().json()["data"]
            key = client.get(f"{_BASE_URL}/key").raise_for_status().json()["data"]
        bought = _amount(credits, "total_credits")
        total_usage = _amount(credits, "total_usage")
        balance = float(Decimal(str(bought)) - Decimal(str(total_usage)))
        remaining = None if key["limit_remaining"] is None else _amount(key, "limit_remaining")
        if not isfinite(balance):
            return None
        return {
            "provider": "openrouter",
            "balance_usd": balance if remaining is None else min(balance, remaining),
            "bought_usd": bought,
            "spent_week_usd": _amount(key, "usage_weekly"),
            "spent_day_usd": _amount(key, "usage_daily"),
            "key_limit_remaining_usd": remaining,
            "observed_at": datetime.now(UTC).isoformat(),
        }
    except (httpx.HTTPError, KeyError, ValueError, TypeError, OverflowError):
        return None
