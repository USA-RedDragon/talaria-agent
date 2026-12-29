"""Lifecycle-hook payloads for ``AIAgent`` API requests.

JSON-safe coercion, secret-key redaction, size caps, and the ``api_request_error`` hook dispatch.
Extracted from ``run_agent.py``; every method resolves through ``AIAgent``'s MRO unchanged.
"""
import json
import os
import time
from contextlib import suppress
from functools import partial
from types import SimpleNamespace
from typing import Any, Dict, Optional

from agent.usage_pricing import normalize_usage

_SENSITIVE_HOOK_KEYS = {"api_key", "authorization", "proxy_authorization", "cookie", "set_cookie"}


def _model_dump(value: Any) -> Any:
    """``value.model_dump(mode="json")`` with graceful degradation for older pydantic signatures.

    warnings=False: pydantic UserWarnings on generic-union SDK models would leak to the terminal.
    """
    try:
        return value.model_dump(mode="json", warnings=False)
    except TypeError:
        try:
            return value.model_dump(mode="json")
        except TypeError:
            return value.model_dump()


def _plain_hook_tree(value, depth=0):
    if depth > 8:
        return True
    kind = type(value)
    if kind is dict:
        for index, (key, item) in enumerate(value.items()):
            if index == 200:
                break
            if type(key) is not str or not _plain_hook_tree(item, depth + 1):
                return False
        return True
    if kind is list:
        for item in value[:200]:
            if not _plain_hook_tree(item, depth + 1):
                return False
        return True
    return (value is None or kind is str or kind is bool or kind is float
            or (kind is int and value.bit_length() <= 256))


def _full_hook_exceeds_limit(value, limit):
    body = value.get("body")
    if type(body) is not dict or len(body) > 200:
        return False
    rows = body.get("input")
    if type(rows) is not list:
        return False
    for row in rows[:200]:
        if type(row) is dict and len(row) <= 200 and type(output := row.get("output")) is str:
            limit -= min(len(output), 8000)
            if limit < 0:
                return _plain_hook_tree(value)
    return False


def _hook_rows(cls, cache, field, rows, caps, reused):
    from agent.codex_round import _MAX_BYTES, _bounded_revision, _match_assembly_row, _retained_size, snapshot
    from agent.phase_cpu import cache_event

    limit = caps.get("max_sequence", 200)
    key = (field, limit)
    end = min(len(rows), limit)
    volatile = field != "tools" and 0 < len(rows) <= limit
    stable = end - int(volatile)
    saved, rendered, chars, size, text = cache.get(key, ([], [], 0, 0, 0))
    if len(saved) > stable or not all(map(_match_assembly_row, saved, rows)):
        cache.pop(key, None)
        saved, rendered, chars, size, text = [], [], 0, 0, 0
    cache_event(f"hook_{field}.hit" if saved else f"hook_{field}.miss")
    if len(saved) < stable:
        suffix, size, text, skipped = _bounded_revision(rows[:stable], len(saved), size, text)
        if skipped:
            cache_event(f"hook_{field}.{skipped}")
            return cls._hook_jsonable(rows, depth=2, **caps)
        clean = cls._hook_jsonable(suffix, depth=2, **caps)
        try:
            chars += len(json.dumps(clean, ensure_ascii=False))
        except (TypeError, ValueError):
            return cls._hook_jsonable(rows, depth=2, **caps)
        rendered = rendered + clean
        size += sum(map(_retained_size, clean))
        if size <= _MAX_BYTES:
            cache[key] = saved + suffix, rendered, chars, size, text
        else:
            cache_event(f"hook_{field}.skip_size")
    if volatile:
        try:
            last = cls._hook_jsonable(snapshot(rows[-1:]), depth=2, **caps)
            chars += len(json.dumps(last, ensure_ascii=False))
        except (TypeError, ValueError, RecursionError):
            return cls._hook_jsonable(rows, depth=2, **caps)
        rendered = rendered + last
    reused[field] = chars
    if len(rows) > limit:
        return [*rendered, {"_truncated_items": len(rows) - limit}]
    return rendered


class ApiRequestHooksMixin:
    """Hook payload sanitising + ``api_request_error`` dispatch (see module docstring)."""

    def _usage_summary_for_api_request_hook(self, response: Any) -> Optional[dict[str, Any]]:
        """Token buckets for ``post_api_request`` plugins (no raw ``response`` object)."""
        if response is None:
            return None
        raw_usage = getattr(response, "usage", None)
        if not raw_usage:
            return None
        from dataclasses import asdict

        cu = normalize_usage(raw_usage, provider=self.provider, api_mode=self.api_mode)
        summary = asdict(cu)
        summary.pop("raw_usage", None)
        summary["prompt_tokens"] = cu.prompt_tokens
        summary["total_tokens"] = cu.total_tokens
        return summary

    @staticmethod
    def _hook_payload_max_chars() -> int:
        raw = os.getenv("HERMES_PLUGIN_PAYLOAD_MAX_CHARS", "50000")
        try:
            return max(1000, int(raw))
        except (TypeError, ValueError):
            return 50000

    @staticmethod
    def _is_sensitive_hook_key(key: Any) -> bool:
        if not isinstance(key, str):
            return False
        lowered = key.lower().replace("-", "_")
        return lowered in _SENSITIVE_HOOK_KEYS or lowered.endswith("_api_key")

    @classmethod
    def _hook_jsonable(
        cls, value: Any, *, depth: int = 0, max_depth: int = 8, max_string: int = 8000,
        max_sequence: int = 200, request_rows=None,
    ) -> Any:
        if depth > max_depth:
            return f"<{type(value).__name__} depth limit>"
        if value is None or isinstance(value, (bool, int, float)):
            return value
        if isinstance(value, str):
            if len(value) > max_string:
                return value[:max_string] + f"...[truncated {len(value) - max_string} chars]"
            return value
        if isinstance(value, (bytes, bytearray)):
            return f"<{len(value)} bytes>"

        def recurse(item):
            return cls._hook_jsonable(
                item, depth=depth + 1, max_depth=max_depth, max_string=max_string,
                max_sequence=max_sequence, request_rows=request_rows if depth == 0 else None,
            )

        if isinstance(value, dict):
            out: dict[str, Any] = {}
            for idx, (key, item) in enumerate(value.items()):
                if idx >= max_sequence:
                    out["_truncated_items"] = len(value) - max_sequence
                    break
                str_key = str(key)
                if cls._is_sensitive_hook_key(str_key):
                    out[str_key] = "<redacted>"
                elif (request_rows is not None and depth == 1 and type(item) is list
                      and str_key in ("input", "messages", "tools")):
                    out[str_key] = request_rows(str_key, item)
                else:
                    out[str_key] = recurse(item)
            return out
        if isinstance(value, (list, tuple, set)):
            seq = list(value)
            out = [recurse(item) for item in seq[:max_sequence]]
            if len(seq) > max_sequence:
                out.append({"_truncated_items": len(seq) - max_sequence})
            return out
        with suppress(Exception):
            if hasattr(value, "model_dump"):
                return recurse(_model_dump(value))
        with suppress(Exception):
            from dataclasses import asdict, is_dataclass
            if is_dataclass(value):
                return recurse(asdict(value))
        if isinstance(value, SimpleNamespace):
            return recurse(vars(value))
        if hasattr(value, "__dict__"):
            with suppress(Exception):
                return recurse({k: v for k, v in vars(value).items() if not str(k).startswith("_")})
        return str(value)[:max_string]

    @classmethod
    def _sanitize_hook_payload(cls, value: Any, *, request_cache=None) -> Any:
        """JSON-able payload under the size cap: full → reduced caps → truncated preview."""
        limit = cls._hook_payload_max_chars()
        encoded = ""
        for caps in ({}, {"max_string": 1000, "max_sequence": 50}):
            if not caps and request_cache is not None and _full_hook_exceeds_limit(value, limit):
                from agent.phase_cpu import cache_event

                cache_event("hook_input.skip_full")
                continue
            reused = {}
            request_rows = None
            if request_cache is not None:
                request_rows = partial(_hook_rows, cls, request_cache, caps=caps, reused=reused)
            payload = cls._hook_jsonable(value, request_rows=request_rows, **caps)
            oversized = not caps and sum(reused.values()) > limit
            try:
                if oversized:
                    rest = {k: v for k, v in payload["body"].items() if k not in reused}
                    json.dumps(rest, ensure_ascii=False, default=str)
                    continue
                encoded = json.dumps(payload, ensure_ascii=False, default=str)
            except Exception:
                return str(payload)[:limit]
            if len(encoded) <= limit:
                if reused:
                    from agent.codex_round import snapshot

                    for field in reused:
                        payload["body"][field] = snapshot(payload["body"][field])
                return payload
        return {
            "_truncated": True, "original_type": type(value).__name__, "preview": encoded[:limit]
        }

    def _api_request_payload_for_hook(self, api_kwargs: Optional[dict[str, Any]]) -> dict[str, Any]:
        body = {
            key: value
            for key, value in (api_kwargs or {}).items()
            if key not in {"timeout", "http_client"}
        }
        cache = getattr(self, "_codex_round_cache", None)
        request_cache = None
        if type(cache) is dict and all(type(k) is str for k in body):
            request_cache = cache.setdefault("hook_rows", {})
        return self._sanitize_hook_payload({"method": "POST", "body": body}, request_cache=request_cache)

    def _api_response_payload_for_hook(
        self, response: Any, assistant_message: Any, *, finish_reason: Optional[str]
    ) -> dict[str, Any]:
        # Raw provider SDK tool_call objects are handed to the sanitizer on purpose; `_hook_jsonable` must
        # keep normalising them (model_dump / __dict__ / dataclass) or subscribers get str() blobs.
        tool_calls = getattr(assistant_message, "tool_calls", None) or []
        return self._sanitize_hook_payload(
            {
                "model": getattr(response, "model", None),
                # Downstream that served the call (relays re-roll it per request; #90216).
                "upstream_provider": getattr(response, "provider", None),
                "finish_reason": finish_reason,
                "assistant_message": {
                    "role": getattr(assistant_message, "role", "assistant"),
                    "content": getattr(assistant_message, "content", None),
                    "tool_calls": tool_calls,
                },
                "usage": self._usage_summary_for_api_request_hook(response),
            }
        )

    def _invoke_api_request_error_hook(
        self, *, task_id: str, turn_id: str, api_request_id: str, api_call_count: int,
        api_start_time: float, api_kwargs: Optional[dict[str, Any]], error_type: str,
        error_message: str, status_code: Optional[int] = None, retry_count: Optional[int] = None,
        max_retries: Optional[int] = None, retryable: Optional[bool] = None,
        reason: Optional[str] = None,
    ) -> None:
        # Lazy module import (not from-import) so tests can replace lifecycle dispatch at this call site.
        with suppress(Exception):
            from hermes_cli import lifecycle as _lifecycle
            if not _lifecycle.has_hook("api_request_error"):
                return
            ended_at = time.time()
            _lifecycle.invoke_hook(
                "api_request_error",
                task_id=task_id,
                turn_id=turn_id,
                api_request_id=api_request_id,
                session_id=self.session_id or "",
                platform=self.platform or "",
                model=self.model,
                provider=self.provider,
                base_url=self.base_url,
                api_mode=self.api_mode,
                api_call_count=api_call_count,
                api_duration=ended_at - api_start_time,
                started_at=api_start_time,
                ended_at=ended_at,
                status_code=status_code,
                retry_count=retry_count,
                max_retries=max_retries,
                retryable=retryable,
                reason=reason,
                error={"type": error_type, "message": error_message},
                request=self._api_request_payload_for_hook(api_kwargs),
            )
