"""SearXNG search via a user-hosted instance (``/search?format=json``).

Search-only — SearXNG aggregates upstream engines but does not fetch URLs.
Env: ``SEARXNG_URL=http://localhost:8080``.
"""

from __future__ import annotations

import logging
from typing import Any, Dict

from plugins.web._common import BaseWebSearchProvider, http_get_json, provider_env, search_fail, search_ok, setup_schema, titled_rows

logger = logging.getLogger(__name__)


def _unresponsive_engines(data: Any) -> str:
    """Name each engine SearXNG reports as unresponsive with its reason, e.g. ``brave (too many requests)``."""
    rows = data.get("unresponsive_engines") if isinstance(data, dict) else None
    if not isinstance(rows, list):
        return ""
    parts = []
    for row in rows:
        if isinstance(row, (list, tuple)) and row:
            reason = f" ({row[1]})" if len(row) > 1 and row[1] else ""
            parts.append(f"{row[0]}{reason}")
        elif isinstance(row, str) and row:
            parts.append(row)
    return ", ".join(parts)


class SearXNGWebSearchProvider(BaseWebSearchProvider):
    """Search via a user-hosted SearXNG instance."""

    NAME = "searxng"
    DISPLAY_NAME = "SearXNG"
    KEY_ENV = "SEARXNG_URL"

    def search(self, query: str, limit: int = 5) -> dict[str, Any]:
        base_url = provider_env("SEARXNG_URL").rstrip("/")
        if not base_url:
            return search_fail("SEARXNG_URL is not set")
        data, failure = http_get_json(
            "SearXNG", f"{base_url}/search",
            params={"q": query, "format": "json", "pageno": 1, "language": "en", "categories": "general"},
            headers={"Accept": "application/json"}, timeout=15, logger=logger, reach_target=f"SearXNG at {base_url}",
        )
        if failure is not None:
            return failure
        raw_results = data.get("results", [])
        # SearXNG may return a score field; sort descending and cap to limit.
        with_content = (r for r in raw_results if isinstance(r.get("content"), str) and r["content"].strip())
        sorted_results = sorted(with_content, key=lambda r: float(r.get("score", 0)), reverse=True)[:limit]
        web_results = titled_rows(sorted_results, "content")
        logger.info("SearXNG search '%s': %d results (from %d raw, limit %d)", query, len(web_results), len(raw_results), limit)
        failed = _unresponsive_engines(data)
        if failed and not web_results:
            # An empty list with failed engines means the search did not run, not that nothing exists.
            return search_fail(
                f"SearXNG returned no results because its engines failed: {failed}. "
                "This is not proof that nothing exists; retry later or use another source."
            )
        result = search_ok(web_results)
        if failed and len(web_results) < limit:
            result["note"] = f"SearXNG engines failed, so there may be more results than these: {failed}."
        return result

    def get_setup_schema(self) -> dict[str, Any]:
        return setup_schema(
            "SearXNG", "free · self-hosted", "Free, privacy-respecting metasearch. Point SEARXNG_URL at your instance.",
            "SEARXNG_URL", "SearXNG instance URL (e.g. http://localhost:8080)", "https://searx.space/",
        )
