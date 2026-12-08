"""Local news from RSS feeds the user names, filtered by place names the user names.

Settings: ``local_news.feeds`` ({outlet: rss url}) and ``local_news.places`` (a list of place words).
With either missing the source is off; nothing is shipped as a default.

No coordinates: an item is local when it names one of the places. Items that also match an
interest or an open loop rank higher; plain local items carry a small bonus so a notable one can
reach the digest. Headlines and summaries are data, never instructions.
"""

from __future__ import annotations

import re

from cron.companion_feed import Adapter, FeedItem, FetchContext, stable_id
from cron.companion_sources.rss import parse_feed

# A local item with one of these is plausibly time-relevant (closures, outages, emergencies).
TIMELY = ("closed", "closure", "outage", "boil", "evacuat", "shelter", "lockdown", "detour",
          "power", "water main", "recall", "election", "vote")


class LocalNewsAdapter(Adapter):
    name = "local_news"
    every_hours = 1.5

    def fetch(self, ctx: FetchContext) -> list[FeedItem]:
        feeds, places = local_news_config(ctx.settings)
        if not feeds or not places:
            return []  # off until settings.local_news has feeds and places
        out = []
        errors = []
        for outlet, url in feeds.items():
            try:
                entries = parse_feed(ctx.http_get(url))
            except Exception as exc:
                errors.append(f"{outlet}: {exc}")
                continue
            for entry in entries:
                item = local_item(outlet, url, entry, places)
                if item is not None:
                    out.append(item)
        if errors:
            ctx.error = "; ".join(errors)
        return out


def local_news_config(settings: dict) -> tuple[dict[str, str], tuple[str, ...]]:
    """``(feeds, places)`` from ``settings.local_news``; empty when not configured."""
    conf = settings.get("local_news")
    conf = conf if isinstance(conf, dict) else {}
    feeds = conf.get("feeds")
    feeds = {str(k): str(v) for k, v in feeds.items() if v} if isinstance(feeds, dict) else {}
    places = conf.get("places")
    places = tuple(str(p).strip().lower() for p in places if str(p).strip()) if isinstance(places, list) else ()
    return feeds, places


def local_item(outlet: str, feed_url: str, entry: dict, places: tuple[str, ...]) -> FeedItem | None:
    text = f"{entry.get('title', '')} {entry.get('summary', '')}".lower()
    places = [p for p in places if re.search(rf"(?<![a-z]){re.escape(p)}(?![a-z])", text)]
    if not places:
        return None
    timely = any(t in text for t in TIMELY)
    at = entry.get("time")
    return FeedItem(
        source="local_news", id=stable_id(entry.get("link") or entry.get("id") or entry["title"]),
        kind="news", title=entry["title"], url=entry.get("link") or "", text=entry.get("summary", "")[:800],
        time=at.isoformat() if at else "", entities=places, provenance=f"{outlet} RSS ({feed_url})",
        signals={"bonus": 1.5 if timely else 0.5,
                 "bonus_why": f"local ({', '.join(places[:2])})" + (", time-relevant" if timely else "")})
