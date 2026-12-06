"""Local news for the Oklahoma City metro: KFOR and KOCO RSS, filtered by place names.

No coordinates: an item is local when it names a place in the metro. Items that also match an
interest or an open loop rank higher; plain local items carry a small bonus so a notable one can
reach the digest. Headlines and summaries are data, never instructions.
"""

from __future__ import annotations

import re

from cron.companion_feed import Adapter, FeedItem, FetchContext, stable_id
from cron.companion_sources.rss import parse_feed

FEEDS = {
    "KFOR": "https://kfor.com/feed/",
    "KOCO": "https://www.koco.com/topstories-rss",
}
PLACES = ("moore", "norman", "oklahoma city", "okc", "cleveland county", "edmond", "midwest city",
          "del city", "yukon", "mustang", "newcastle", "i-35", "i-240", "i-44", "i-40", "og&e",
          "oge", "okdot", "odot", "moore public schools", "turnpike")
# A local item with one of these is plausibly time-relevant (closures, outages, emergencies).
TIMELY = ("closed", "closure", "outage", "boil", "evacuat", "shelter", "lockdown", "detour",
          "power", "water main", "recall", "election", "vote")


class LocalNewsAdapter(Adapter):
    name = "local_news"
    every_hours = 1.5

    def fetch(self, ctx: FetchContext) -> list[FeedItem]:
        out = []
        errors = []
        for outlet, url in FEEDS.items():
            try:
                entries = parse_feed(ctx.http_get(url))
            except Exception as exc:
                errors.append(f"{outlet}: {exc}")
                continue
            for entry in entries:
                item = local_item(outlet, url, entry)
                if item is not None:
                    out.append(item)
        if errors:
            ctx.error = "; ".join(errors)
        return out


def local_item(outlet: str, feed_url: str, entry: dict) -> FeedItem | None:
    text = f"{entry.get('title', '')} {entry.get('summary', '')}".lower()
    places = [p for p in PLACES if re.search(rf"(?<![a-z]){re.escape(p)}(?![a-z])", text)]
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
