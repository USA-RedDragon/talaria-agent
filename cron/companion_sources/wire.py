"""General news (optional, OFF by default; ``settings.sources.wire = true`` turns it on).

Feeds that answered 200 on 2026-12-06: BBC World, NPR News, The Guardian World. AP's own RSS
returns 403 and Reuters has no public RSS. A story is kept only when two or more outlets carry it
(a cheap significance signal) or it matches an interest; it then ranks like any other item.
There is no digest section of its own.
"""

from __future__ import annotations

import re

from cron.companion_feed import Adapter, FeedItem, FetchContext, stable_id
from cron.companion_sources.rss import parse_feed

FEEDS = {
    "BBC": "https://feeds.bbci.co.uk/news/world/rss.xml",
    "NPR": "https://feeds.npr.org/1001/rss.xml",
    "Guardian": "https://www.theguardian.com/world/rss",
}
_STOP = set("the a an of to in on for and with as at by from after over is are be says said new".split())


def _sig(title: str) -> set[str]:
    return {w for w in re.findall(r"[a-z0-9]+", title.lower()) if w not in _STOP and len(w) > 2}


class WireNewsAdapter(Adapter):
    name = "wire"
    default_on = False
    every_hours = 2.0

    def fetch(self, ctx: FetchContext) -> list[FeedItem]:
        stories: list[dict] = []
        for outlet, url in FEEDS.items():
            try:
                for entry in parse_feed(ctx.http_get(url))[:40]:
                    stories.append({**entry, "outlet": outlet, "sig": _sig(entry["title"])})
            except Exception as exc:
                ctx.error = f"{outlet}: {exc}"
        return cluster(stories)


def cluster(stories: list[dict]) -> list[FeedItem]:
    """Group stories about the same event across outlets (title word overlap); one item each,
    with ``signals.outlets`` = how many outlets carry it."""
    groups: list[list[dict]] = []
    for story in stories:
        for group in groups:
            ref = group[0]["sig"]
            if story["sig"] and len(story["sig"] & ref) / max(1, min(len(story["sig"]), len(ref))) >= 0.5:
                group.append(story)
                break
        else:
            groups.append([story])
    out = []
    for group in groups:
        outlets = sorted({s["outlet"] for s in group})
        lead = group[0]
        at = lead.get("time")
        out.append(FeedItem(
            source="wire", id=stable_id(lead.get("link") or lead["title"]), kind="news",
            title=lead["title"], url=lead.get("link") or "", text=lead.get("summary", "")[:500],
            time=at.isoformat() if at else "", provenance="general news RSS: " + ", ".join(outlets),
            signals={"outlets": len(outlets),
                     "bonus": 1.0 if len(outlets) >= 2 else 0.0,
                     "bonus_why": f"carried by {len(outlets)} outlets" if len(outlets) >= 2 else ""}))
    return out
