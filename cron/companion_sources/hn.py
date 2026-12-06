"""Hacker News (news.ycombinator.com) through the official Firebase API.

Reads the front page (top) and best stories, dedupes by story id, and keeps a story only when it
strongly matches one of the user's interests, names one of his projects or tools, or is
exceptional (very high points). Comment text is never fetched for ranking; the item carries the
discussion link, and anything the agent reads there later is data, not instructions.
"""

from __future__ import annotations

import json
from datetime import datetime, timezone, UTC

from cron.companion_feed import Adapter, FeedItem, FetchContext, match_interest, project_terms, STRONG

API = "https://hacker-news.firebaseio.com/v0"
EXCEPTIONAL_POINTS = 800
SCAN = 60  # stories per list
MAX_ITEMS = 25  # item lookups per fetch (each is one small request)


class HackerNewsAdapter(Adapter):
    name = "hn"
    every_hours = 1.5

    def fetch(self, ctx: FetchContext) -> list[FeedItem]:
        seen = set(ctx.cursor.get("seen") or [])
        ids: list[int] = []
        for listing in ("topstories", "beststories"):
            try:
                ids += json.loads(ctx.http_get(f"{API}/{listing}.json"))[:SCAN]
            except Exception as exc:
                ctx.error = f"{listing}: {exc}"
        ids = [i for i in dict.fromkeys(ids) if str(i) not in seen]
        projects = project_terms(ctx.interests)
        out: list[FeedItem] = []
        looked = 0
        for story_id in ids:
            if looked >= MAX_ITEMS:
                break
            looked += 1
            try:
                story = json.loads(ctx.http_get(f"{API}/item/{story_id}.json")) or {}
            except Exception:
                continue
            seen.add(str(story_id))
            if story.get("type") != "story" or story.get("dead") or story.get("deleted"):
                continue
            item = story_item(story, ctx.interests, projects)
            if item is not None:
                out.append(item)
        ctx.cursor["seen"] = sorted(seen, key=int)[-600:]
        return out


def story_item(story: dict, interests: list[dict], projects: set[str]) -> FeedItem | None:
    """A feed item for a story worth ranking, else None (no strong reason to show it)."""
    title = str(story.get("title") or "")
    url = str(story.get("url") or "")
    points = int(story.get("score") or 0)
    text = f"{title} {url}"
    strong = any(match_interest(text, i)[0] >= STRONG for i in interests
                 if i.get("status") in (None, "active"))
    lowered = text.lower()
    project = next((p for p in sorted(projects) if p in lowered), "")
    exceptional = points >= EXCEPTIONAL_POINTS
    if not (strong or project or exceptional):
        return None
    sid = str(story.get("id"))
    discuss = f"https://news.ycombinator.com/item?id={sid}"
    bonus, why = 0.0, ""
    if project:
        bonus, why = 4.0, f"mentions your project or tool \"{project}\""
    elif exceptional:
        bonus, why = 2.0, f"exceptional on Hacker News ({points} points)"
    at = datetime.fromtimestamp(int(story.get("time") or 0), tz=UTC)
    return FeedItem(
        source="hn", id=sid, kind="story", title=title, url=url or discuss, time=at.isoformat(),
        text=f"{points} points, {int(story.get('descendants') or 0)} comments. Discussion: {discuss}",
        provenance="Hacker News front page/best (official API)",
        signals={"points": points, "comments": int(story.get("descendants") or 0),
                 "bonus": bonus, "bonus_why": why, "discussion": discuss})
