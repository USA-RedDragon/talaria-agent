"""His open loops (cron/companion.py store) as feed items, when one comes due.

A loop with a due date within ``due_soon_days`` becomes one item per due date (so a moved date
shows again); due today or tomorrow is marked urgent. Loops without a due date stay in the check's
review rows (phase 1) and are not repeated here.
"""

from __future__ import annotations

from datetime import date

from cron.companion_feed import Adapter, FeedItem, FetchContext


class OpenLoopsAdapter(Adapter):
    name = "loops"

    def fetch(self, ctx: FetchContext) -> list[FeedItem]:
        soon = int(ctx.settings.get("due_soon_days") or 2)
        today = ctx.now.date()
        out = []
        for loop in ctx.loops:
            if loop.get("status") != "open" or not loop.get("due"):
                continue
            try:
                due = date.fromisoformat(str(loop["due"]))
            except ValueError:
                continue
            days = (due - today).days
            if days > soon or days < -1:
                continue
            when = "today" if days == 0 else "tomorrow" if days == 1 else "overdue" if days < 0 else f"in {days} days"
            out.append(FeedItem(
                source="loops", id=f"{loop['id']}@{due.isoformat()}", kind="loop",
                title=f"Due {when}: {loop.get('description')}", time=ctx.now.isoformat(),
                text=f"From chat \"{loop.get('title')}\".", urgent=days <= 1,
                provenance=f"open loop {loop['id']} from chat \"{loop.get('title')}\"",
                signals={"due_days": days, "bonus": 5.0 if days <= 1 else 3.0,
                         "bonus_why": f"your open loop, due {when}", "loop": loop["id"]}))
        return out
