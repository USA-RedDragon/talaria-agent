"""Homelab alerts that keep firing (Alertmanager API), OFF by default.

Alertmanager already pages the user in Telegram, so only alerts firing longer than
``homelab_min_hours`` (12) become items, for the digest. Needs ``settings.homelab_alertmanager_url``
(the v2 API base) reachable from the Hermes pod; turn on with ``settings.sources.homelab = true``.
"""

from __future__ import annotations

import json
from datetime import datetime

from cron.companion_feed import Adapter, FeedItem, FetchContext

IGNORED = {"Watchdog", "InfoInhibitor"}


class HomelabAdapter(Adapter):
    name = "homelab"
    default_on = False
    every_hours = 6.0

    def fetch(self, ctx: FetchContext) -> list[FeedItem]:
        base = str(ctx.settings.get("homelab_alertmanager_url") or "").rstrip("/")
        if not base:
            ctx.error = "settings.homelab_alertmanager_url is not set"
            return []
        min_hours = float(ctx.settings.get("homelab_min_hours") or 12)
        alerts = json.loads(ctx.http_get(f"{base}/api/v2/alerts?active=true&silenced=false&inhibited=false"))
        out = []
        for alert in alerts:
            labels = alert.get("labels") or {}
            name = labels.get("alertname") or "?"
            if name in IGNORED:
                continue
            try:
                since = datetime.fromisoformat(str(alert.get("startsAt")))
            except ValueError:
                continue
            hours = (ctx.now - since).total_seconds() / 3600
            if hours < min_hours:
                continue
            where = labels.get("namespace") or labels.get("node") or labels.get("instance") or ""
            out.append(FeedItem(
                source="homelab", id=f"{alert.get('fingerprint') or name}@{since.date().isoformat()}",
                kind="alert", title=f"Still firing: {name}" + (f" ({where})" if where else ""),
                time=since.isoformat(), text=(alert.get("annotations") or {}).get("summary", "")[:300],
                provenance="Alertmanager API", signals={"hours": round(hours), "bonus": 2.0,
                                                        "bonus_why": f"firing for {round(hours)} h"}))
        return out
