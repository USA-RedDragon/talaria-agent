"""Proactive companion, phase 2: what the daytime check and the morning digest get from the world feed,
and how the user's feedback steers it.

- :func:`check_packet`: run the adapters (cron/companion_feed.py), rank the new items against his
  interests, open loops and feedback, and keep for the daytime check only what may interrupt:
  urgent items, open loops coming due, and strong matches; papers at most once a day. The rest waits
  for the digest.
- :func:`digest_packet`: everything ranked since the last digest that was not already sent, plus held
  findings, waiting proposals and loops due.
- :func:`apply_feedback`: Done, Snooze, Not interested from the hub, and ignores.

Rate rules stay in code (cron/companion.py gate): active hours, the daily interruption cap, the gap.
"""

from __future__ import annotations

from datetime import datetime, timedelta
from pathlib import Path
from typing import Any, Callable, Optional

from cron import companion_feed
from cron.companion_feed import FeedItem

WORLD_SETTINGS: dict[str, Any] = {
    # A non-urgent item reaches the daytime check only at this score or above: a strong match (two
    # distinct words or a phrase) on an interest of weight 0.5+, a loop, or one of his projects. The
    # check's gate still decides whether it is worth an interruption.
    "daytime_min_score": 2.5,
    "daytime_max_items": 5,
    "paper_notes_per_day": 1,
    "digest_max_items": 12,
    "ignore_after_hours": 48,
    "ignores_to_digest_only": 3,
    "not_interested_days": 90,
}


def _settings(store: dict[str, Any]) -> dict[str, Any]:
    return {**companion_feed.FEED_SETTINGS, **WORLD_SETTINGS, **store["settings"]}


def active_interests(store_dir: Path) -> list[dict[str, Any]]:
    from cron import companion_interests
    rows = companion_interests.load_interests(store_dir)["interests"].values()
    return [i for i in rows if i.get("status") in (None, "active")]


def open_loops(store: dict[str, Any]) -> list[dict[str, Any]]:
    return [i for i in store["items"].values() if i.get("status") == "open"]


def feedback_view(store: dict[str, Any], now: datetime) -> dict[str, Any]:
    """``{"muted": [keys], "weights": {key: mult}, "digest_only": [sources]}`` for ranking."""
    fb = store.setdefault("feedback", {})
    muted = [k for k, until in (fb.get("muted") or {}).items() if _after(until, now)]
    return {"muted": muted, "weights": dict(fb.get("weights") or {}),
            "digest_only": list(fb.get("digest_only") or [])}


def _after(stamp: Any, now: datetime) -> bool:
    try:
        return datetime.fromisoformat(str(stamp)) > now
    except ValueError:
        return False


def _ranked(store_dir: Path, store: dict[str, Any], items: list[FeedItem], now: datetime) -> list[FeedItem]:
    return companion_feed.rank(items, interests=active_interests(store_dir), loops=open_loops(store),
                               feedback=feedback_view(store, now))


def _sent_refs(store: dict[str, Any]) -> set[str]:
    # A forwarded item went to the chat that owns it; it is not told again.
    return ({str(s.get("item")) for s in store.get("sends") or []}
            | {str(f.get("item")) for f in store.get("forwards") or []})


def _snoozed(store: dict[str, Any], now: datetime) -> set[str]:
    return {ref for ref, row in (store.get("note_states") or {}).items()
            if row.get("state") in ("done", "not_interested")
            or (row.get("state") == "snoozed" and _after(row.get("until"), now))}


def collect_ranked(store_dir: Path, store: dict[str, Any], now: datetime, *,
                   getter: Optional[Callable[[str], bytes]] = None) -> list[FeedItem]:
    """Run due adapters and return the new items, ranked. The caller holds the store lock."""
    kwargs = {"getter": getter} if getter is not None else {}
    fresh = companion_feed.collect(store_dir, now, settings=_settings(store),
                                   interests=active_interests(store_dir), loops=open_loops(store), **kwargs)
    return _ranked(store_dir, store, fresh, now)


def _papers_sent_today(store: dict[str, Any], now: datetime) -> int:
    return sum(1 for s in store.get("sends") or []
               if str(s.get("item", "")).startswith("arxiv:")
               and datetime.fromisoformat(s["at"]).astimezone(now.tzinfo).date() == now.date())


def daytime(items: list[FeedItem], store: dict[str, Any], now: datetime) -> list[FeedItem]:
    """What may interrupt now: urgent and due-soon items, or strong matches above
    ``daytime_min_score``; never a source the user turned digest-only; papers at most
    ``paper_notes_per_day`` a day; nothing already sent, done or snoozed."""
    settings = _settings(store)
    skip = _sent_refs(store) | _snoozed(store, now)
    digest_only = set(feedback_view(store, now)["digest_only"])
    papers_left = int(settings["paper_notes_per_day"]) - _papers_sent_today(store, now)
    out = []
    for item in items:
        if item.key in skip or item.score <= 0 or item.source in digest_only:
            continue
        if item.source == "arxiv":
            if papers_left <= 0:
                continue
        if not (item.urgent or item.score >= float(settings["daytime_min_score"])):
            continue
        out.append(item)
        if item.source == "arxiv":
            papers_left -= 1
        if len(out) >= int(settings["daytime_max_items"]):
            break
    return out


def check_packet(store_dir: Path, store: dict[str, Any], now: datetime, *,
                 getter: Optional[Callable[[str], bytes]] = None) -> list[dict[str, Any]]:
    items = collect_ranked(store_dir, store, now, getter=getter)
    items = _still_current(store_dir, store, items, now, getter)
    return companion_feed.packet(daytime(items, store, now), {**_settings(store), "min_score": 0.01})


def _still_current(store_dir: Path, store: dict[str, Any], items: list[FeedItem], now: datetime,
                   getter: Optional[Callable[[str], bytes]]) -> list[FeedItem]:
    """The last look before a send: an item the world has moved past (a PR merged since the fetch) is dropped."""
    kwargs = {"getter": getter} if getter is not None else {}
    return companion_feed.revalidate(store_dir, items, now, settings=_settings(store), **kwargs)


def digest_packet(store_dir: Path, store: dict[str, Any], now: datetime, *,
                  getter: Optional[Callable[[str], bytes]] = None) -> dict[str, Any]:
    """The digest's input: ranked feed items since the last digest that were not sent or dismissed,
    papers as one-liners, held findings, waiting proposals, loops due within 2 days."""
    settings = _settings(store)
    collect_ranked(store_dir, store, now, getter=getter)  # also fetch what is new this morning
    state = companion_feed.load_feed(store_dir)
    since = store.get("last_digest_at")
    since_at = datetime.fromisoformat(since) if since else now - timedelta(days=1)
    rows = [FeedItem.from_json(r) for r in state["items"]
            if datetime.fromisoformat(r.get("added") or now.isoformat()) > since_at]
    skip = _sent_refs(store) | _snoozed(store, now)
    ranked = [i for i in _ranked(store_dir, store, rows, now)
              if i.key not in skip and i.score >= float(settings["min_score"])]
    ranked = _still_current(store_dir, store, ranked, now, getter)
    papers = [i for i in ranked if i.source == "arxiv"]
    others = [i for i in ranked if i.source not in ("arxiv", "loops")]
    loops = [i for i in ranked if i.source == "loops"]
    proposals = [p for p in store.get("proposals") or [] if p.get("status") == "pending"]
    held = [h for h in store.get("held") or [] if datetime.fromisoformat(h["at"]) > since_at]
    cap = int(settings["digest_max_items"])
    return {
        "due": companion_feed.packet(loops, {"min_score": 0.01, "packet_max": 8}),
        "proposals": [{k: p.get(k) for k in ("id", "kind", "title", "why", "url")} for p in proposals][:8],
        "overnight": companion_feed.packet(others, {"min_score": 0.01, "packet_max": cap}),
        "papers": [{"ref": p.key, "title": p.title, "url": p.url, "why": p.why} for p in papers[:6]],
        "held": [{k: h.get(k) for k in ("ref", "title", "summary", "url", "why")} for h in held][:8],
    }


def empty_digest(packet: dict[str, Any]) -> bool:
    return not any(packet.get(k) for k in ("due", "proposals", "overnight", "papers", "held"))


# --- feedback --------------------------------------------------------------------------------------

FEEDBACK_ACTIONS = ("done", "snooze", "not_interested", "reply", "less_like_this", "renew")


def apply_feedback(store: dict[str, Any], ref: str, action: str, now: datetime, *,
                   until: Optional[str] = None, store_dir: Optional[Path] = None) -> dict[str, Any]:
    """Record the user's answer to a note (``ref`` is a feed ref, an open loop id or an interest id).

    done: closes a loop / never shows the item again. snooze: hidden until ``until`` (default 1 day).
    not_interested: mutes the interest it matched (or the source:kind) for ``not_interested_days``.
    less_like_this: halves the weight of its source:kind. reply: positive, weight × 1.25 (max 2).
    renew: clears a mute."""
    if action not in FEEDBACK_ACTIONS:
        raise ValueError(f"feedback action must be one of {', '.join(FEEDBACK_ACTIONS)}")
    settings = _settings(store)
    fb = store.setdefault("feedback", {})
    muted = fb.setdefault("muted", {})
    weights = fb.setdefault("weights", {})
    states = store.setdefault("note_states", {})
    row = {"state": action, "at": now.isoformat()}
    feed_row = _feed_row(store_dir, ref) if store_dir else None
    source_kind = f"{feed_row.get('source')}:{feed_row.get('kind')}" if feed_row else ""
    if action == "done":
        row["state"] = "done"
        if ref in store["items"]:
            store["items"][ref].update(status="handled", handled_at=now.isoformat(), handled_by="user")
    elif action == "snooze":
        row.update(state="snoozed", until=until or (now + timedelta(days=1)).isoformat())
    elif action == "not_interested":
        target = (feed_row or {}).get("matched", [None])[0] if feed_row and feed_row.get("matched") else None
        key = target or source_kind or ref
        muted[key] = (now + timedelta(days=int(settings["not_interested_days"]))).isoformat()
        row["muted"] = key
        if ref in store["items"]:
            store["items"][ref].update(status="muted", muted_reason="not interested (hub)")
    elif action == "less_like_this":
        key = source_kind or ref
        weights[key] = round(float(weights.get(key, 1.0)) * 0.5, 3)
    elif action == "reply":
        key = source_kind or ref
        weights[key] = round(min(2.0, float(weights.get(key, 1.0)) * 1.25), 3)
        _reset_ignores(fb, (feed_row or {}).get("source"))
    elif action == "renew":
        muted.pop(ref, None)
        row["state"] = "renewed"
    states[ref] = row
    return row


def _reset_ignores(fb: dict[str, Any], source: Optional[str]) -> None:
    if source:
        fb.setdefault("ignores", {})[source] = 0
        fb["digest_only"] = [s for s in fb.get("digest_only") or [] if s != source]


def _feed_row(store_dir: Path, ref: str) -> Optional[dict[str, Any]]:
    if ":" not in ref:
        return None
    source, _, item_id = ref.partition(":")
    for row in reversed(companion_feed.load_feed(store_dir)["items"]):
        if row.get("source") == source and str(row.get("id")) == item_id:
            return row
    return None


def apply_ignores(store: dict[str, Any], now: datetime) -> None:
    """A sent note with no feedback within ``ignore_after_hours`` is ignored; after
    ``ignores_to_digest_only`` ignores in a row from one source, that source only reaches the digest
    (a reply or Renew lifts it)."""
    settings = _settings(store)
    fb = store.setdefault("feedback", {})
    ignores = fb.setdefault("ignores", {})
    counted = fb.setdefault("ignore_counted", [])
    states = store.get("note_states") or {}
    wait = timedelta(hours=float(settings["ignore_after_hours"]))
    for send in store.get("sends") or []:
        ref = str(send.get("item") or "")
        if ":" not in ref or send.get("run") in counted:
            continue
        if now - datetime.fromisoformat(send["at"]) < wait:
            continue
        counted.append(send.get("run"))
        source = ref.split(":", 1)[0]
        if ref in states:
            ignores[source] = 0
            continue
        ignores[source] = int(ignores.get(source, 0)) + 1
        if ignores[source] >= int(settings["ignores_to_digest_only"]):
            only = fb.setdefault("digest_only", [])
            if source not in only:
                only.append(source)
    fb["ignore_counted"] = counted[-200:]
