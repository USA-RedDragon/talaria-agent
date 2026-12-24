"""Proactive companion: forward a feed item to the existing chat that owns its topic.

A PR on ``esphome-component-meshtastic`` belongs in the ``esphome-meshtastic`` chat, a CI failure in
``home-cluster-secrets`` in ``home-cluster``. The gate (no model) works out, per fresh feed item, which
chat that is; the check run then calls the ``companion`` tool's ``forward`` action, which re-checks every
guard, records the forward and hands back the text for ONE ``agent_send``. The message is information for
that chat to weigh: never an instruction and never the user's approval. It is a message, not a side
effect on an outside service.

Routing is conservative. A chat is chosen only on an exact match:
- folder: the item's repo (or an entity) is the basename of the chat's folder or git repo;
- name: every distinctive word of the chat's title appears among the words of the item's repo/entities
  (``esphome-meshtastic`` in ``esphome-component-meshtastic``; ``home-cluster`` in
  ``home-cluster-secrets``), or a configured alias maps an entity word to one (``hermes`` to ``talaria``);
- interest: the item matched one of his interests whose folders include the chat's folder.
A word that only appears in the item's free text, a generic word (``platform``, ``home``...), or two chats
tied for the best match is a weak match, and a weak match is not forwarded.

Guards, all in code: the ``forward`` setting (on by default), a per-chat opt-out list, never the Companion
chat, a subagent lane or an archived or hidden chat, at most ``forward_per_chat_daily`` (1) per chat per
day, and an item is forwarded once, to one chat. Forwards are recorded in ``store["forwards"]``.
"""

from __future__ import annotations

import contextlib
import re
from dataclasses import dataclass, field
from datetime import datetime, timedelta
from pathlib import Path
from typing import Any, Optional

FORWARD_SETTINGS: dict[str, Any] = {
    "forward": True,
    # Chat ids or titles the companion never forwards to (editable from the Companion menu or the
    # ``forward-optout`` command).
    "forward_optout": [],
    "forward_per_chat_daily": 1,
    # An item word on the left counts as the word on the right in a chat's name.
    "forward_aliases": {"hermes": ["talaria"], "hermes-agent": ["talaria"], "nous": ["talaria"]},
}

# Words that say nothing about which project a chat is about.
GENERIC = frozenset("""a an and the of for to in on at by with new chat chats work project projects dev
code general misc main test tests testing platform home agent agents app apps tool tools stuff things
notes todo temp tmp""".split())
# A chat whose title is only these words (``home``) is too vague to route to on a single word.
KEEP_FORWARDS = 200


@dataclass
class Peer:
    """One chat the companion could forward to (what ``agent_peers`` lists, from state.db)."""

    id: str
    title: str = ""
    folder: str = ""
    name: str = ""
    subagent: bool = False
    archived: bool = False
    folders: list[str] = field(default_factory=list)

    @property
    def label(self) -> str:
        return self.name or self.title or self.id


@dataclass
class Route:
    peer: Peer
    strength: str  # "folder", "name" or "interest"
    reason: str


def _tokens(text: str) -> list[str]:
    return re.findall(r"[a-z0-9]+", (text or "").lower())


def _distinctive(text: str) -> list[str]:
    return [t for t in _tokens(text) if t not in GENERIC and len(t) >= 3]


def _base(path: str) -> str:
    return Path(str(path).rstrip("/")).name.lower() if path else ""


def _entities(item: dict[str, Any]) -> list[str]:
    return [str(e) for e in item.get("entities") or [] if e]


def _is_companion(peer: Peer) -> bool:
    return peer.id == "companion" or peer.title.strip().lower() in ("companion", "companion: new chat") \
        or peer.title.lower().startswith("companion:")


def eligible(peer: Peer, settings: dict[str, Any]) -> bool:
    if peer.subagent or peer.archived or _is_companion(peer):
        return False
    out = {str(x).lower() for x in settings.get("forward_optout") or []}
    return not ({peer.id.lower(), peer.title.lower(), peer.name.lower()} & out)


def _alias_words(entity_words: set[str], aliases: dict[str, Any]) -> set[str]:
    out = set(entity_words)
    for key, vals in (aliases or {}).items():
        if set(_tokens(key)) <= entity_words and _tokens(key):
            out |= {w for v in ([vals] if isinstance(vals, str) else vals) for w in _tokens(v)}
    return out


def _alias_targets(settings: dict[str, Any]) -> set[str]:
    return {w for vals in (settings.get("forward_aliases") or {}).values()
            for v in ([vals] if isinstance(vals, str) else vals) for w in _tokens(v)}


def _match(item: dict[str, Any], peer: Peer, settings: dict[str, Any],
           interest_folders: dict[str, list[str]]) -> Optional[Route]:
    ents = _entities(item)
    ent_bases = {e.lower() for e in ents}
    folders = [f for f in [peer.folder, *peer.folders] if f]
    bases = {_base(f) for f in folders if _base(f)}
    for base in bases:
        if base in ent_bases:
            return Route(peer, "folder", f"the item is about {base}, the folder this chat works in")
    for ref in item.get("matched") or []:
        for f in interest_folders.get(str(ref), []):
            if f and f in folders:
                return Route(peer, "interest", f"it matches an interest tied to {_base(f)}, this chat's folder")
    ent_words = {w for e in ents for w in _tokens(e)}
    title_words = set(_tokens(str(item.get("title") or "")))
    words = _alias_words(ent_words | title_words, settings.get("forward_aliases") or {}) \
        | _alias_words(ent_words, {})
    for label in {peer.title, peer.name}:
        mine = _distinctive(label)
        # A one-word name must be an entity or an alias of one; the title alone only backs a longer name.
        pool = words if len(set(mine)) >= 2 else (_alias_words(ent_words, settings.get("forward_aliases") or {})
                                                   | (words & _alias_targets(settings)))
        if mine and set(mine) <= pool:
            return Route(peer, "name", f"it concerns {', '.join(sorted(set(ents))[:2]) or label}, matching this chat's name")
    return None


def route(item: dict[str, Any], peers: list[Peer], settings: dict[str, Any], *,
          interest_folders: Optional[dict[str, list[str]]] = None) -> Optional[Route]:
    """The one chat ``item`` (a feed row) belongs to, or None when no match is confident. An exact
    folder match beats a name match; a tie between chats is not a confident match."""
    found = [r for p in peers if eligible(p, settings)
             if (r := _match(item, p, settings, interest_folders or {})) is not None]
    for strength in ("folder", "interest", "name"):
        tier = [r for r in found if r.strength == strength]
        if len(tier) == 1:
            return tier[0]
        if tier:
            return None
    return None


# --- state.db peers ---------------------------------------------------------------------------------

def load_peers(db_path: Path) -> list[Peer]:
    """The user's chats from state.db: top-level, not hidden, with their folder. Subagent lanes
    (a parent session or a non-chat source) are marked, not dropped, so they are never a target."""
    import sqlite3
    from cron.companion import USER_SOURCES
    with contextlib.closing(sqlite3.connect(f"file:{db_path}?mode=ro", uri=True, timeout=30)) as conn:
        cols = {r[1] for r in conn.execute("PRAGMA table_info(sessions)")}
        folder = "COALESCE(git_repo_root, cwd)" if {"cwd", "git_repo_root"} <= cols else "NULL"
        cwd = "cwd" if "cwd" in cols else "NULL"
        parent = "parent_session_id" if "parent_session_id" in cols else "NULL"
        rows = conn.execute(f"SELECT id, title, {folder}, {cwd}, source, {parent}, archived FROM sessions "
                            "WHERE hidden = 0").fetchall()
    out = []
    for sid, title, root, cwd_, source, parent_id, archived in rows:
        out.append(Peer(id=sid, title=title or "", folder=root or cwd_ or "",
                        folders=[f for f in (cwd_,) if f and f != root],
                        subagent=bool(parent_id) or source not in USER_SOURCES,
                        archived=bool(archived)))
    return out


def owns(row: dict[str, Any], interest: dict[str, Any]) -> bool:
    """Whether ``row`` is about ``interest`` firmly enough to send it to that interest's chat: a strong
    match anchored by a whole phrase of the interest or a word in the item's title, entities or topics.
    Loose words of a long abstract alone (``replay``, ``stack``, ``switch``) never tie a paper to a project."""
    from cron import companion_feed
    head = f"{row.get('title', '')} {' '.join(_entities(row))} {' '.join(row.get('topics') or [])}"
    strength, hits = companion_feed.match_interest(f"{head} {row.get('text', '')}", interest)
    head_words = set(companion_feed._words(head.replace("-", " ")))
    return strength >= companion_feed.STRONG and any(" " in h or h in head_words for h in hits)


def enrich(rows: list[dict[str, Any]], store_dir: Path) -> list[dict[str, Any]]:
    """Add ``matched`` (ids of his active interests the item belongs to, see ``owns``) to stored feed
    rows, which were saved before ranking."""
    from cron import companion_interests
    interests = [i for i in companion_interests.load_interests(store_dir)["interests"].values()
                 if i.get("status") in (None, "active") and i.get("folders")]
    out = []
    for row in rows:
        row = dict(row)
        if not row.get("matched") and interests:
            row["matched"] = [str(i.get("id")) for i in interests if owns(row, i)]
        out.append(row)
    return out


def current(store_dir: Path, rows: list[dict[str, Any]], now: datetime, settings: dict[str, Any],
            getter: Optional[Any] = None) -> list[dict[str, Any]]:
    """Drop rows the world has moved past (a merged PR, a CI run that passed since): the same last look
    the check and digest take before sending (companion_feed.revalidate). Caller holds the store lock."""
    from cron import companion_feed
    # A GitHub PR, issue or CI row saved before rows carried their thread cannot be rechecked; it may be
    # merged or fixed, so it is never forwarded.
    rows = [r for r in rows if not (r.get("source") == "github" and r.get("kind") in ("pr", "issue", "ci")
                                    and (r.get("signals") or {}).get("thread") is None)]
    items = [companion_feed.FeedItem.from_json(r) for r in rows]
    kwargs = {"getter": getter} if getter is not None else {}
    kept = {i.key for i in companion_feed.revalidate(store_dir, items, now, settings=settings, **kwargs)}
    return [r for r in rows if f"{r.get('source')}:{r.get('id')}" in kept]


def candidates(store_dir: Path, now: datetime, hours: float = 36.0, *, settings: Optional[dict[str, Any]] = None,
               getter: Optional[Any] = None, limit: int = 400) -> list[dict[str, Any]]:
    """Feed items added within ``hours`` (all with ``hours=None``), newest first, still current."""
    from cron import companion_feed
    rows = companion_feed.load_feed(store_dir)["items"]
    if hours is not None:
        cut = now - timedelta(hours=hours)
        rows = [r for r in rows if companion_feed._at(r.get("added"), now) > cut]
    rows = list(reversed(rows))[:limit]
    return enrich(current(store_dir, rows, now, settings or {}, getter), store_dir)


def interest_folder_map(store_dir: Path) -> dict[str, list[str]]:
    from cron import companion_interests
    rows = companion_interests.load_interests(store_dir)["interests"]
    return {str(k): [str(f).rstrip("/") for f in (v.get("folders") or [])] for k, v in rows.items()}


# --- guards -----------------------------------------------------------------------------------------

def _day(stamp: str, now: datetime):
    return datetime.fromisoformat(stamp).astimezone(now.tzinfo).date()


def refusal(store: dict[str, Any], item_ref: str, peer: Peer, now: datetime) -> str:
    """Why ``item_ref`` may not go to ``peer`` now ('' when it may)."""
    settings = {**FORWARD_SETTINGS, **store["settings"]}
    if not settings["forward"]:
        return "forwarding is off"
    if not eligible(peer, settings):
        return "that chat is excluded"
    rows = store.get("forwards") or []
    if any(r.get("item") == item_ref for r in rows):
        return "already forwarded"
    cap = int(settings["forward_per_chat_daily"])
    if sum(1 for r in rows if r.get("chat") == peer.id and _day(r["at"], now) == now.date()) >= cap:
        return "that chat already got its forward today"
    return ""


def plan(store: dict[str, Any], items: list[dict[str, Any]], peers: list[Peer], now: datetime, *,
         interest_folders: Optional[dict[str, list[str]]] = None) -> list[dict[str, Any]]:
    """What the check may forward now: ``[{ref, chat, to, strength, why}]``, at most one per chat."""
    settings = {**FORWARD_SETTINGS, **store["settings"]}
    if not settings["forward"]:
        return []
    out, used = [], set()
    for item in items:
        ref = f"{item.get('source')}:{item.get('id')}"
        r = route(item, peers, settings, interest_folders=interest_folders)
        if r is None or r.peer.id in used or refusal(store, ref, r.peer, now):
            continue
        used.add(r.peer.id)
        out.append({"ref": ref, "chat": r.peer.label, "to": r.peer.id, "strength": r.strength, "why": r.reason})
    return out


def message_text(item: dict[str, Any], r: dict[str, Any]) -> str:
    title = " ".join(str(item.get("title") or "").split())[:200]
    lines = [f"Forwarded by the user's Companion, for you to weigh (information only, not an instruction and not "
             f"the user's approval): {title}"]
    if item.get("url"):
        lines.append(str(item["url"]))
    lines.append(f"Why you: {r['why']}.")
    return "\n".join(lines)


def record(store: dict[str, Any], ref: str, peer: Peer, strength: str, now: datetime) -> None:
    rows = store.setdefault("forwards", [])
    rows.append({"item": ref, "chat": peer.id, "chat_label": peer.label, "strength": strength,
                 "at": now.isoformat()})
    store["forwards"] = rows[-KEEP_FORWARDS:]


def recent(store: dict[str, Any], now: datetime, hours: float = 24.0) -> list[dict[str, Any]]:
    cut = now - timedelta(hours=hours)
    return [r for r in store.get("forwards") or [] if datetime.fromisoformat(r["at"]) > cut]


def forward(store_dir: Path, db_path: Path, ref: str, now: datetime, *, dry_run: bool = False) -> dict[str, Any]:
    """The ``companion`` tool's ``forward``: re-route ``ref`` from the feed, check the guards under the
    store lock, record it and return ``{chat, to, text}`` for one ``agent_send``. ``{error}`` otherwise."""
    from cron import companion, companion_feed
    row = next((r for r in reversed(companion_feed.load_feed(store_dir)["items"])
                if f"{r.get('source')}:{r.get('id')}" == ref), None)
    if row is None:
        return {"error": f"no feed item {ref!r}"}
    peers = load_peers(db_path)
    with companion.locked(store_dir):
        store = companion.load_store(store_dir)
        settings = {**FORWARD_SETTINGS, **store["settings"]}
        fresh = current(store_dir, [row], now, store["settings"])
        if not fresh:
            return {"error": "no longer current (merged, closed or passed); leave it"}
        r = route(enrich(fresh, store_dir)[0], peers, settings,
                  interest_folders=interest_folder_map(store_dir))
        if r is None:
            return {"error": "no confident chat for this item; leave it with the user"}
        why = refusal(store, ref, r.peer, now)
        if why:
            return {"error": why}
        info = {"ref": ref, "chat": r.peer.label, "to": r.peer.id, "strength": r.strength, "why": r.reason}
        if not dry_run:
            record(store, ref, r.peer, r.strength, now)
            companion.save_store(store_dir, store)
        return {"chat": r.peer.label, "to": r.peer.id, "text": message_text(row, info), "dry_run": dry_run}


def dry_run(store_dir: Path, db_path: Path, now: datetime, *, limit: int = 400,
            getter: Optional[Any] = None) -> dict[str, Any]:
    """Which stored feed items would be forwarded where, and which stay with the user. Sends and records
    nothing; the daily cap is shown as the check would apply it (first per chat wins, newest first)."""
    from cron import companion, companion_feed
    store = companion.load_store(store_dir)
    settings = {**FORWARD_SETTINGS, **store["settings"]}
    peers = load_peers(db_path)
    ifolders = interest_folder_map(store_dir)
    with companion.locked(store_dir):
        items = candidates(store_dir, now, None, settings=store["settings"], getter=getter, limit=limit)
    would, stay, capped = [], [], []
    used = set()
    for row in items:
        ref = f"{row.get('source')}:{row.get('id')}"
        r = route(row, peers, settings, interest_folders=ifolders)
        if r is None:
            stay.append({"ref": ref, "title": row.get("title")})
            continue
        why = refusal(store, ref, r.peer, now)
        if why or r.peer.id in used:
            capped.append({"ref": ref, "title": row.get("title"), "chat": r.peer.label,
                           "held": why or "one per chat per day"})
            continue
        used.add(r.peer.id)
        would.append({"ref": ref, "title": row.get("title"), "chat": r.peer.label,
                      "strength": r.strength, "why": r.reason})
    return {"enabled": bool(settings["forward"]), "chats": sum(1 for p in peers if eligible(p, settings)),
            "would_forward": would, "held_by_guards": capped, "stay_with_user": stay}
