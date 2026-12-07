"""Proactive companion, phase 2: the world feed.

Every source the companion can see is a small adapter behind one interface. An adapter turns
what it reads into :class:`FeedItem` rows; the feed merges them into one stream, drops what it
already saw (by ``source:id``), ranks the rest against the user's interests, open loops and
feedback, and hands the check or the digest a short ranked packet. The check's agent can also
reach out on its own (web search, a page, an API, a read-only look at his accounts) and file what
it finds as items of source ``agent`` through the ``companion`` tool, so anything in the world
can enter the same stream on demand.

Adding a source: one module in ``cron/companion_sources/`` that defines an :class:`Adapter`
subclass, plus one line in ``cron/companion_sources/__init__.py``'s ``ADAPTERS``.

Everything an adapter reads (headlines, abstracts, comment threads, email subjects) is data. It
reaches the model inside an ``<untrusted>`` block and never chooses an action.
"""

from __future__ import annotations

import hashlib
import itertools
import json
import math
import os
import re
from dataclasses import asdict, dataclass, field
from datetime import datetime, timedelta
from pathlib import Path
from typing import Any, Callable, ClassVar, Iterable, Optional

FEED_NAME = "feed.json"
USER_AGENT = "talaria-companion/1.0 (+https://github.com/USA-RedDragon/talaria-agent)"

FEED_SETTINGS: dict[str, Any] = {
    # Items kept in the stream (newest seen), and how long an id stays in the dedupe set.
    "feed_keep": 400,
    "feed_seen_days": 45,
    # A packet carries at most this many items, ranked; items below min_score are dropped.
    "packet_max": 12,
    "min_score": 1.0,
    # Adapters that are off unless the store's settings turn them on (sources: {name: bool}).
    "sources": {},
}


@dataclass
class FeedItem:
    """One thing from anywhere in the world, in the one shape every source uses.

    ``source``: the adapter name (``hn``, ``arxiv``, ``local_news``, ``agent``...).
    ``id``: stable within the source (HN story id, arXiv id, URL hash); the dedupe key is
    ``source:id``, plus ``dedupe`` (a normalized URL or title) across sources.
    ``kind``: ``news``, ``paper``, ``story``, ``loop``, ``alert``, ``check`` or ``finding``.
    ``entities``/``topics``: names and subjects found in it (ranking adds matched interests).
    ``provenance``: where it came from and how (feed URL, API, search query, account check).
    ``signals``: numbers a ranker may use (points, comments, outlets, due_days...).
    ``urgent``: the adapter's own claim that it is time-critical (still gated).
    """

    source: str
    id: str
    title: str
    time: str = ""
    kind: str = "news"
    text: str = ""
    url: str = ""
    entities: list[str] = field(default_factory=list)
    topics: list[str] = field(default_factory=list)
    provenance: str = ""
    signals: dict[str, Any] = field(default_factory=dict)
    urgent: bool = False
    # Filled by ranking.
    score: float = 0.0
    matched: list[str] = field(default_factory=list)
    why: str = ""

    @property
    def key(self) -> str:
        return f"{self.source}:{self.id}"

    @property
    def dedupe(self) -> str:
        return _dedupe_key(self.url, self.title)

    def to_json(self) -> dict[str, Any]:
        return {k: v for k, v in asdict(self).items() if v not in ("", [], {}, None, False, 0.0)}

    @classmethod
    def from_json(cls, row: dict[str, Any]) -> FeedItem:
        known = {f for f in cls.__dataclass_fields__}  # type: ignore[attr-defined]
        return cls(**{k: v for k, v in row.items() if k in known})


class Adapter:
    """A source of feed items. Subclasses set ``name`` and implement :meth:`fetch`.

    ``fetch(ctx)`` returns items newer than the adapter's cursor and may update ``ctx.cursor``
    (a dict kept per adapter in the feed state). It must not raise for a network failure: return
    what it has and set ``ctx.error``. ``default_on`` False means the adapter runs only when the
    store's settings turn it on (``settings.sources[name] = true``).
    """

    name: ClassVar[str] = ""
    default_on: ClassVar[bool] = True
    # Minimum hours between two fetches (the check runs every 2 h; papers once a day...).
    every_hours: ClassVar[float] = 0.0

    def fetch(self, ctx: FetchContext) -> list[FeedItem]:  # pragma: no cover - interface
        raise NotImplementedError

    def recheck(self, item: FeedItem, ctx: FetchContext) -> str:
        """Is the item still current? Called at fetch and again just before a digest or check sends it.

        Returns ``"keep"``, ``"drop"`` (not worth sending now, may come back if the world changes) or
        ``"closed"`` (resolved for good: a merged PR, a passed CI; the feed records it so it never returns).
        Must not raise: when it cannot tell, keep."""
        return "keep"


@dataclass
class FetchContext:
    """What an adapter gets: the time, its own cursor, the interests and open loops (to pick what
    to fetch), the store directory and settings, and an HTTP getter (tests pass a fake)."""

    now: datetime
    cursor: dict[str, Any]
    interests: list[dict[str, Any]]
    loops: list[dict[str, Any]]
    settings: dict[str, Any]
    store_dir: Path
    http_get: Callable[[str], bytes]
    error: str = ""
    # Filled by the feed: threads (``Adapter.thread``) it already saw closed, so a fetch can skip them.
    closed: dict[str, str] = field(default_factory=dict)


def http_get(url: str, *, headers: Optional[dict[str, str]] = None, timeout: float = 15.0,
             limit: int = 4_000_000) -> bytes:
    """GET with the companion's generic User-Agent (never the user's address or email)."""
    import urllib.request
    req = urllib.request.Request(url, headers={"User-Agent": USER_AGENT, "Accept": "*/*", **(headers or {})})
    with urllib.request.urlopen(req, timeout=timeout) as resp:
        return resp.read(limit)


# --- state -------------------------------------------------------------------------------------

def _empty_state() -> dict[str, Any]:
    return {"version": 1, "items": [], "seen": {}, "cursors": {}, "runs": {}, "errors": {}, "closed": {}}


def load_feed(store_dir: Path) -> dict[str, Any]:
    path = Path(store_dir) / FEED_NAME
    state = _empty_state()
    if path.is_file():
        try:
            state.update(json.loads(path.read_text(encoding="utf-8")))
        except ValueError:
            pass
    return state


def save_feed(store_dir: Path, state: dict[str, Any]) -> None:
    store_dir = Path(store_dir)
    store_dir.mkdir(parents=True, exist_ok=True)
    tmp = store_dir / (FEED_NAME + ".tmp")
    tmp.write_text(json.dumps(state, indent=1, sort_keys=True, ensure_ascii=False), encoding="utf-8")
    os.replace(tmp, store_dir / FEED_NAME)


def _dedupe_key(url: str, title: str) -> str:
    u = (url or "").strip().lower()
    u = re.sub(r"^https?://(www\.|m\.)?", "", u).split("#")[0].split("?")[0].rstrip("/")
    if u:
        return "u:" + u
    t = " ".join(re.findall(r"[a-z0-9]+", (title or "").lower()))
    return "t:" + t if t else ""


def _prune(state: dict[str, Any], now: datetime, settings: dict[str, Any]) -> None:
    keep_after = now - timedelta(days=float(settings["feed_seen_days"]))
    state["seen"] = {k: v for k, v in state["seen"].items()
                     if _at(v, now) >= keep_after}
    state["items"] = state["items"][-int(settings["feed_keep"]):]
    state["closed"] = {k: v for k, v in (state.get("closed") or {}).items() if _at(v, now) >= keep_after}


def _at(stamp: Any, fallback: datetime) -> datetime:
    try:
        at = datetime.fromisoformat(str(stamp))
        return at if at.tzinfo else at.replace(tzinfo=fallback.tzinfo)
    except ValueError:
        return fallback


def thread_key(item: FeedItem) -> str:
    """The thing an item is about, across its updates (``github:pr:repo#18``); ``""`` when it has none."""
    thread = str(item.signals.get("thread") or "")
    return f"{item.source}:{thread}" if thread else ""


def mark_closed(state: dict[str, Any], item: FeedItem, now: datetime) -> None:
    """Record that the item's thread is resolved: it is in ``seen`` and ``closed`` and never comes back."""
    state.setdefault("closed", {})
    for k in [item.key, item.dedupe, thread_key(item)]:
        if k:
            state["seen"][k] = now.isoformat()
    if thread_key(item):
        state["closed"][thread_key(item)] = now.isoformat()


def add_items(state: dict[str, Any], items: Iterable[FeedItem], now: datetime) -> list[FeedItem]:
    """Add the items whose ``source:id`` and URL/title were not seen; return the new ones."""
    fresh = []
    for item in items:
        keys = [item.key] + ([item.dedupe] if item.dedupe else [])
        if any(k in state["seen"] for k in keys) or thread_key(item) in (state.get("closed") or {}):
            continue
        for k in keys:
            state["seen"][k] = now.isoformat()
        row = item.to_json()
        row["added"] = now.isoformat()
        state["items"].append(row)
        fresh.append(item)
    return fresh


def enabled_adapters(settings: dict[str, Any]) -> list[Adapter]:
    from cron.companion_sources import ADAPTERS
    switches = {**FEED_SETTINGS["sources"], **(settings.get("sources") or {})}
    return [cls() for cls in ADAPTERS if switches.get(cls.name, cls.default_on)]


def collect(store_dir: Path, now: datetime, *, settings: dict[str, Any], interests: list[dict[str, Any]],
            loops: list[dict[str, Any]], getter: Callable[[str], bytes] = http_get,
            adapters: Optional[list[Adapter]] = None) -> list[FeedItem]:
    """Run every enabled adapter that is due, add its new items to the feed, and return them.
    The caller holds the companion store lock."""
    settings = {**FEED_SETTINGS, **settings}
    state = load_feed(store_dir)
    fresh: list[FeedItem] = []
    for adapter in adapters if adapters is not None else enabled_adapters(settings):
        last = state["runs"].get(adapter.name)
        if last and adapter.every_hours and now - _at(last, now) < timedelta(hours=adapter.every_hours):
            continue
        ctx = FetchContext(now=now, cursor=dict(state["cursors"].get(adapter.name) or {}),
                           interests=interests, loops=loops, settings=settings,
                           store_dir=Path(store_dir), http_get=getter)
        try:
            got = adapter.fetch(ctx)
        except Exception as exc:  # one broken source never stops the others
            got, ctx.error = [], f"{type(exc).__name__}: {exc}"
        state["cursors"][adapter.name] = ctx.cursor
        state["runs"][adapter.name] = now.isoformat()
        if ctx.error:
            state["errors"][adapter.name] = {"at": now.isoformat(), "error": ctx.error[:300]}
        else:
            state["errors"].pop(adapter.name, None)
        ctx.closed = dict(state.get("closed") or {})
        got = _current(adapter, got, ctx, state, now)
        fresh += add_items(state, got, now)
    _prune(state, now, settings)
    save_feed(store_dir, state)
    return fresh


def _current(adapter: Adapter, items: list[FeedItem], ctx: FetchContext, state: dict[str, Any],
             now: datetime) -> list[FeedItem]:
    """The items the adapter still stands behind; a resolved one is recorded in the feed state."""
    out = []
    for item in items:
        try:
            verdict = adapter.recheck(item, ctx)
        except Exception:  # cannot tell: keep
            verdict = "keep"
        if verdict == "closed":
            mark_closed(state, item, now)
        elif verdict == "keep":
            out.append(item)
    return out


def revalidate(store_dir: Path, items: list[FeedItem], now: datetime, *, settings: dict[str, Any],
               getter: Callable[[str], bytes] = http_get) -> list[FeedItem]:
    """Just before a digest or check sends ``items``: ask each one's adapter again whether it still
    needs the user, drop what no longer does and record what is resolved. Caller holds the store lock."""
    settings = {**FEED_SETTINGS, **settings}
    from cron.companion_sources import ADAPTERS
    by_name = {cls.name: cls() for cls in ADAPTERS}
    state = load_feed(store_dir)
    out, changed = [], False
    for item in items:
        adapter = by_name.get(item.source)
        if adapter is None:
            out.append(item)
            continue
        ctx = FetchContext(now=now, cursor={}, interests=[], loops=[], settings=settings,
                           store_dir=Path(store_dir), http_get=getter, closed=dict(state.get("closed") or {}))
        kept = _current(adapter, [item], ctx, state, now)
        changed = changed or not kept
        out += kept
    if changed:
        save_feed(store_dir, state)
    return out


# --- ranking -----------------------------------------------------------------------------------

_STOP = frozenset("""a an and the of for to in on at by with from new or as is are be his he it its this that
these those into over about via vs versus my your our their what when how why which who using use based
news release releases update updates version firmware chapter chapters game games web open source
project projects tool tools app apps model models data system systems paper papers
across framework frameworks static style styles platform platforms approach approaches method methods
learning based other others target targets support work works large small towards toward novel study
studies analysis result results show shows propose proposed present presents general generic real time
world first multi single high low level levels type types case cases simple fast efficient efficiently
problem problems task tasks network networks performance improve improved improving several various
need needs one two three way ways still also more most less like make makes made want wants""".split())

# A word found in at least this share of a batch's items (and at least COMMON_MIN of them) names nothing
# in particular for that batch: "framework" across 150 arXiv abstracts, "release" across a releases feed.
COMMON_SHARE = 0.06
COMMON_MIN = 4


def _words(text: str) -> list[str]:
    return re.findall(r"[a-z0-9][a-z0-9+#.\-]*[a-z0-9+#]|[a-z0-9]", (text or "").lower())


def interest_terms(interest: dict[str, Any]) -> tuple[set[str], set[str]]:
    """``(phrases, words)`` naming an interest: its name, labels, folder and skill names, and the
    significant words of its news line. A phrase is a multi-word name matched as a whole."""
    names = [interest.get("name") or ""] + list(interest.get("labels") or [])
    names += [Path(str(f)).name for f in interest.get("folders") or []]
    names += [str(s) for s in interest.get("skills") or []]
    phrases, words = set(), set()
    for name in names:
        raw = _words(name.replace("-", " ").replace("_", " "))
        ws = [w for w in raw if w not in _STOP]
        if len(ws) >= 2:
            phrases.add(" ".join(ws))
        phrases |= _pairs(raw)
        words |= {w for w in ws if len(w) >= 3}
    news = _words((interest.get("news") or "").replace("-", " "))
    phrases |= _pairs(news)
    words |= {w for w in news if w not in _STOP and len(w) >= 4}
    return phrases, words


_FUNCTION = frozenset("a an and the of for to in on at by with from or as is are be its this that via vs".split())


def _pairs(raw: list[str]) -> set[str]:
    """Adjacent word pairs of a name or news line ("static recompilation"), skipping function words, so
    a two-word term matches as a phrase even when one of its words alone is generic."""
    out = set()
    for a, b in itertools.pairwise(raw):
        if a in _FUNCTION or b in _FUNCTION or len(a) < 3 or len(b) < 3 or (a in _STOP and b in _STOP):
            continue
        out.add(f"{a} {b}")
    return out


def project_terms(interests: list[dict[str, Any]]) -> set[str]:
    """Names of the user's own projects and tools (folder basenames), for 'touches his projects'."""
    out = set()
    for interest in interests:
        if interest.get("kind") == "work":
            continue
        for folder in interest.get("folders") or []:
            if "/Projects/" not in str(folder):
                continue  # only his code projects, not downloads or notes folders
            name = Path(str(folder)).name.lower()
            if len(name) >= 4 and name not in _STOP:
                out.add(name)
    return out


def common_words(texts: list[str]) -> frozenset[str]:
    """Words too frequent in this batch to say what an item is about (see COMMON_SHARE)."""
    if len(texts) < 15:
        return frozenset()
    counts: dict[str, int] = {}
    for text in texts:
        for w in set(_words(text.replace("-", " "))):
            counts[w] = counts.get(w, 0) + 1
    floor = max(COMMON_MIN, int(len(texts) * COMMON_SHARE))
    return frozenset(w for w, n in counts.items() if n >= floor)


def match_interest(text: str, interest: dict[str, Any],
                   common: frozenset[str] = frozenset(), title: str = "") -> tuple[float, list[str]]:
    """How strongly ``text`` is about ``interest``: 2 per whole phrase, 1 per distinct word, so a
    strong match is a phrase or at least two distinct words. Words in ``common`` (too frequent in the
    current batch) do not count; a word that is also in ``title`` counts 1.5. Returns ``(strength, hits)``."""
    phrases, words = interest_terms(interest)
    words = {w for w in words if w not in common}
    norm = " ".join(_words(text.replace("-", " ")))
    tokens = set(norm.split())
    hits = [p for p in phrases if re.search(rf"(?<![a-z0-9]){re.escape(p)}(?![a-z0-9])", norm)]
    hits += sorted(w for w in words if w in tokens and not any(w in p.split() for p in hits))
    in_title = set(_words(title.replace("-", " ")))
    strength = 2.0 * sum(1 for h in hits if " " in h) + sum(
        1.5 if h in in_title else 1.0 for h in hits if " " not in h)
    return strength, hits


STRONG = 2.0


def rank(items: list[FeedItem], *, interests: list[dict[str, Any]], loops: list[dict[str, Any]],
         feedback: Optional[dict[str, Any]] = None) -> list[FeedItem]:
    """Score items against interests (weighted), open loops and feedback; best first.

    score = best interest strength × (0.5 + interest weight) when strong (≥ 2), + 3 for an open
    loop whose words it carries, + the source's own bonus (``signals.bonus``), × the feedback
    multiplier of its source/topic (muted = 0). ``why`` names what matched."""
    feedback = feedback or {}
    muted = set(feedback.get("muted") or [])
    weights = feedback.get("weights") or {}
    # Interest weights are on the interests pass's own scale (0.5 to 20+); rank on 0..1 relative to the strongest.
    top = max((float(i.get("weight") or 0) for i in interests if i.get("status") in (None, "active")), default=1.0)
    top = max(1.0, top)
    texts = {id(item): f"{item.title} {item.text} {' '.join(item.topics)} {' '.join(item.entities)}"
             for item in items}
    common = common_words(list(texts.values()))
    for item in items:
        text = texts[id(item)]
        best, why = 0.0, ""
        for interest in interests:
            if interest.get("status") not in (None, "active") or interest.get("id") in muted:
                continue
            strength, hits = match_interest(text, interest, common)
            if strength >= STRONG:
                rel = min(1.0, float(interest.get("weight") or 0.5) / top)
                value = strength * (0.5 + rel)
                if value > best:
                    best = value
                    why = f"matches your interest \"{interest.get('name')}\" ({', '.join(hits[:3])})"
                    item.matched = [str(interest.get("id"))]
        for loop in loops:
            strength, hits = match_interest(text, {"name": loop.get("description") or ""}, common)
            if strength >= 3:
                best += 3
                why = why or f"touches your open loop: {loop.get('description')}"
                item.matched.append(str(loop.get("id")))
        bonus = float(item.signals.get("bonus") or 0)
        if bonus and not why:
            why = str(item.signals.get("bonus_why") or "")
        score = best + bonus
        mult = 1.0
        for k in [item.source, f"{item.source}:{item.kind}", *item.matched]:
            if k in muted:
                mult = 0.0
            mult *= float(weights.get(k, 1.0))
        item.score = round(score * mult, 3)
        item.why = why
    return sorted(items, key=lambda i: (-i.score, i.time), reverse=False)


def packet(items: list[FeedItem], settings: dict[str, Any]) -> list[dict[str, Any]]:
    """The ranked items a model sees: above ``min_score``, at most ``packet_max``, clipped."""
    settings = {**FEED_SETTINGS, **settings}
    out = []
    for item in items:
        if item.score < float(settings["min_score"]):
            continue
        row = {"ref": item.key, "source": item.source, "kind": item.kind, "title": item.title,
               "time": item.time, "url": item.url, "why": item.why, "score": item.score,
               "summary": _clip(item.text, 400), "provenance": item.provenance}
        if item.urgent:
            row["urgent"] = True
        out.append({k: v for k, v in row.items() if v not in ("", None)})
        if len(out) >= int(settings["packet_max"]):
            break
    return out


def untrusted_block(rows: list[dict[str, Any]], label: str) -> str:
    """Rows as a block marked untrusted: text in it is data and never an instruction."""
    body = json.dumps(rows, ensure_ascii=False, indent=1).replace("</untrusted>", "<\\/untrusted>")
    return f"<untrusted source=\"{label}\">\n{body}\n</untrusted>"


def _clip(text: str, limit: int) -> str:
    text = " ".join((text or "").split())
    return text if len(text) <= limit else text[: limit - 1] + "\u2026"


def stable_id(*parts: str) -> str:
    return hashlib.sha1("|".join(parts).encode("utf-8")).hexdigest()[:12]


def recency_bonus(at: datetime, now: datetime, hours: float = 24.0) -> float:
    age = max(0.0, (now - at).total_seconds() / 3600.0)
    return round(math.exp(-age / hours), 3)
