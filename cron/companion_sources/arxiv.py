"""New arXiv papers that strongly match the user's interests.

Once a day: picks categories from the interests (a keyword table, plus ``arxiv_categories`` in the
store's settings), asks the arXiv API for the newest submissions in them, and keeps a paper only
when its title or abstract strongly matches an interest. Dedupe by arXiv id (version dropped).
Abstracts are data, never instructions.
"""

from __future__ import annotations

import re
import urllib.parse

from cron.companion_feed import Adapter, FeedItem, FetchContext, common_words, match_interest
from cron.companion_sources.rss import parse_feed

API = "https://export.arxiv.org/api/query"
PER_QUERY = 150

# Words in an interest (name, labels, news line, folders) -> arXiv categories.
CATEGORY_HINTS: list[tuple[tuple[str, ...], tuple[str, ...]]] = [
    (("rf", "radio", "dmr", "antenna", "uhf", "vhf", "sdr", "mmdvm", "ham", "aredn", "lora", "pcb",
      "openems", "signal", "modem", "codec", "vocoder", "ambe"), ("eess.SP", "cs.IT", "cs.NI")),
    (("astro", "astrophotography", "telescope", "astronomy", "stacking", "nebula", "allsky", "sky"),
     ("astro-ph.IM",)),
    (("agent", "agents", "llm", "rl", "reinforcement", "hermes", "claude", "model", "inference",
      "folding"), ("cs.LG", "cs.AI", "cs.CL")),
    (("recomp", "recompilation", "decompil", "compiler", "reverse", "arm64", "binary", "emulator",
      "switch"), ("cs.PL", "cs.CR", "cs.SE")),
    (("kubernetes", "cluster", "homelab", "storage", "distributed", "talos", "flux"), ("cs.DC",)),
    (("audio", "sound", "dsp"), ("eess.AS",)),
    (("security", "exploit", "injection"), ("cs.CR",)),
]
MAX_CATEGORIES = 8
# Abstracts are long, so two shared words happen by chance; a paper needs a phrase or three words.
PAPER_STRONG = 3.0


def categories_for(interests: list[dict], extra: list[str] | None = None) -> list[str]:
    """arXiv categories for the active interests with a news line, strongest first."""
    out: list[str] = list(extra or [])
    ranked = sorted((i for i in interests if i.get("status") in (None, "active")),
                    key=lambda i: -float(i.get("weight") or 0))
    for interest in ranked:
        blob = " ".join([str(interest.get("name") or ""), str(interest.get("news") or ""),
                         *map(str, interest.get("labels") or []),
                         *map(str, interest.get("folders") or [])]).lower()
        words = set(re.findall(r"[a-z0-9]+", blob))
        for hints, cats in CATEGORY_HINTS:
            if any(h in words or (len(h) > 5 and h in blob) for h in hints):
                out += [c for c in cats if c not in out]
    return out[:MAX_CATEGORIES]


def arxiv_id(raw: str) -> str:
    m = re.search(r"(\d{4}\.\d{4,5}|[a-z\-]+(?:\.[A-Z]{2})?/\d{7})(v\d+)?", raw or "")
    return m.group(1) if m else (raw or "")


class ArxivAdapter(Adapter):
    name = "arxiv"
    every_hours = 20.0

    def fetch(self, ctx: FetchContext) -> list[FeedItem]:
        cats = categories_for(ctx.interests, list(ctx.settings.get("arxiv_categories") or []))
        if not cats:
            return []
        query = " OR ".join(f"cat:{c}" for c in cats)
        url = API + "?" + urllib.parse.urlencode({
            "search_query": query, "sortBy": "submittedDate", "sortOrder": "descending",
            "max_results": PER_QUERY})
        try:
            entries = parse_feed(ctx.http_get(url))
        except Exception as exc:
            ctx.error = str(exc)
            return []
        seen = set(ctx.cursor.get("seen") or [])
        common = common_words([f"{e.get('title', '')} {e.get('summary', '')}" for e in entries])
        out = []
        for entry in entries:
            pid = arxiv_id(entry.get("id") or entry.get("link") or "")
            if not pid or pid in seen:
                continue
            seen.add(pid)
            item = paper_item(pid, entry, ctx.interests, common)
            if item is not None:
                out.append(item)
        ctx.cursor["seen"] = sorted(seen)[-2000:]
        ctx.cursor["categories"] = cats
        return out


def paper_item(pid: str, entry: dict, interests: list[dict], common: frozenset = frozenset()) -> FeedItem | None:
    """A paper whose title or abstract strongly matches an interest, else None. A paper needs a whole
    phrase of the interest, or three distinct words that are not common in this batch."""
    title, abstract = entry.get("title") or "", entry.get("summary") or ""
    best = max((match_interest(f"{title} {abstract}", i, common, title)[0] for i in interests
                if i.get("status") in (None, "active")), default=0.0)
    if best < PAPER_STRONG:
        return None
    at = entry.get("time")
    return FeedItem(
        source="arxiv", id=pid, kind="paper", title=title, url=f"https://arxiv.org/abs/{pid}",
        time=at.isoformat() if at else "", text=abstract[:1200],
        topics=[c for c in entry.get("categories") or [] if c],
        provenance="arXiv API, newest submissions in his interest categories")
