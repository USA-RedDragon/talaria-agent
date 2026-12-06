"""Shared RSS/Atom parsing for feed adapters (stdlib only)."""

from __future__ import annotations

import html
import re
import xml.etree.ElementTree as ET
from datetime import datetime, timezone, UTC
from email.utils import parsedate_to_datetime
from typing import Any

_TAG_RE = re.compile(r"<[^>]+>")


def strip_html(text: str) -> str:
    return " ".join(html.unescape(_TAG_RE.sub(" ", text or "")).split())


def _local(tag: str) -> str:
    return tag.rsplit("}", 1)[-1]


def _when(text: str) -> datetime | None:
    text = (text or "").strip()
    if not text:
        return None
    try:
        at = parsedate_to_datetime(text)
    except (TypeError, ValueError):
        try:
            at = datetime.fromisoformat(text)
        except ValueError:
            return None
    return at if at.tzinfo else at.replace(tzinfo=UTC)


def parse_feed(data: bytes) -> list[dict[str, Any]]:
    """Entries of an RSS 2.0, RSS 1.0 (RDF) or Atom document: title, link, summary, time, id,
    categories. Never raises for a bad document; returns what parsed."""
    try:
        root = ET.fromstring(data)
    except ET.ParseError:
        return []
    out = []
    for node in root.iter():
        if _local(node.tag) not in ("item", "entry"):
            continue
        row: dict[str, Any] = {"categories": []}
        for child in node:
            tag = _local(child.tag)
            text = (child.text or "").strip()
            if tag == "title":
                row["title"] = strip_html(text)
            elif tag == "link":
                href = child.get("href")
                if href and child.get("rel", "alternate") == "alternate":
                    row.setdefault("link", href)
                elif text:
                    row.setdefault("link", text)
            elif tag in ("description", "summary", "encoded", "content") and text:
                row.setdefault("summary", strip_html(text))
            elif tag in ("pubDate", "published", "updated", "date"):
                at = _when(text)
                if at and "time" not in row:
                    row["time"] = at
            elif tag in ("guid", "id"):
                row["id"] = text
            elif tag in ("category", "subject"):
                row["categories"].append(child.get("term") or text)
        if row.get("title"):
            row.setdefault("id", row.get("link") or row["title"])
            out.append(row)
    return out
