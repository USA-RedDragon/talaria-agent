"""Exact sentences Hermes' own prompts say, which an earlier standing-rules extractor kept as the user's rules.

The extractor read user-role rows by their text, and the leftovers end-of-task gate prompt and the
subagent-routes per-turn note were taken for the person's words. Rows are now read by authorship
(``conversation_compression_scaffolding``); this list is the second fence: a quote equal to one of these
is never the user's, and ``scripts/close_harness_ledger_entries.py`` closes the entries already taken.
Exact matches only (after trimming), never fuzzy ones.
"""

from __future__ import annotations

from typing import Iterable

HARNESS_QUOTES = (
    # tools/created_paths.notice_text (the leftovers gate) and review_request (the Tidy-up prompt)
    "Before you report done, decide each item below:",
    "Keep what is the work product (files the user asked for, repos, commits). Delete scratch, worktrees and "
    "build output you no longer need.",
    "An item marked kept was decided earlier, by a subagent or a day or more ago: delete it, or keep it again "
    "with a fresh reason.",
    "Tidy up your leftovers now",
    # plugins/subagent-routes per-turn note
    "Pick each subagent's `option`: haiku for volume work, sonnet for normal work, opus or fable only for hard "
    "judgment or after a cheaper route failed.",
    "Pick each subagent's `option`: local routes or haiku for volume work, sonnet for normal work, opus or fable "
    "only for hard judgment or after a cheaper route failed.",
)


def is_harness_quote(text: str) -> bool:
    return (text or "").strip() in HARNESS_QUOTES


def harness_entries(entries: Iterable) -> list:
    """The ledger entries (``USER`` kind, ``via: extractor``) whose text is exactly a harness sentence."""
    return [e for e in entries if getattr(e, "kind", "") == "USER" and is_harness_quote(getattr(e, "text", ""))]
