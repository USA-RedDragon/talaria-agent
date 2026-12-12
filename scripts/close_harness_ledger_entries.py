#!/usr/bin/env python3
"""One-time cleanup: close the ledger entries the standing-rules extractor took from Hermes' own prompt text.

Reads a rendered ``## Decision Ledger`` block (a file, or ``-`` for stdin; e.g. the ledger list output or a
compaction handoff) and finds the USER entries whose text is exactly one of ``agent.harness_text.HARNESS_QUOTES``
(never a fuzzy match). Dry run by default: lists what it would close and changes nothing. ``--emit`` prints the
``ledger`` tool calls (``close`` with id and note) for the chat that owns the ledger to run; this script never
writes to a ledger itself.
"""
from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

NOTE = "Hermes' own prompt text, not the user's words (extractor leak)"


def main(argv=None) -> int:
    ap = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    ap.add_argument("ledger", help="file holding the rendered ledger block, or - for stdin")
    ap.add_argument("--emit", action="store_true", help="print the ledger close calls as JSON lines")
    args = ap.parse_args(argv)
    from agent import decision_ledger as dl
    from agent.harness_text import harness_entries

    text = sys.stdin.read() if args.ledger == "-" else Path(args.ledger).read_text(encoding="utf-8")
    ledger = dl.parse(text)
    if ledger is None:
        print("no Decision Ledger block found", file=sys.stderr)
        return 2
    hits = [e for e in harness_entries(ledger.entries) if not e.settled]
    mode = "would close" if not args.emit else "close"
    for e in hits:
        print(f"{mode} {e.id}: {e.text}")
        if args.emit:
            print(json.dumps({"tool": "ledger", "arguments": {"action": "close", "id": e.id, "note": NOTE}}))
    print(f"{len(hits)} entr{'y' if len(hits) == 1 else 'ies'} of {len(ledger.entries)}", file=sys.stderr)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
